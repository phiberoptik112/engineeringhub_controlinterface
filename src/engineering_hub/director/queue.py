"""One review queue for everything agents want to put in front of you.

Three kinds of item live here:

- **Journal writes** (``journal_append`` / ``journal_upsert``): text an agent
  wants to add to an org file, usually today's daily journal.  Nothing touches
  the file until you accept the item; see :mod:`engineering_hub.director.apply`.
- **Note writes** (``note_create`` / ``note_append``): a new vault note, or text
  for the end of one (``@discuss`` discussions, hub suggestions), checked against the vault's
  editing rules when you accept it.
- **Reports** (``report``): files a scheduled job wrote outside your notes
  (a health snapshot, a note review, a post-mortem pattern report).  Accepting
  one just marks it read.

Each item is one small JSON file, written atomically, so the Journaler daemon,
the Orchestrator and the director can all add items without a shared lock.
Pending items live in ``pending/``; accepted, rejected and superseded ones move
to ``done/`` so the history stays on disk.

Stdlib only, so it can be tested without the full app installed.
"""

from __future__ import annotations

import hashlib
import json
import os
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

KIND_APPEND = "journal_append"
KIND_UPSERT = "journal_upsert"
KIND_REPORT = "report"
KIND_NOTE_CREATE = "note_create"
KIND_NOTE_APPEND = "note_append"
NOTE_KINDS = (KIND_NOTE_CREATE, KIND_NOTE_APPEND)
KINDS = (KIND_APPEND, KIND_UPSERT, *NOTE_KINDS, KIND_REPORT)

PENDING = "pending"
ACCEPTED = "accepted"
REJECTED = "rejected"
SUPERSEDED = "superseded"


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


@dataclass
class ReviewItem:
    """One proposed change or one report waiting for you."""

    kind: str
    source: str  # who proposed it: "journaler.briefing", "orchestrator", "director.vault-health", ...
    title: str  # one line for the queue listing
    target: str = ""  # absolute path of the org file (journal kinds) or report file
    heading: str = ""  # top-level heading the text goes under (journal kinds, note_append)
    text: str = ""  # text to append / section body to upsert / report excerpt
    vault_root: str = ""  # the vault *target* is in (note kinds)
    create_journal: bool = False  # create a minimal daily journal at *target* if missing
    auto_apply: bool = False  # already approved; apply as soon as the file is free
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    created_at: str = field(default_factory=_now)
    status: str = PENDING
    resolved_at: str | None = None
    note: str = ""  # why it was resolved the way it was, or the last apply attempt

    def fingerprint(self) -> str:
        """Same kind, target, heading and text means the same proposal."""
        h = hashlib.sha256()
        for part in (self.kind, self.target, self.heading, self.text):
            h.update(part.encode("utf-8"))
            h.update(b"\0")
        return h.hexdigest()[:16]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ReviewItem":
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in data.items() if k in known})

    @property
    def target_label(self) -> str:
        if not self.target:
            return ""
        name = Path(self.target).name
        return f"{name} › {self.heading}" if self.heading else name


def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


class ReviewQueue:
    """File-backed queue under ``<state_dir>/review_queue``."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root).expanduser()
        self.pending_dir = self.root / "pending"
        self.done_dir = self.root / "done"

    @classmethod
    def for_state_dir(cls, state_dir: Path) -> "ReviewQueue":
        return cls(Path(state_dir).expanduser() / "review_queue")

    # ------------------------------------------------------------------ read

    def _load(self, path: Path) -> ReviewItem | None:
        try:
            return ReviewItem.from_dict(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError, TypeError):
            return None

    def pending(self) -> list[ReviewItem]:
        """Pending items, oldest first."""
        if not self.pending_dir.is_dir():
            return []
        items = [self._load(p) for p in sorted(self.pending_dir.glob("*.json"))]
        return sorted((i for i in items if i is not None), key=lambda i: (i.created_at, i.id))

    def history(self, limit: int = 20) -> list[ReviewItem]:
        """Most recently resolved items first."""
        if not self.done_dir.is_dir():
            return []
        items = [self._load(p) for p in self.done_dir.glob("*.json")]
        done = [i for i in items if i is not None]
        done.sort(key=lambda i: (i.resolved_at or "", i.id), reverse=True)
        return done[:limit]

    def get(self, id_prefix: str) -> ReviewItem | None:
        """Find a pending item by id or unique id prefix."""
        id_prefix = id_prefix.strip()
        if not id_prefix:
            return None
        matches = [i for i in self.pending() if i.id.startswith(id_prefix)]
        return matches[0] if len(matches) == 1 else None

    def counts(self) -> dict[str, int]:
        out = {KIND_REPORT: 0, "journal": 0, "auto": 0}
        for item in self.pending():
            if item.kind == KIND_REPORT:
                out[KIND_REPORT] += 1
            elif item.auto_apply:
                out["auto"] += 1
            else:
                out["journal"] += 1
        return out

    # ------------------------------------------------------------------ write

    def add(self, item: ReviewItem) -> ReviewItem:
        """Add *item*; return the item that ends up pending.

        - An identical pending proposal is not added twice (the existing one
          is returned).
        - A new ``journal_upsert`` replaces any pending upsert for the same
          file and heading, since only the latest version would survive anyway.
        """
        if item.kind not in KINDS:
            raise ValueError(f"Unknown review item kind: {item.kind}")
        fp = item.fingerprint()
        for existing in self.pending():
            if existing.fingerprint() == fp:
                return existing
            if (
                item.kind == KIND_UPSERT
                and existing.kind == KIND_UPSERT
                and existing.target == item.target
                and existing.heading == item.heading
            ):
                self.resolve(existing, SUPERSEDED, note=f"replaced by {item.id}")
        _atomic_write_json(self.pending_dir / f"{item.id}.json", item.to_dict())
        return item

    def update(self, item: ReviewItem) -> None:
        """Rewrite a pending item (e.g. to record the last apply attempt)."""
        if item.status == PENDING:
            _atomic_write_json(self.pending_dir / f"{item.id}.json", item.to_dict())

    def resolve(self, item: ReviewItem, status: str, *, note: str = "") -> ReviewItem:
        """Move *item* out of pending with *status* (accepted/rejected/superseded)."""
        item.status = status
        item.resolved_at = _now()
        if note:
            item.note = note
        _atomic_write_json(self.done_dir / f"{item.id}.json", item.to_dict())
        try:
            (self.pending_dir / f"{item.id}.json").unlink()
        except FileNotFoundError:
            pass
        return item
