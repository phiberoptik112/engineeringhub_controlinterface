"""What a cloud model may see of the vault: only passages cleared on this machine.

Labels come from :mod:`engineering_hub.vault.sensitivity` and live in
``vault.db``.  With ``llm_privacy.local_labels: true`` every path that hands
notes to a cloud model goes through a :class:`CloudView`, which keeps the text
of passages labelled ``cloud`` and blanks the rest (line numbers stay put).
Notes with nothing cleared are left out, titles included.

It fails closed: no ``vault.db``, no labels yet, an edited passage, a section
written by an agent, or an unknown backend all mean "withheld".  Local models
and ``include_private`` callers skip the view and see everything.
"""

from __future__ import annotations

import logging
import re
import sqlite3
from collections.abc import Collection
from pathlib import Path
from typing import Any

from engineering_hub.vault.index import OrgNote, VaultIndex, parse_org_text
from engineering_hub.vault.sensitivity import NotLocalError, require_loopback
from engineering_hub.vault.store import chunk_note, passage_hash

logger = logging.getLogger(__name__)

_KEEP_KEYWORD_RE = re.compile(r"^\s*#\+(title|filetags|category|created):", re.I)
_KEEP_DRAWER_RE = re.compile(r"^\s*:(PROPERTIES|END|ID|ROAM_ALIASES):", re.I)
_BLOCK_RE = re.compile(r"^\s*#\+(begin|end)_(\w+)", re.I)


class CloudView:
    """Filters notes down to the passages whose hash is in *cleared*."""

    def __init__(self, cleared: Collection[str]) -> None:
        self.cleared = frozenset(cleared)

    def note(self, note: OrgNote) -> OrgNote | None:
        """*note* with uncleared text blanked, or None if nothing is cleared.

        A note tagged ``private`` is never shown, whatever its labels say.
        """
        if "private" in (t.lower() for t in note.tags):
            return None
        kept: set[int] = set()
        for c in chunk_note(note):
            if passage_hash(note.display_title, c.heading, c.text) in self.cleared:
                kept.update(c.lines)
        if not kept:
            return None
        # A heading shows only when a cleared passage sits under it.
        heads = {h.line: any(h.line < i < h.end_line for i in kept) for h in note.headings}
        first = min(heads, default=len(note.lines))
        shown = True  # is the current heading (or the file's own top part) visible?
        lines: list[str] = []
        for i, line in enumerate(note.lines):
            if i in heads:
                shown = heads[i]
                lines.append(line if shown else "")
            elif i in kept:
                lines.append(line)
            elif i < first and _KEEP_KEYWORD_RE.match(line):
                lines.append(line)
            elif shown and _KEEP_DRAWER_RE.match(line):
                lines.append(line)
            elif m := _BLOCK_RE.match(line):
                lines.append(f"#+{m.group(1)}_{m.group(2)}")  # no header arguments
            else:
                lines.append("")
        return parse_org_text("\n".join(lines), note.path, note.abs_path)

    def index(self, index: VaultIndex) -> VaultIndex:
        """*index* as a cloud model may see it."""
        seen = ((p, self.note(n)) for p, n in index.notes.items())
        return VaultIndex(index.root, {p: n for p, n in seen if n is not None})

    def text(self, path: Path, root: Path, raw: str) -> str:
        """The cleared text of one file ("" when nothing in it is cleared)."""
        try:
            rel = Path(path).resolve().relative_to(Path(root).resolve()).as_posix()
        except ValueError:
            return ""
        note = self.note(parse_org_text(raw, rel, Path(path)))
        return "\n".join(note.lines) if note is not None else ""


def label_key(settings: Any) -> str:
    """The label set in force: which model made the labels, under which rules."""
    from engineering_hub.vault.sensitivity import LocalLabeler

    return LocalLabeler(settings.llm_label_model, settings.llm_label_url).key


def labels_on(settings: Any) -> bool:
    # ``is True``: a stand-in settings object must not switch this on by accident.
    return getattr(settings, "llm_local_labels", False) is True


def _load_settings() -> Any | None:
    from engineering_hub.config.loader import find_config_file
    from engineering_hub.config.settings import Settings

    path = find_config_file()
    return Settings.from_yaml(path) if path else None


def _cleared(db: Path, key: str) -> frozenset[str]:
    if not db.is_file():
        return frozenset()
    try:
        conn = sqlite3.connect(f"{db.resolve().as_uri()}?mode=ro", uri=True, timeout=30)
        try:
            rows = conn.execute(
                "SELECT hash FROM labels WHERE model = ? AND audience = 'cloud'", (key,)
            ).fetchall()
        finally:
            conn.close()
    except sqlite3.Error as exc:
        logger.warning("Passage labels unreadable, withholding every note: %s", exc)
        return frozenset()
    return frozenset(r[0] for r in rows)


def active_view(settings: Any | None = None) -> CloudView | None:
    """The view cloud models must use, or None when local labels are turned off."""
    settings = settings if settings is not None else _load_settings()
    if settings is None or not labels_on(settings):
        return None
    from engineering_hub.mcp.vault import vault_db_path

    return CloudView(_cleared(vault_db_path(settings), label_key(settings)))


def _is_loopback(url: Any) -> bool:
    try:
        require_loopback(str(url))
    except (NotLocalError, ValueError):
        return False
    return True


def provider_is_local(settings: Any) -> bool:
    """Does the global ``llm_provider`` run on this machine?"""
    provider = str(getattr(settings, "llm_provider", "")).lower()
    if provider == "ollama":
        return _is_loopback(getattr(settings, "ollama_host", ""))
    return provider == "mlx"


def backend_is_local(backend: Any) -> bool:
    """True only for a backend known to run here; anything unrecognised is cloud."""
    from engineering_hub.agents.backends import MLXBackend

    if isinstance(backend, MLXBackend):
        return True
    for name in ("_host", "host", "_base_url", "base_url"):
        url = getattr(backend, name, None)
        if isinstance(url, str) and url:
            return _is_loopback(url)
    return False


def view_for_backend(backend: Any) -> CloudView | None:
    """The view *backend* must use, or None if it is local or labels are off."""
    return None if backend_is_local(backend) else active_view()


def refresh_labels(settings: Any, roam_dir: Path, db: Path | None = None) -> tuple[bool, str]:
    """Label new and edited passages with the local model: ``(ok, what happened)``.

    A failure leaves those passages unlabelled, so they stay withheld.
    """
    from engineering_hub.llm.profiles import PrivacyRules
    from engineering_hub.mcp.vault import vault_db_path
    from engineering_hub.vault.access import VaultAccess
    from engineering_hub.vault.sensitivity import LabelerUnavailable, LocalLabeler

    try:
        labeler = LocalLabeler(settings.llm_label_model, settings.llm_label_url)
    except NotLocalError as exc:
        return False, str(exc)
    access = VaultAccess(
        roam_dir,
        privacy=PrivacyRules(
            tags=list(getattr(settings, "llm_private_tags", None) or []),
            dirs=list(getattr(settings, "llm_private_dirs", None) or []),
        ),
        db_path=db or vault_db_path(settings),
        include_private=True,
    )
    access.sync()
    try:
        done = access.store.label_pending(labeler)
    except LabelerUnavailable as exc:
        left = access.store.label_counts(labeler.key).get("unlabelled", 0)
        return False, f"{exc}; {left} passages not labelled yet (withheld)"
    return True, f"{done} new passage(s) labelled"
