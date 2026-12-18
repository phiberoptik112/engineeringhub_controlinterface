"""The single door agent-written journal text goes through.

Background writers (daily briefings, Journaler cross-references, Task-Integrator
questions, Orchestrator messages) call :func:`gated_append` or
:func:`gated_upsert` instead of writing the org file themselves.

- With no gate configured (tests, library use, ``director.queue_journal_writes:
  false``) these write straight through via ``org_writer``, exactly as before.
- With a gate configured (the CLI does this from settings), text an agent wrote
  becomes a pending item in the review queue.  Text you already approved
  (``review=False``, e.g. a task line you ticked) is written now if the file is
  free, and otherwise queued to apply itself on the next director run.

Commands you type yourself (``/todo``, ``/done``, ``capture``) never go
through here.
"""

from __future__ import annotations

import logging
from datetime import date
from pathlib import Path

from engineering_hub.director.apply import DEFAULT_QUIET_SECONDS, apply_item
from engineering_hub.director.queue import KIND_APPEND, KIND_UPSERT, ReviewItem, ReviewQueue
from engineering_hub.journaler import org_writer

logger = logging.getLogger(__name__)


class JournalGate:
    """Routes agent writes into a :class:`ReviewQueue`."""

    def __init__(self, queue: ReviewQueue, *, quiet_seconds: float = DEFAULT_QUIET_SECONDS) -> None:
        self.queue = queue
        self.quiet_seconds = quiet_seconds

    def submit(self, item: ReviewItem, *, review: bool = True) -> tuple[bool, str]:
        if not review:
            item.auto_apply = True
            ok, msg = apply_item(item, quiet_seconds=self.quiet_seconds)
            if ok:
                return True, msg
            item.note = msg
            self.queue.add(item)
            return True, f"Queued to apply when free ({msg}) [{item.id}]"
        queued = self.queue.add(item)
        return True, f"Queued for review [{queued.id}]: {item.target_label}"


_GATE: JournalGate | None = None


def configure_gate(gate: JournalGate | None) -> None:
    """Install (or with None, remove) the process-wide gate."""
    global _GATE
    _GATE = gate


def get_gate() -> JournalGate | None:
    return _GATE


def _today_path(journal_dir: Path) -> Path:
    return Path(journal_dir).expanduser().resolve() / f"{date.today().isoformat()}.org"


def gated_append(
    path: Path,
    heading: str,
    text: str,
    *,
    source: str,
    title: str = "",
    review: bool = True,
    create_journal: bool = False,
) -> tuple[bool, str]:
    """Append *text* under ``* heading`` in *path*, through the gate if one is set."""
    path = Path(path).expanduser().resolve()
    gate = _GATE
    if gate is None:
        if create_journal:
            org_writer.ensure_journal_file(path)
        return org_writer.append_to_heading(path, heading, text, create_heading_if_missing=True)
    item = ReviewItem(
        kind=KIND_APPEND,
        source=source,
        title=title or _first_line(text),
        target=str(path),
        heading=heading,
        text=text,
        create_journal=create_journal,
    )
    return gate.submit(item, review=review)


def gated_upsert(
    path: Path,
    heading: str,
    text: str,
    *,
    source: str,
    title: str = "",
    create_journal: bool = False,
) -> tuple[bool, str]:
    """Replace ``* heading``'s body in *path*, through the gate if one is set."""
    path = Path(path).expanduser().resolve()
    gate = _GATE
    if gate is None:
        if create_journal:
            org_writer.ensure_journal_file(path)
        return org_writer.upsert_section_in_heading(path, heading, text)
    item = ReviewItem(
        kind=KIND_UPSERT,
        source=source,
        title=title or heading,
        target=str(path),
        heading=heading,
        text=text,
        create_journal=create_journal,
    )
    return gate.submit(item)


def gated_append_to_today_journal(
    journal_dir: Path,
    heading: str,
    text: str,
    *,
    source: str,
    title: str = "",
    review: bool = True,
) -> tuple[bool, str]:
    """:func:`gated_append` into today's daily journal (created if missing)."""
    return gated_append(
        _today_path(journal_dir),
        heading,
        text,
        source=source,
        title=title,
        review=review,
        create_journal=True,
    )


def gated_upsert_in_today_journal(
    journal_dir: Path,
    heading: str,
    text: str,
    *,
    source: str,
    title: str = "",
) -> tuple[bool, str]:
    """:func:`gated_upsert` into today's daily journal (created if missing)."""
    return gated_upsert(
        _today_path(journal_dir), heading, text, source=source, title=title, create_journal=True
    )


def _first_line(text: str, width: int = 80) -> str:
    for line in text.splitlines():
        line = line.strip(" -*\t")
        if line and not line.startswith(":"):
            return line[:width]
    return "(empty)"
