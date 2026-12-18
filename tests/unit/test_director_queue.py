"""Tests for the director review queue and the safe apply step."""

from __future__ import annotations

import os
import time
from pathlib import Path

import pytest

from engineering_hub.director import apply as apply_mod
from engineering_hub.director.apply import apply_item, busy_reason, editor_markers
from engineering_hub.director.queue import (
    ACCEPTED,
    KIND_APPEND,
    KIND_REPORT,
    KIND_UPSERT,
    PENDING,
    SUPERSEDED,
    ReviewItem,
    ReviewQueue,
)
from engineering_hub.journaler.org_writer import read_section_body

JOURNAL = """:PROPERTIES:
:ID:       j-1
:END:
#+title: 2026-12-16

* Notes
My own words.

* Morning Briefing
Old briefing.
"""


@pytest.fixture
def queue(tmp_path: Path) -> ReviewQueue:
    return ReviewQueue.for_state_dir(tmp_path / ".journaler")


@pytest.fixture
def journal(tmp_path: Path) -> Path:
    path = tmp_path / "journal" / "2026-12-16.org"
    path.parent.mkdir()
    path.write_text(JOURNAL, encoding="utf-8")
    return path


def _append(target: Path, text: str = "- a cross-ref", **kw) -> ReviewItem:
    return ReviewItem(
        kind=KIND_APPEND, source="test", title="t", target=str(target), heading="Notes", text=text, **kw
    )


def test_add_list_and_resolve(queue: ReviewQueue, journal: Path) -> None:
    item = queue.add(_append(journal))
    assert [i.id for i in queue.pending()] == [item.id]
    assert queue.get(item.id[:5]).id == item.id
    queue.resolve(item, ACCEPTED, note="done")
    assert queue.pending() == []
    hist = queue.history()
    assert hist[0].id == item.id and hist[0].status == ACCEPTED and hist[0].resolved_at


def test_identical_proposal_is_not_queued_twice(queue: ReviewQueue, journal: Path) -> None:
    first = queue.add(_append(journal))
    second = queue.add(_append(journal))
    assert second.id == first.id
    assert len(queue.pending()) == 1


def test_new_upsert_supersedes_pending_upsert(queue: ReviewQueue, journal: Path) -> None:
    old = queue.add(ReviewItem(kind=KIND_UPSERT, source="b", title="v1", target=str(journal),
                               heading="Morning Briefing", text="v1"))
    new = queue.add(ReviewItem(kind=KIND_UPSERT, source="b", title="v2", target=str(journal),
                               heading="Morning Briefing", text="v2"))
    assert [i.id for i in queue.pending()] == [new.id]
    assert queue.history()[0].id == old.id and queue.history()[0].status == SUPERSEDED


def test_ambiguous_prefix_returns_none(queue: ReviewQueue, journal: Path) -> None:
    queue.add(_append(journal, "one"))
    queue.add(_append(journal, "two"))
    assert queue.get("") is None
    assert queue.get("zzzz") is None


def test_counts_split_writes_auto_and_reports(queue: ReviewQueue, journal: Path) -> None:
    queue.add(_append(journal, "a"))
    queue.add(_append(journal, "b", auto_apply=True))
    queue.add(ReviewItem(kind=KIND_REPORT, source="d", title="r", target="/tmp/r.md"))
    assert queue.counts() == {"report": 1, "journal": 1, "auto": 1}


def test_unknown_kind_rejected(queue: ReviewQueue) -> None:
    with pytest.raises(ValueError):
        queue.add(ReviewItem(kind="delete_everything", source="x", title="x"))


def test_corrupt_item_file_is_skipped(queue: ReviewQueue, journal: Path) -> None:
    queue.add(_append(journal))
    (queue.pending_dir / "broken.json").write_text("{not json", encoding="utf-8")
    assert len(queue.pending()) == 1


# --------------------------------------------------------------------------- apply


def test_apply_append_keeps_your_text(journal: Path) -> None:
    ok, msg = apply_item(_append(journal, "- link to [[id:x][X]]"))
    assert ok, msg
    body = read_section_body(journal, "Notes")
    assert "My own words." in body and "link to" in body
    assert "Old briefing." in journal.read_text()


def test_apply_upsert_replaces_only_that_section(journal: Path) -> None:
    item = ReviewItem(kind=KIND_UPSERT, source="b", title="b", target=str(journal),
                      heading="Morning Briefing", text="New briefing.")
    ok, _ = apply_item(item)
    assert ok
    text = journal.read_text()
    assert "New briefing." in text and "Old briefing." not in text and "My own words." in text


def test_apply_creates_missing_journal_when_allowed(tmp_path: Path) -> None:
    target = tmp_path / "journal" / "2026-12-17.org"
    ok, _ = apply_item(_append(target, create_journal=False))
    assert not ok and not target.exists()
    ok, _ = apply_item(_append(target, create_journal=True))
    assert ok
    assert "#+title: 2026-12-17" in target.read_text()


def test_emacs_lock_file_blocks_unless_forced(journal: Path) -> None:
    lock = journal.with_name(f".#{journal.name}")
    os.symlink("jake@laptop.1234:1700000000", lock)  # dangling, as Emacs makes it
    assert editor_markers(journal) == [lock]
    ok, msg = apply_item(_append(journal))
    assert not ok and "unsaved changes" in msg
    assert "a cross-ref" not in journal.read_text()
    ok, _ = apply_item(_append(journal), force=True)
    assert ok


def test_autosave_file_counts_as_unsaved(journal: Path) -> None:
    journal.with_name(f"#{journal.name}#").write_text("draft", encoding="utf-8")
    assert busy_reason(journal) is not None


def test_quiet_window(journal: Path) -> None:
    now = time.time()
    os.utime(journal, (now - 10, now - 10))
    assert "waiting" in (busy_reason(journal, quiet_seconds=120, now=now) or "")
    assert busy_reason(journal, quiet_seconds=5, now=now) is None
    assert busy_reason(journal, quiet_seconds=0, now=now) is None


def test_file_changed_during_apply_is_not_overwritten(journal: Path, monkeypatch) -> None:
    real = apply_mod.append_under_heading_text

    def racing(raw, heading, text, create_heading_if_missing=True):
        # You save in Emacs between our read and our write.
        journal.write_text(JOURNAL + "\n* Typed just now\nimportant\n", encoding="utf-8")
        st = journal.stat()
        os.utime(journal, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000))
        return real(raw, heading, text, create_heading_if_missing)

    monkeypatch.setattr(apply_mod, "append_under_heading_text", racing)
    ok, msg = apply_item(_append(journal))
    assert not ok and "changed while applying" in msg
    assert "important" in journal.read_text()
    assert not list(journal.parent.glob(".*.tmp"))


def test_report_items_are_not_applied(tmp_path: Path) -> None:
    ok, msg = apply_item(ReviewItem(kind=KIND_REPORT, source="d", title="r", target=str(tmp_path / "r.md")))
    assert not ok and "report" in msg


def test_pending_status_default(journal: Path) -> None:
    assert _append(journal).status == PENDING
