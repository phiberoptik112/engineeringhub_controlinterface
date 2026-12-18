"""Agent journal writes go through the director gate."""

from __future__ import annotations

import os
from datetime import date, datetime
from pathlib import Path

import pytest

from engineering_hub.core.models import AgentMessage
from engineering_hub.director.gate import (
    JournalGate,
    configure_gate,
    gated_append,
    gated_append_to_today_journal,
    gated_upsert_in_today_journal,
    get_gate,
)
from engineering_hub.director.jobs import Director, DirectorState
from engineering_hub.director.queue import KIND_APPEND, KIND_UPSERT, ReviewQueue
from engineering_hub.journaler.org_writer import read_section_body
from engineering_hub.notes.org_task_writer import OrgTaskWriter


@pytest.fixture
def journal_dir(tmp_path: Path) -> Path:
    d = tmp_path / "journal"
    d.mkdir()
    return d


@pytest.fixture
def gate(tmp_path: Path):
    g = JournalGate(ReviewQueue.for_state_dir(tmp_path / ".journaler"), quiet_seconds=0)
    configure_gate(g)
    yield g
    configure_gate(None)


def _today(journal_dir: Path) -> Path:
    return journal_dir / f"{date.today().isoformat()}.org"


def test_without_gate_writes_straight_through(journal_dir: Path) -> None:
    assert get_gate() is None
    ok, _ = gated_upsert_in_today_journal(journal_dir, "Morning Briefing", "Agenda", source="t")
    assert ok
    assert "Agenda" in read_section_body(_today(journal_dir), "Morning Briefing")


def test_briefing_is_queued_not_written(gate: JournalGate, journal_dir: Path) -> None:
    ok, msg = gated_upsert_in_today_journal(journal_dir, "Morning Briefing", "Agenda", source="journaler.briefing")
    assert ok and "Queued for review" in msg
    assert not _today(journal_dir).exists()
    [item] = gate.queue.pending()
    assert item.kind == KIND_UPSERT and item.heading == "Morning Briefing" and item.create_journal
    assert item.target == str(_today(journal_dir).resolve())


def test_approved_text_writes_now_when_file_is_free(gate: JournalGate, journal_dir: Path) -> None:
    ok, msg = gated_append_to_today_journal(
        journal_dir, "Overnight Agent Tasks", "- [ ] @research: x", source="t", review=False
    )
    assert ok and "Appended" in msg
    assert "@research: x" in _today(journal_dir).read_text()
    assert gate.queue.pending() == []


def test_approved_text_waits_while_emacs_has_unsaved_edits(
    gate: JournalGate, journal_dir: Path, tmp_path: Path
) -> None:
    path = _today(journal_dir)
    path.write_text("#+title: today\n\n* Overnight Agent Tasks\n", encoding="utf-8")
    lock = path.with_name(f".#{path.name}")
    os.symlink("jake@mac.1:1", lock)

    ok, msg = gated_append_to_today_journal(
        journal_dir, "Overnight Agent Tasks", "- [ ] @research: y", source="t", review=False
    )
    assert ok and "Queued to apply when free" in msg
    [item] = gate.queue.pending()
    assert item.auto_apply and "unsaved" in item.note
    assert "@research: y" not in path.read_text()

    director = Director(
        specs=[], queue=gate.queue, state=DirectorState(tmp_path / "s.json"),
        roam_dir=tmp_path, output_dir=tmp_path / "out", state_dir=tmp_path, quiet_seconds=0,
    )
    assert director.apply_ready(out=lambda s: None) == 0  # still locked
    lock.unlink()
    assert director.apply_ready(out=lambda s: None) == 1
    assert "@research: y" in path.read_text()
    assert gate.queue.pending() == []


def test_orchestrator_message_is_queued(gate: JournalGate, journal_dir: Path) -> None:
    writer = OrgTaskWriter(journal_dir=journal_dir)
    writer.append_to_communication_thread(
        AgentMessage(timestamp=datetime(2026, 12, 16, 9, 0), agent="research", content="Found 3 sources.\nmore")
    )
    assert not _today(journal_dir).exists()
    [item] = gate.queue.pending()
    assert item.kind == KIND_APPEND and item.heading == "Engineering Hub Messages"
    assert item.title == "@research: Found 3 sources." and "** [2026-12-16 09:00] @research" in item.text


def test_orchestrator_message_without_gate_unchanged(journal_dir: Path) -> None:
    writer = OrgTaskWriter(journal_dir=journal_dir)
    writer.append_to_communication_thread(
        AgentMessage(timestamp=datetime(2026, 12, 16, 9, 0), agent="research", content="Hi")
    )
    assert "* Engineering Hub Messages" in _today(journal_dir).read_text()


def test_relation_link_is_queued(gate: JournalGate, journal_dir: Path, tmp_path: Path) -> None:
    from engineering_hub.journaler.engine import _write_relation_link
    from engineering_hub.memory.service import MemoryResult

    path = _today(journal_dir)
    path.write_text("#+title: today\n\n* Notes\n", encoding="utf-8")
    before = path.read_text()
    hit = MemoryResult(
        id=1, content="Journaler daily summary (2026-04-15):\nASTM scope.", source="journaler",
        similarity=0.9, tags=["daily_summary", "2026-04-15"], created_at="2026-04-15T10:00:00",
    )
    _write_relation_link(journal_dir, tmp_path / ".journaler", hit)
    assert path.read_text() == before
    [item] = gate.queue.pending()
    assert item.heading == "Journaler Cross-References" and item.source == "journaler.cross-ref"


def test_gated_append_to_named_file(gate: JournalGate, tmp_path: Path) -> None:
    note = tmp_path / "note.org"
    note.write_text("* A\n", encoding="utf-8")
    gated_append(note, "A", "text", source="t")
    assert note.read_text() == "* A\n"
    assert gate.queue.pending()[0].target == str(note.resolve())
