"""Director schedules, job runners and the command bodies."""

from __future__ import annotations

import json
import os
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from engineering_hub.director import commands as dcmd
from engineering_hub.director.jobs import (
    DEFAULT_JOBS,
    Director,
    DirectorState,
    JobContext,
    JobResult,
    JobSpec,
    is_due,
    load_job_specs,
    next_run,
    pick_notes_for_review,
)
from engineering_hub.director.queue import KIND_APPEND, KIND_REPORT, ReviewItem, ReviewQueue
from tests.unit.vault_fixtures import ACOUSTICS_ID, make_vault

MON_0900 = datetime(2026, 12, 14, 9, 0)  # a Monday


class FakeBackend:
    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.calls = 0

    def complete(self, system: str, user_message: str, max_tokens: int) -> str:
        self.calls += 1
        return self.reply


# --------------------------------------------------------------------------- schedule


def test_daily_runs_once_after_its_time() -> None:
    spec = JobSpec.from_dict({"name": "h", "job": "vault-health", "every": "daily", "at": "07:00"})
    assert is_due(spec, None, MON_0900)
    assert not is_due(spec, MON_0900.replace(hour=7, minute=30), MON_0900)
    assert is_due(spec, MON_0900 - timedelta(days=1), MON_0900)
    # Before 07:00 the last slot is yesterday's.
    early = MON_0900.replace(hour=6)
    assert not is_due(spec, early - timedelta(hours=20), early)
    assert next_run(spec, MON_0900, MON_0900) == datetime(2026, 12, 15, 7, 0)


def test_missed_slot_runs_on_next_tick() -> None:
    spec = JobSpec.from_dict({"name": "h", "job": "vault-health", "every": "daily", "at": "02:00"})
    asleep_until = datetime(2026, 12, 16, 8, 15)
    assert is_due(spec, datetime(2026, 12, 15, 2, 1), asleep_until)


def test_weekly_on_weekday() -> None:
    spec = JobSpec.from_dict(
        {"name": "p", "job": "postmortem-patterns", "every": "weekly", "weekday": "sun", "at": "03:00"}
    )
    sun = datetime(2026, 12, 13, 3, 30)
    assert is_due(spec, sun - timedelta(days=7), sun)
    assert not is_due(spec, sun, MON_0900)
    assert next_run(spec, sun, MON_0900) == datetime(2026, 12, 20, 3, 0)


def test_interval_hours() -> None:
    spec = JobSpec.from_dict({"name": "i", "job": "postmortem-due", "every": "6h"})
    assert not is_due(spec, MON_0900 - timedelta(hours=5), MON_0900)
    assert is_due(spec, MON_0900 - timedelta(hours=6), MON_0900)
    assert next_run(spec, MON_0900 - timedelta(hours=5), MON_0900) == MON_0900 + timedelta(hours=1)


def test_disabled_job_never_due() -> None:
    spec = JobSpec.from_dict({"name": "h", "job": "vault-health", "enabled": False})
    assert not is_due(spec, None, MON_0900) and next_run(spec, None, MON_0900) is None


@pytest.mark.parametrize(
    "bad",
    [
        {"name": "x", "job": "delete-notes"},
        {"name": "x", "job": "vault-health", "every": "monthly"},
        {"name": "x", "job": "vault-health", "at": "7am"},
        {"name": "x", "job": "vault-health", "every": "weekly", "weekday": "funday"},
    ],
)
def test_bad_specs_rejected(bad) -> None:
    with pytest.raises(ValueError):
        JobSpec.from_dict(bad)


def test_defaults_and_options() -> None:
    specs = load_job_specs(None)
    assert [s.kind for s in specs] == [d["job"] for d in DEFAULT_JOBS]
    review = next(s for s in specs if s.kind == "note-review")
    assert review.uses_llm and review.options == {"notes_per_run": 1}
    with pytest.raises(ValueError):
        load_job_specs([{"job": "vault-health"}, {"job": "vault-health"}])
    assert load_job_specs([]) == []


# --------------------------------------------------------------------------- director loop


def _director(tmp_path: Path, specs, runners=None, backend=None) -> Director:
    return Director(
        specs=specs,
        queue=ReviewQueue.for_state_dir(tmp_path / ".journaler"),
        state=DirectorState(tmp_path / ".journaler" / "director" / "state.json"),
        roam_dir=tmp_path / "roam",
        output_dir=tmp_path / "outputs",
        state_dir=tmp_path / ".journaler",
        backend_factory=backend,
        runners=runners,
    )


def test_run_records_state_queues_reports_and_isolates_failures(tmp_path: Path) -> None:
    def good(spec, ctx):
        return JobResult(True, "fine", [ReviewItem(kind=KIND_REPORT, source="d", title="r", target="/x.md")])

    def bad(spec, ctx):
        raise RuntimeError("boom")

    specs = load_job_specs([
        {"name": "a", "job": "vault-health"},
        {"name": "b", "job": "postmortem-due"},
    ])
    d = _director(tmp_path, specs, runners={"vault-health": good, "postmortem-due": bad})
    lines: list[str] = []
    assert d.run(MON_0900, out=lines.append) == 1
    assert any("a: ok: fine, 1 report(s) queued" in ln for ln in lines)
    assert any("b: FAILED: error: boom" in ln for ln in lines)
    assert len(d.queue.pending()) == 1

    state = DirectorState(tmp_path / ".journaler" / "director" / "state.json")
    assert state.last_run("a") == MON_0900 and state.job_record("b")["ok"] is False
    # Nothing due again until tomorrow's slot.
    assert d.run(MON_0900 + timedelta(minutes=5), out=lines.append) == 0
    assert lines[-1] == "No jobs due."


def test_llm_job_skipped_without_backend(tmp_path: Path) -> None:
    called = []
    specs = load_job_specs([{"name": "r", "job": "note-review"}])
    d = _director(tmp_path, specs, runners={"note-review": lambda s, c: called.append(1)})
    lines: list[str] = []
    assert d.run(MON_0900, out=lines.append) == 0
    assert not called and "no LLM backend" in lines[-1]


def test_dry_run_changes_nothing(tmp_path: Path) -> None:
    specs = load_job_specs([{"name": "a", "job": "vault-health"}])
    d = _director(tmp_path, specs, runners={"vault-health": lambda s, c: JobResult(True, "would", [])})
    d.run(MON_0900, dry_run=True, out=lambda s: None)
    assert d.state.last_run("a") is None
    assert not (tmp_path / ".journaler" / "director" / "state.json").exists()


def test_run_named_job_even_if_not_due_and_unknown_name(tmp_path: Path) -> None:
    ran = []
    specs = load_job_specs([{"name": "a", "job": "vault-health"}])
    d = _director(tmp_path, specs, runners={"vault-health": lambda s, c: ran.append(1) or JobResult(True, "x")})
    d.state.record("a", MON_0900, ok=True, summary="")
    assert d.run(MON_0900, only=["a"], out=lambda s: None) == 0 and ran == [1]
    assert d.run(MON_0900, only=["nope"], out=lambda s: None) == 1


# --------------------------------------------------------------------------- real runners on a fixture vault


@pytest.fixture
def vault(tmp_path: Path) -> Path:
    return make_vault(tmp_path / "roam")


def test_vault_health_job_queues_report(tmp_path: Path, vault: Path) -> None:
    specs = load_job_specs([{"name": "vault-health", "job": "vault-health"}])
    d = _director(tmp_path, specs)
    assert d.run(MON_0900, out=lambda s: None) == 0
    [item] = d.queue.pending()
    assert item.kind == KIND_REPORT and item.title.startswith("Vault health 2026-12-14:")
    assert "notes" in item.title and Path(item.target).is_file()
    assert (tmp_path / ".journaler" / "vault_health").is_dir()
    assert Path(item.target).read_text().startswith("# Vault health")


def test_pick_notes_skips_journals_agent_output_and_recent_reviews(tmp_path: Path, vault: Path) -> None:
    state = DirectorState(tmp_path / "s.json")
    spec = JobSpec.from_dict({"name": "r", "job": "note-review", "notes_per_run": 10, "min_words": 0})
    ctx = JobContext(roam_dir=vault, output_dir=tmp_path, state_dir=tmp_path, director_state=state, now=MON_0900)
    picks = pick_notes_for_review(spec, ctx)
    assert picks and all(p.startswith("projects/") for p in picks)
    # Newest first.
    os.utime(vault / "projects/dla_tool.org", (2_000_000_000, 2_000_000_000))
    assert pick_notes_for_review(spec, ctx)[0] == "projects/dla_tool.org"
    state.mark_reviewed("projects/dla_tool.org", MON_0900.date() - timedelta(days=3))
    assert "projects/dla_tool.org" not in pick_notes_for_review(spec, ctx)
    state.mark_reviewed("projects/dla_tool.org", MON_0900.date() - timedelta(days=40))
    assert "projects/dla_tool.org" in pick_notes_for_review(spec, ctx)


def test_note_review_job_writes_review_and_queues_it(tmp_path: Path, vault: Path) -> None:
    backend = FakeBackend(json.dumps({"summary": "ok", "suggestions": [
        {"type": "add_link", "target_id": ACOUSTICS_ID, "where": "Mentions", "rationale": "r", "confidence": 0.9}
    ]}))
    specs = load_job_specs([{"name": "note-review", "job": "note-review", "min_words": 0}])
    d = _director(tmp_path, specs, backend=lambda: backend)
    before = {p: p.read_text() for p in vault.rglob("*.org")}
    assert d.run(MON_0900, out=lambda s: None) == 0
    assert backend.calls == 1
    [item] = d.queue.pending()
    assert item.title.startswith("Note review: projects/") and item.target.endswith(".org")
    assert Path(item.target).parent == tmp_path / "outputs" / "note-reviews"
    assert {p: p.read_text() for p in vault.rglob("*.org")} == before  # notes untouched
    reviewed = d.state.data["reviewed_notes"]
    assert list(reviewed.values()) == ["2026-12-14"]


def test_postmortem_due_with_none_queues_nothing(tmp_path: Path, vault: Path) -> None:
    specs = load_job_specs([{"name": "pm", "job": "postmortem-due"}])
    d = _director(tmp_path, specs)
    lines: list[str] = []
    assert d.run(MON_0900, out=lines.append) == 0
    assert "no post-mortems due" in lines[-1] and d.queue.pending() == []


def test_postmortem_patterns_with_no_notes_is_not_a_failure(tmp_path: Path, vault: Path) -> None:
    specs = load_job_specs([{"name": "pp", "job": "postmortem-patterns"}])
    d = _director(tmp_path, specs, backend=lambda: FakeBackend("{}"))
    assert d.run(MON_0900, out=lambda s: None) == 0


# --------------------------------------------------------------------------- commands


def _journal(tmp_path: Path) -> Path:
    path = tmp_path / "j.org"
    path.write_text("* Notes\nmine\n", encoding="utf-8")
    return path


def test_accept_applies_write_and_marks_report_read(tmp_path: Path) -> None:
    q = ReviewQueue.for_state_dir(tmp_path)
    j = _journal(tmp_path)
    w = q.add(ReviewItem(kind=KIND_APPEND, source="s", title="w", target=str(j), heading="Notes", text="agent"))
    r = q.add(ReviewItem(kind=KIND_REPORT, source="s", title="r", target=str(tmp_path / "r.md")))
    lines: list[str] = []
    assert dcmd.run_accept(q, [w.id[:6], r.id[:6]], out=lines.append) == 0
    assert "agent" in j.read_text() and q.pending() == []
    assert {i.status for i in q.history()} == {"accepted"}


def test_accept_blocked_by_emacs_keeps_item(tmp_path: Path) -> None:
    q = ReviewQueue.for_state_dir(tmp_path)
    j = _journal(tmp_path)
    os.symlink("x", j.with_name(f".#{j.name}"))
    w = q.add(ReviewItem(kind=KIND_APPEND, source="s", title="w", target=str(j), heading="Notes", text="agent"))
    lines: list[str] = []
    assert dcmd.run_accept(q, [w.id], out=lines.append) == 1
    assert "not applied" in lines[-1] and q.pending()[0].note
    assert dcmd.run_accept(q, [w.id], force=True, out=lines.append) == 0


def test_reject_all_reports_and_listing(tmp_path: Path) -> None:
    q = ReviewQueue.for_state_dir(tmp_path)
    j = _journal(tmp_path)
    q.add(ReviewItem(kind=KIND_APPEND, source="s", title="keep me", target=str(j), heading="Notes", text="a"))
    q.add(ReviewItem(kind=KIND_REPORT, source="s", title="old report", target="/r.md"))
    lines: list[str] = []
    dcmd.run_queue_list(q, out=lines.append)
    text = "\n".join(lines)
    assert "Changes to your notes (1)" in text and "Reports (1)" in text and "j.org › Notes" in text
    assert dcmd.run_reject(q, [], reports_only=True, reason="seen", out=lines.append) == 0
    assert [i.title for i in q.pending()] == ["keep me"]
    lines.clear()
    dcmd.run_queue_list(q, history=True, out=lines.append)
    assert "rejected" in lines[0] and "(seen)" in lines[0]
    assert dcmd.run_show(q, q.pending()[0].id, out=lines.append) == 0
    assert any("Append under '* Notes'" in ln for ln in lines)


def test_status_and_loop(tmp_path: Path) -> None:
    specs = load_job_specs([{"name": "a", "job": "vault-health", "at": "07:00"}])
    d = _director(tmp_path, specs, runners={"vault-health": lambda s, c: JobResult(True, "fine")})
    lines: list[str] = []
    dcmd.run_status(d, out=lines.append)
    assert "never run" in "\n".join(lines) and "due now" in "\n".join(lines)
    sleeps: list[float] = []
    dcmd.run_loop(d, tick_minutes=1, out=lines.append, sleep=sleeps.append, max_ticks=2)
    assert sleeps == [60] and d.state.last_run("a") is not None
