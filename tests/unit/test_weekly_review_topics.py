"""Weekly review continuity: journal parsing, topic hubs, previous ledger, career context."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from engineering_hub.agents.worker import AgentWorker
from engineering_hub.context.career_context import (
    build_career_context,
    career_hubs,
    journal_career_passages,
)
from engineering_hub.core.models import ParsedTask, TaskStatus
from engineering_hub.notes.org_task_parser import OrgTaskParser
from engineering_hub.notes.weekly_reader import PREAMBLE_SECTION, OrgJournalReader
from engineering_hub.orchestration.weekly_review_builder import (
    WeeklyReviewBuilder,
    extract_ledger,
)
from engineering_hub.vault.topic_hubs import (
    parse_topic_hubs,
    read_topic_hubs,
    resolve_node_path,
)

JOB_ID = "0df1449f-49f0-4fe3-8d2f-f6d9e9ac7818"
WORK_ID = "951e2ff0-47a1-4254-b7c8-c88ddb1c6ec8"

CLAUDE_MD = f"""# Agent guide

## Topic hubs

Intro text.

| Journal name | Node | ID | Kind |
|---|---|---|---|
| Resonance (incl. SLM Review, Excel Results) | resonance_acoustics | `{WORK_ID}` | work |
| Job search, new job, resume | jobsearch_resume_cv_work | `{JOB_ID}` | life |

### Headings are hints, not labels
"""


def _journal(day: date, body: str) -> str:
    return (
        ":PROPERTIES:\n:ID:       11111111-2222-3333-4444-555555555555\n:END:\n"
        f"#+title: Journal Entry {day.isoformat()}\n#+category: Journal\n"
        f"{body}"
    )


@pytest.fixture()
def vault(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.delenv("ENGINEERING_HUB_VAULT_ROOT", raising=False)
    root = tmp_path / "vault"
    (root / "journal").mkdir(parents=True)
    (root / "CLAUDE.md").write_text(CLAUDE_MD)
    (root / "20251001-jobsearch_resume_cv_work.org").write_text(
        f":PROPERTIES:\n:ID:       {JOB_ID}\n:END:\n#+title: jobsearch_resume_cv_work\n"
        "* Current status\nlatest on top\nCold outreach to three audio teams this month.\n"
    )
    today = date.today()
    (root / "journal" / f"{today.isoformat()}.org").write_text(
        _journal(
            today,
            "god i need a new job.\n\n"
            "* Today's Notes\n** Resonance\nreport setup, mech calcs.\n\n"
            "** Sesame\n:PROPERTIES:\n:ID:       aaaaaaaa-0000-0000-0000-000000000000\n:END:\n"
            "pulled the daily summary.\n"
            "* Tasks\n\n* Thoughts\nmaybe update the resume this weekend.\n"
            "* Overnight Agent Tasks\n- [ ] @career: review job search status\n",
        )
    )
    (root / "journal" / f"{(today - timedelta(days=1)).isoformat()}.org").write_text(
        _journal(today - timedelta(days=1), "* Today's Notes\n** Resonance\nrough day at home.\n")
    )
    return root


# --- journal reader --------------------------------------------------------


def test_reader_keeps_preamble_and_subheadings(vault: Path) -> None:
    entries = OrgJournalReader(vault / "journal").collect_week(days=2)
    today = entries[-1]
    assert list(today.sections)[0] == PREAMBLE_SECTION
    assert "need a new job" in today.sections[PREAMBLE_SECTION]
    notes = today.sections["Today's Notes"]
    assert "#### Resonance" in notes and "#### Sesame" in notes

    rendered = OrgJournalReader(vault / "journal").format_context(entries)
    assert f"### {PREAMBLE_SECTION}" in rendered
    assert ":PROPERTIES:" not in rendered  # drawers dropped when rendering


def test_reader_without_headings_keeps_text(tmp_path: Path) -> None:
    day = date.today()
    (tmp_path / f"{day.isoformat()}.org").write_text(_journal(day, "just a thought\n"))
    (entry,) = OrgJournalReader(tmp_path).collect_week(days=1)
    assert entry.sections == {PREAMBLE_SECTION: "just a thought\n"}


def test_task_parser_still_finds_tasks(vault: Path) -> None:
    parser = OrgTaskParser(
        vault / "journal", task_sections=["Overnight Agent Tasks"], lookback_days=1
    )
    tasks = parser.parse_tasks()
    assert [(t.agent, t.description) for t in tasks] == [("career", "review job search status")]


def test_section_bodies_keep_one_line_per_file_line(vault: Path) -> None:
    """OrgTaskParser maps body lines to file lines, so rendering must not add or drop lines."""
    path = vault / "journal" / f"{date.today().isoformat()}.org"
    raw = path.read_text()
    (entry,) = [e for e in OrgJournalReader(vault / "journal").collect_week(days=1)]
    notes_raw = raw.split("* Today's Notes", 1)[1].split("\n* Tasks", 1)[0]
    assert len(entry.sections["Today's Notes"].splitlines()) == len(notes_raw.splitlines())


# --- topic hubs ------------------------------------------------------------


def test_parse_topic_hubs_reads_kind_and_names() -> None:
    hubs = parse_topic_hubs(CLAUDE_MD)
    assert [h.node for h in hubs] == ["resonance_acoustics", "jobsearch_resume_cv_work"]
    assert hubs[0].journal_names == ("Resonance (incl. SLM Review, Excel Results)",)
    assert hubs[1].journal_names == ("Job search", "new job", "resume")
    assert hubs[1].kind == "life" and hubs[1].node_id == JOB_ID


def test_parse_topic_hubs_without_kind_column() -> None:
    md = (
        "## Topic hubs\n\n| Journal name | Node | ID |\n"
        "|---|---|---|\n| LVT | lvt | `abc` |\n"
    )
    (hub,) = parse_topic_hubs(md)
    assert hub.kind == "" and hub.node_id == "abc"


def test_resolve_node_path_scans_without_index(vault: Path) -> None:
    path = resolve_node_path(vault, JOB_ID)
    assert path is not None and path.name.startswith("20251001-jobsearch")
    assert resolve_node_path(vault, "no-such-id") is None


# --- previous review ledger -----------------------------------------------


def test_extract_ledger_stops_at_next_section() -> None:
    text = (
        "## Week at a Glance\nx\n\n"
        "## Topic Ledger\n### Active threads\n| a |\n\n## Appendix\nz\n"
    )
    assert extract_ledger(text) == "### Active threads\n| a |"
    assert extract_ledger("## Week at a Glance\nno ledger") == ""


def _settings(vault: Path, tmp_path: Path) -> SimpleNamespace:
    workspace = tmp_path / "ws"
    (workspace / "outputs" / "reviews").mkdir(parents=True)
    return SimpleNamespace(
        org_journal_dir=vault / "journal",
        output_dir=workspace / "outputs",
        workspace_dir=workspace,
        journaler_state_dir=workspace / ".journaler",
        memory_enabled=False,
        ollama_host="",
        ollama_embed_model="",
    )


def test_builder_includes_hubs_and_latest_earlier_ledger(vault: Path, tmp_path: Path) -> None:
    settings = _settings(vault, tmp_path)
    reviews = settings.output_dir / "reviews"
    (reviews / "weekly-2026-W50.md").write_text("## Topic Ledger\nold ledger\n")
    (reviews / "weekly-2026-W51.md").write_text("## Week\nx\n## Topic Ledger\nW51 ledger\n")
    current = reviews / "weekly-2026-W52.md"
    current.write_text("## Topic Ledger\nthis week's earlier run\n")

    builder = WeeklyReviewBuilder(settings)  # type: ignore[arg-type]
    with patch.object(builder, "_read_agent_work", return_value="(none)"):
        ctx = builder.build_context(days=7, output_path=current)

    assert "<topic_hubs>" in ctx and "jobsearch_resume_cv_work** [life]" in ctx
    assert "Source: weekly-2026-W51.md (Topic Ledger)" in ctx
    assert "W51 ledger" in ctx
    assert "this week's earlier run" not in ctx and "old ledger" not in ctx
    assert "(No topics in the registry yet.)" in ctx


def test_builder_handles_no_previous_review(vault: Path, tmp_path: Path) -> None:
    settings = _settings(vault, tmp_path)
    builder = WeeklyReviewBuilder(settings)  # type: ignore[arg-type]
    with patch.object(builder, "_read_agent_work", return_value="(none)"):
        current = settings.output_dir / "reviews" / "weekly-2026-W01.md"
        ctx = builder.build_context(days=7, output_path=current)
    assert "(No previous weekly review.)" in ctx


# --- career context --------------------------------------------------------


def test_career_hubs_selects_job_search_only(vault: Path) -> None:
    hubs = career_hubs(read_topic_hubs(vault))
    assert [h.node for h in hubs] == ["jobsearch_resume_cv_work"]


def test_journal_career_passages_ignore_headings(vault: Path) -> None:
    passages = journal_career_passages(vault / "journal", days=3)
    joined = "\n".join(passages)
    assert "need a new job" in joined  # preamble
    assert "update the resume" in joined  # under Thoughts
    assert "mech calcs" not in joined and "rough day" not in joined


def test_build_career_context(vault: Path) -> None:
    block = build_career_context(vault / "journal")
    assert block.startswith("## Career context from the vault")
    assert "Cold outreach to three audio teams" in block
    assert ":PROPERTIES:" not in block
    assert build_career_context(None) == ""


class _RecordingBackend:
    def __init__(self) -> None:
        self.user_message = ""

    def complete(self, system: str, user_message: str, max_tokens: int) -> str:
        self.user_message = user_message
        return "ok"


def _task(agent: str) -> ParsedTask:
    return ParsedTask(
        agent=agent,
        status=TaskStatus.PENDING,
        description="what next?",
        start_line=0,
        end_line=0,
        raw_block=f"@{agent}: what next?",
    )


@pytest.mark.parametrize(("agent", "expected"), [("career", True), ("research", False)])
def test_worker_adds_career_context_only_for_career_coach(
    vault: Path, tmp_path: Path, agent: str, expected: bool
) -> None:
    backend = _RecordingBackend()
    worker = AgentWorker(
        backend=backend,  # type: ignore[arg-type]
        output_dir=tmp_path / "out",
        prompts_dir=Path("prompts"),
        org_journal_dir=vault / "journal",
    )
    with patch.object(worker, "_prompt_loader") as loader:
        loader.get_prompt.return_value = "system"
        result = worker.execute(_task(agent), context="Project context")
    assert result.success, result.error_message
    assert ("Career context from the vault" in backend.user_message) is expected
    assert "Project context" in backend.user_message


@pytest.mark.parametrize(
    ("agent", "expected"),
    [("career", "career-coach"), ("job-search", "career-coach"), ("weekly", "weekly-reviewer"),
     ("research", "research"), ("not-an-agent", "research")],
)
def test_overnight_task_aliases_resolve(agent: str, expected: str) -> None:
    assert _task(agent).agent_type.value == expected


def test_builder_marks_stale_previous_review(vault: Path, tmp_path: Path) -> None:
    settings = _settings(vault, tmp_path)
    reviews = settings.output_dir / "reviews"
    (reviews / "weekly-2026-W11.md").write_text("## Week at a Glance\nold\n")
    builder = WeeklyReviewBuilder(settings)  # type: ignore[arg-type]
    with patch.object(builder, "_read_agent_work", return_value="(none)"):
        ctx = builder.build_context(days=7, output_path=reviews / "weekly-2026-W53.md")
    assert "weekly-2026-W11.md (no Topic Ledger; review text follows) — 42 weeks ago" in ctx
