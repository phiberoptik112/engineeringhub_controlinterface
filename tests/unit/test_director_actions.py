"""Hub action registry (director.actions) and its use from the chat router."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from engineering_hub.director.actions import (
    READ,
    RISKS,
    RUN,
    WRITE,
    ActionError,
    HubActions,
    resolve_agent,
    validate_args,
)
from engineering_hub.director.gate import configure_gate
from engineering_hub.director.queue import KIND_REPORT, ReviewItem, ReviewQueue
from engineering_hub.journaler import chat_router


class _FakeBackend:
    def __init__(self, reply: str = "agent reply") -> None:
        self.reply = reply
        self.calls: list[tuple[str, str]] = []

    def complete(self, system: str, user_message: str, max_tokens: int) -> str:
        self.calls.append((system, user_message))
        return self.reply


class _FakeDelegator:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str, object]] = []

    def delegate(self, agent_type: str, description: str, project_id=None) -> str:
        self.calls.append((agent_type, description, project_id))
        return f"@{agent_type} did: {description}"

    def list_skills(self) -> list:
        return []

    def resolve_agent_type(self, name: str) -> str | None:
        return resolve_agent(name)


@pytest.fixture(autouse=True)
def _no_gate():
    configure_gate(None)
    yield
    configure_gate(None)


@pytest.fixture()
def settings(tmp_path: Path) -> SimpleNamespace:
    journal = tmp_path / "vault" / "journal"
    journal.mkdir(parents=True)
    workspace = tmp_path / "ws"
    (workspace / "outputs").mkdir(parents=True)
    return SimpleNamespace(
        org_journal_dir=journal,
        output_dir=workspace / "outputs",
        workspace_dir=workspace,
        journaler_state_dir=workspace / ".journaler",
        prompts_dir=Path("prompts"),
        max_tokens=1000,
        memory_enabled=False,
        ollama_host="",
        ollama_embed_model="",
        director_jobs=[],
        director_quiet_seconds=0,
        llm_provider="fake",
        llm_profiles=None,
    )


# --- registry --------------------------------------------------------------


def test_registry_specs_are_well_formed(settings: SimpleNamespace) -> None:
    hub = HubActions(settings)
    names = [s.name for s in hub.specs()]
    assert len(names) == len(set(names))
    assert {"weekly_review", "run_agent", "queue_overnight_task", "review_queue"} <= set(names)
    for spec in hub.specs():
        assert spec.risk in RISKS
        assert spec.parameters["type"] == "object"
        schema = spec.tool_schema()
        assert schema["name"] == spec.name and "input_schema" in schema
    risks = {s.name: s.risk for s in hub.specs()}
    assert risks["search_vault"] == READ
    assert risks["weekly_review"] == RUN
    assert risks["accept_items"] == WRITE


def test_validate_args_defaults_coercion_and_errors(settings: SimpleNamespace) -> None:
    spec = HubActions(settings).get("weekly_review")
    assert validate_args(spec, {}) == {"days": 7}
    assert validate_args(spec, {"days": "10", "focus": None}) == {"days": 10}
    with pytest.raises(ActionError, match="unknown argument"):
        validate_args(spec, {"weeks": 2})
    with pytest.raises(ActionError, match="≤ 31"):
        validate_args(spec, {"days": 90})
    with pytest.raises(ActionError, match="must be integer"):
        validate_args(spec, {"days": True})
    with pytest.raises(ActionError, match="missing required"):
        validate_args(HubActions(settings).get("run_agent"), {"agent": "career"})


def test_run_reports_unknown_action_and_bad_args(settings: SimpleNamespace) -> None:
    hub = HubActions(settings)
    result = hub.run("make_coffee")
    assert not result.ok and "Known actions" in result.text
    result = hub.run("run_agent", {"agent": "career"})
    assert not result.ok and "missing required argument 'task'" in result.text


def test_list_agents_includes_aliases(settings: SimpleNamespace) -> None:
    result = HubActions(settings).run("list_agents")
    assert result.ok
    assert "career-coach" in result.data["agents"]
    assert "job-search" in result.text


# --- agents and the weekly review -----------------------------------------


def test_run_agent_uses_delegator_with_alias(settings: SimpleNamespace) -> None:
    delegator = _FakeDelegator()
    result = HubActions(settings, delegator=delegator).run(
        "run_agent", {"agent": "job-search", "task": "what next?"}
    )
    assert result.ok
    assert delegator.calls == [("career-coach", "what next?", None)]


def test_run_agent_without_delegator_runs_worker(settings: SimpleNamespace) -> None:
    backend = _FakeBackend("research notes")
    hub = HubActions(settings, backend_factory=lambda: backend)
    with patch("engineering_hub.agents.worker.PromptLoader.get_prompt", return_value="system"):
        result = hub.run("run_agent", {"agent": "research", "task": "compare horns"})
    assert result.ok, result.text
    assert result.text == "research notes"
    assert result.output_path is not None and result.output_path.exists()


def test_unknown_agent_is_refused(settings: SimpleNamespace) -> None:
    result = HubActions(settings, delegator=_FakeDelegator()).run(
        "run_agent", {"agent": "nope", "task": "x"}
    )
    assert not result.ok and "list_agents" in result.text


def test_weekly_review_writes_report_with_assembled_week(settings: SimpleNamespace) -> None:
    (settings.org_journal_dir / f"{date.today().isoformat()}.org").write_text(
        "#+title: today\n* Today's Notes\nmech calcs for the report\n"
    )
    backend = _FakeBackend("## Week at a Glance\nquiet week")
    hub = HubActions(settings, backend_factory=lambda: backend)
    with patch(
        "engineering_hub.orchestration.weekly_review_builder.WeeklyReviewBuilder._read_agent_work",
        return_value="(none)",
    ):
        result = hub.run("weekly_review", {"days": 3, "focus": "job search"})
    assert result.ok, result.text
    assert result.output_path.parent.name == "reviews"
    assert result.output_path.read_text().startswith("## Week at a Glance")
    _, user_message = backend.calls[0]
    assert "<journal_content>" in user_message and "mech calcs" in user_message
    assert "USER FOCUS: job search" in user_message


def test_run_agent_weekly_reviewer_goes_through_weekly_review(settings: SimpleNamespace) -> None:
    delegator = _FakeDelegator()
    hub = HubActions(settings, delegator=delegator, backend_factory=lambda: _FakeBackend("ok"))
    with patch(
        "engineering_hub.orchestration.weekly_review_builder.WeeklyReviewBuilder._read_agent_work",
        return_value="(none)",
    ):
        result = hub.run("run_agent", {"agent": "weekly", "task": "how was my week"})
    assert result.ok and result.output_path is not None
    assert delegator.calls == []  # not the one-line /agent path


# --- journal and review queue ---------------------------------------------


def test_queue_overnight_task_appends_one_line(settings: SimpleNamespace) -> None:
    result = HubActions(settings).run(
        "queue_overnight_task", {"agent": "career", "task": "review the\n job search status"}
    )
    assert result.ok, result.text
    today = settings.org_journal_dir / f"{date.today().isoformat()}.org"
    text = today.read_text()
    assert "* Overnight Agent Tasks" in text
    assert "- [ ] @career-coach: review the job search status" in text


def test_queue_overnight_task_rejects_unknown_agent(settings: SimpleNamespace) -> None:
    result = HubActions(settings).run("queue_overnight_task", {"agent": "nope", "task": "x"})
    assert not result.ok
    assert not any(settings.org_journal_dir.iterdir())


def _seed_report(settings: SimpleNamespace) -> ReviewItem:
    queue = ReviewQueue.for_state_dir(settings.journaler_state_dir)
    return queue.add(
        ReviewItem(kind=KIND_REPORT, source="director.vault-health", title="Vault health",
                   text="3 broken links")
    )


def test_review_queue_show_accept_reject(settings: SimpleNamespace) -> None:
    hub = HubActions(settings)
    assert hub.run("review_queue").text == "Review queue is empty."

    first = _seed_report(settings)
    listing = hub.run("review_queue")
    assert listing.ok and listing.format == "text" and "Vault health" in listing.text
    assert listing.as_markdown().startswith("```text")

    shown = hub.run("show_item", {"item_id": first.id[:8]})
    assert shown.ok and "3 broken links" in shown.text

    assert not hub.run("accept_items", {}).ok  # nothing named
    accepted = hub.run("accept_items", {"item_ids": [first.id[:8]]})
    assert accepted.ok and "marked read" in accepted.text

    second = _seed_report(settings)
    rejected = hub.run("reject_items", {"item_ids": [second.id], "reason": "seen it"})
    assert rejected.ok and "rejected" in rejected.text
    assert hub.run("review_queue").text == "Review queue is empty."


def test_director_status_and_unknown_job(settings: SimpleNamespace) -> None:
    hub = HubActions(settings)
    status = hub.run("director_status")
    assert status.ok and "Review queue:" in status.text
    result = hub.run("run_job", {"job": "vault-health"})
    assert not result.ok and "Configured jobs: none" in result.text


def test_search_vault_passes_arguments(settings: SimpleNamespace) -> None:
    with patch(
        "engineering_hub.agents.tools.handle_search_vault", return_value="### a passage"
    ) as search:
        result = HubActions(settings).run("search_vault", {"query": "horn", "k": 3})
    assert result.ok and result.text == "### a passage"
    assert search.call_args.args[0] == {"query": "horn", "k": 3}


# --- chat router ------------------------------------------------------------


class _FakeEngine:
    def __init__(self) -> None:
        self.turns: list[tuple[str, str]] = []

    def inject_turn(self, user: str, assistant: str) -> None:
        self.turns.append((user, assistant))


def _route(message: str, agent: str, run_action) -> tuple[chat_router.RoutedChatResult, list]:
    commands: list[str] = []
    payload = {"agent_type": agent, "description": message}
    with patch.object(
        chat_router, "classify_journaler_intent", return_value=("immediate_task", payload)
    ):
        routed = chat_router.route_natural_language_task(
            message,
            engine=_FakeEngine(),  # type: ignore[arg-type]
            delegator=_FakeDelegator(),  # type: ignore[arg-type]
            mode="immediate",
            pending_tasks_file=Path("pending.org"),
            run_agent_command=lambda cmd: commands.append(cmd) or "agent text",
            run_action=run_action,
        )
    return routed, commands


def test_router_sends_weekly_reviewer_to_the_action() -> None:
    calls: list[tuple[str, dict]] = []
    routed, commands = _route(
        "how was my week", "weekly-reviewer", lambda n, a: calls.append((n, a)) or "review"
    )
    assert calls == [("weekly_review", {"focus": "how was my week"})]
    assert commands == [] and routed.dispatched and "review" in routed.response


def test_router_keeps_agent_command_for_other_agents_and_without_actions() -> None:
    _, commands = _route("what should I apply to", "career", lambda n, a: "unused")
    assert commands == ["/agent career-coach what should I apply to"]
    _, commands = _route("how was my week", "weekly-reviewer", None)
    assert commands == ["/agent weekly-reviewer how was my week"]


def test_hub_action_runner_formats_results(settings: SimpleNamespace) -> None:
    run = chat_router.hub_action_runner(settings, None)
    assert run("review_queue", {}).startswith("```text")
    assert run("nope", {}).startswith("**nope failed:**")
