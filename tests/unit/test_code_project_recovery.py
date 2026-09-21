"""Tests for code-engineer missing-project recovery in Journaler chat."""

from __future__ import annotations

from typing import Any

from engineering_hub.journaler.chat_server import run_agent_command
from engineering_hub.journaler.code_project_recovery import (
    attach_project_flag,
    detect_unknown_code_project,
    format_recovery_hint,
    recover_unknown_code_project,
    resolve_project_choice,
)


UNKNOWN = (
    "Code-engineer task failed: Unknown code project 'None'. "
    "Registered: engineering-hub"
)


def test_detect_unknown_code_project_from_error() -> None:
    recovery = detect_unknown_code_project(UNKNOWN)
    assert recovery is not None
    assert recovery.attempted == "None"
    assert recovery.registered == ("engineering-hub",)


def test_detect_unknown_code_project_prefers_supplied_names() -> None:
    recovery = detect_unknown_code_project(UNKNOWN, ["hub", "other"])
    assert recovery is not None
    assert recovery.registered == ("hub", "other")


def test_detect_ignores_unrelated_failures() -> None:
    assert detect_unknown_code_project("Agent task failed: timeout") is None


def test_format_recovery_hint_lists_projects() -> None:
    recovery = detect_unknown_code_project(UNKNOWN)
    assert recovery is not None
    hint = format_recovery_hint(recovery)
    assert "--project" in hint
    assert "`engineering-hub`" in hint
    assert "/agent code-engineer" in hint


def test_format_recovery_hint_when_none_registered() -> None:
    recovery = detect_unknown_code_project(
        "The code-engineer agent is unavailable: no code projects are configured.",
        registered=(),
    )
    assert recovery is not None
    hint = format_recovery_hint(recovery)
    assert "/project scratch" in hint
    assert "/project new" in hint


def test_detect_unavailable_without_projects() -> None:
    recovery = detect_unknown_code_project(
        "The code-engineer agent is unavailable: no code projects are configured."
    )
    assert recovery is not None
    assert recovery.attempted == ""


def test_attach_project_flag_appends_and_replaces() -> None:
    cmd = "/agent code-engineer design a latex pipeline"
    assert (
        attach_project_flag(cmd, "engineering-hub")
        == "/agent code-engineer design a latex pipeline --project engineering-hub"
    )
    with_flag = "/agent code-engineer do it --project wrong --backend mlx"
    attached = attach_project_flag(with_flag, "engineering-hub")
    assert "--project engineering-hub" in attached
    assert "--project wrong" not in attached
    assert "--backend mlx" in attached


def test_resolve_project_choice_index_name_and_yes() -> None:
    names = ["engineering-hub", "other-repo"]
    assert resolve_project_choice("1", names) == "engineering-hub"
    assert resolve_project_choice("2", names) == "other-repo"
    assert resolve_project_choice("other-repo", names) == "other-repo"
    assert resolve_project_choice("ENGINEERING-HUB", names) == "engineering-hub"
    assert resolve_project_choice("y", names) is None
    assert resolve_project_choice("y", ["only"]) == "only"
    assert resolve_project_choice("yes", ["only"]) == "only"
    assert resolve_project_choice("", names) is None
    assert resolve_project_choice("9", names) is None
    assert resolve_project_choice("nope", names) is None


def test_recover_noninteractive_appends_hint() -> None:
    out = recover_unknown_code_project(
        agent_cmd="/agent code-engineer do it",
        result=UNKNOWN,
        registered=["engineering-hub"],
        run_agent=lambda cmd: f"retried:{cmd}",
    )
    assert "Unknown code project" in out
    assert "--project engineering-hub" in out
    assert "retried:" not in out


def test_recover_interactive_retries_with_choice() -> None:
    retried: list[str] = []

    def run_agent(cmd: str) -> str:
        retried.append(cmd)
        return "completed"

    announced: list[str] = []
    out = recover_unknown_code_project(
        agent_cmd="/agent code-engineer do it",
        result=UNKNOWN,
        registered=["engineering-hub"],
        run_agent=run_agent,
        choose_project=lambda rec: "engineering-hub",
        on_retry=announced.append,
    )
    assert out == "completed"
    assert announced == ["engineering-hub"]
    assert retried == [
        "/agent code-engineer do it --project engineering-hub"
    ]


def test_recover_interactive_cancel_keeps_hint() -> None:
    out = recover_unknown_code_project(
        agent_cmd="/agent code-engineer do it",
        result=UNKNOWN,
        registered=["engineering-hub"],
        run_agent=lambda cmd: "should-not-run",
        choose_project=lambda rec: None,
    )
    assert "Cancelled" in out
    assert "Unknown code project" in out
    assert "should-not-run" not in out


def test_recover_prompts_when_no_projects_registered() -> None:
    retried: list[str] = []
    out = recover_unknown_code_project(
        agent_cmd="/agent code-engineer do it",
        result="The code-engineer agent is unavailable: no code projects are configured.",
        registered=[],
        run_agent=lambda cmd: retried.append(cmd) or "ok",
        choose_project=lambda rec: "scratch-demo",
    )
    assert out == "ok"
    assert retried == ["/agent code-engineer do it --project scratch-demo"]


class _Delegator:
    def code_project_names(self) -> list[str]:
        return ["engineering-hub"]


def test_run_agent_command_retries_when_picker_returns_name(
    monkeypatch: Any,
) -> None:
    calls: list[str] = []

    def fake_handle(message: str, *args: Any, **kwargs: Any) -> str:
        calls.append(message)
        if "--project" not in message:
            return UNKNOWN
        return "**Code Engineer Agent — completed**"

    monkeypatch.setattr(
        "engineering_hub.journaler.chat_server._handle_agent_command",
        fake_handle,
    )
    out = run_agent_command(
        "/agent code-engineer design a latex pipeline",
        _Delegator(),  # type: ignore[arg-type]
        object(),  # type: ignore[arg-type]
        choose_project=lambda rec: "engineering-hub",
    )
    assert "completed" in out
    assert "--project engineering-hub" in calls[-1]


def test_run_agent_command_http_path_appends_hint(monkeypatch: Any) -> None:
    def fake_handle(message: str, *args: Any, **kwargs: Any) -> str:
        return UNKNOWN

    monkeypatch.setattr(
        "engineering_hub.journaler.chat_server._handle_agent_command",
        fake_handle,
    )
    out = run_agent_command(
        "/agent code-engineer design a latex pipeline",
        _Delegator(),  # type: ignore[arg-type]
        object(),  # type: ignore[arg-type]
    )
    assert "Unknown code project" in out
    assert "--project engineering-hub" in out
    assert "/project scratch" in out
