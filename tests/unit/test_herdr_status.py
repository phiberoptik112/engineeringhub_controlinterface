"""Unit tests for Herdr pane status reporting."""

from __future__ import annotations

from unittest.mock import patch

import pytest

from engineering_hub import herdr_status


@pytest.fixture(autouse=True)
def _isolate_herdr(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in ("HERDR_ENV", "HERDR_BIN_PATH", "HERDR_PANE_ID"):
        monkeypatch.delenv(key, raising=False)
    herdr_status.configure(
        agent="journaler",
        resume_argv=None,
        session_id_provider=None,
    )


def _enable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HERDR_ENV", "1")
    monkeypatch.setenv("HERDR_BIN_PATH", "/usr/local/bin/herdr")
    monkeypatch.setenv("HERDR_PANE_ID", "w1:p1")


def _state(argv: list[str]) -> str:
    return argv[argv.index("--state") + 1]


def _seq(argv: list[str]) -> int:
    return int(argv[argv.index("--seq") + 1])


def test_report_noop_without_herdr_env() -> None:
    with patch("engineering_hub.herdr_status.subprocess.run") as run:
        herdr_status.report("idle", agent="journaler")
    run.assert_not_called()


def test_report_noop_when_pane_id_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HERDR_ENV", "1")
    monkeypatch.setenv("HERDR_BIN_PATH", "/usr/local/bin/herdr")
    with patch("engineering_hub.herdr_status.subprocess.run") as run:
        herdr_status.report("working", agent="journaler")
    run.assert_not_called()


def test_report_argv_includes_source_state_and_increasing_seq(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _enable(monkeypatch)
    with patch("engineering_hub.herdr_status.subprocess.run") as run:
        herdr_status.report(
            "working",
            "responding",
            agent="journaler",
            resume_argv=["engineering-hub", "journaler", "chat"],
            session_id="conv-1",
        )
        herdr_status.report("idle", "waiting for input", agent="journaler")

    first = run.call_args_list[0].args[0]
    second = run.call_args_list[1].args[0]
    assert first[0] == "/usr/local/bin/herdr"
    assert first[1:4] == ["pane", "report-agent", "w1:p1"]
    assert first[first.index("--source") + 1] == "engineering-hub"
    assert first[first.index("--agent") + 1] == "journaler"
    assert _state(first) == "working"
    assert first[first.index("--message") + 1] == "responding"
    assert first[first.index("--agent-session-id") + 1] == "conv-1"
    assert first[first.index("--") + 1 :] == ["engineering-hub", "journaler", "chat"]
    assert _state(second) == "idle"
    assert _seq(second) > _seq(first)


def test_report_swallows_subprocess_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    _enable(monkeypatch)
    with patch(
        "engineering_hub.herdr_status.subprocess.run",
        side_effect=OSError("missing"),
    ):
        herdr_status.report("working", agent="orchestrator")


def test_span_reports_working_then_idle(monkeypatch: pytest.MonkeyPatch) -> None:
    _enable(monkeypatch)
    with patch("engineering_hub.herdr_status.subprocess.run") as run:
        with herdr_status.span("working", "responding", agent="journaler"):
            pass
    states = [_state(call.args[0]) for call in run.call_args_list]
    assert states == ["working", "idle"]
