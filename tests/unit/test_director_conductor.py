"""The conductor: plain-language requests → Hub actions, with confirmation."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
import requests

from engineering_hub.agents.backends import LLMBackendError, ToolAwareResponse, ToolCall
from engineering_hub.director.actions import ActionResult, HubActions
from engineering_hub.director.conductor import (
    PASS_TOKEN,
    Conductor,
    ConductorReply,
    build_conductor,
    format_reply,
)
from engineering_hub.llm.openai_compat import OpenAICompatBackend


class _RecordingHub(HubActions):
    """Real specs and risks; run() records instead of touching the workspace."""

    def __init__(self) -> None:
        super().__init__(settings=None)
        self.ran: list[tuple[str, dict]] = []

    def run(self, name: str, args: dict | None = None) -> ActionResult:
        self.ran.append((name, dict(args or {})))
        if name == "weekly_review":
            return ActionResult(True, "## Week at a Glance\nquiet", output_path=Path("/tmp/w.md"))
        return ActionResult(True, f"{name} result")


class _ScriptedBackend:
    """Returns queued responses; records every messages list it was sent."""

    def __init__(self, responses: list[ToolAwareResponse], protocol: str = "anthropic") -> None:
        self.responses = list(responses)
        self.seen: list[list[dict[str, Any]]] = []
        self.tool_protocol = protocol

    def complete_with_tools(self, system, messages, tools, max_tokens) -> ToolAwareResponse:
        assert tools and all("input_schema" in t for t in tools)
        self.seen.append([dict(m) for m in messages])
        if not self.responses:
            raise AssertionError("backend called more times than scripted")
        return self.responses.pop(0)


def _text(text: str) -> ToolAwareResponse:
    return ToolAwareResponse(text=text, stop_reason="end_turn")


def _tools(*calls: tuple[str, str, dict], text: str | None = None) -> ToolAwareResponse:
    tool_calls = [ToolCall(id=i, name=n, arguments=a) for i, n, a in calls]
    raw = {"content": ([{"type": "text", "text": text}] if text else []) + [
        {"type": "tool_use", "id": i, "name": n, "input": a} for i, n, a in calls
    ]}
    return ToolAwareResponse(text=text, tool_calls=tool_calls, stop_reason="tool_use", raw=raw)


def _conductor(
    responses, protocol="anthropic"
) -> tuple[Conductor, _RecordingHub, _ScriptedBackend]:
    hub = _RecordingHub()
    backend = _ScriptedBackend(responses, protocol)
    return Conductor(hub, backend), hub, backend


def test_pass_hands_message_back_to_journaler() -> None:
    conductor, hub, _ = _conductor([_text(PASS_TOKEN)])
    reply = conductor.handle("rough day, just writing it down")
    assert reply.passed and hub.ran == []
    assert conductor._history == []  # passed turns don't enter the director's history


@pytest.mark.parametrize("answer", [
    _text("pass"), _text("PASS."), ToolAwareResponse(text="word " * 9, stop_reason="max_tokens"),
])
def test_a_sloppy_pass_or_a_runaway_answer_goes_to_the_journaler(answer) -> None:
    conductor, hub, _ = _conductor([answer])
    assert conductor.handle("rough day").passed and not hub.ran


def test_read_action_runs_immediately_then_summarizes() -> None:
    conductor, hub, backend = _conductor([
        _tools(("t1", "review_queue", {})),
        _text("The queue is empty."),
    ])
    reply = conductor.handle("anything waiting for me?")
    assert hub.ran == [("review_queue", {})]
    assert reply.text == "The queue is empty." and reply.actions == [("review_queue", True)]
    assert not reply.awaiting_confirmation
    follow_up = backend.seen[1]
    assert follow_up[-2]["role"] == "assistant"
    result_block = follow_up[-1]["content"][0]
    assert result_block["type"] == "tool_result" and result_block["tool_use_id"] == "t1"
    assert "review_queue result" in result_block["content"]


def test_run_action_waits_for_yes() -> None:
    conductor, hub, backend = _conductor([
        _tools(("t1", "weekly_review", {"days": 10, "focus": "job search"})),
        _text("Your weekly review is saved to /tmp/w.md."),
    ])
    reply = conductor.handle("review the last 10 days, focus on the job search")
    assert reply.awaiting_confirmation and conductor.pending
    assert hub.ran == []
    assert "`weekly_review` (run): days=10, focus='job search'" in reply.text
    assert "Go ahead?" in reply.text

    reply = conductor.handle("yes")
    assert hub.ran == [("weekly_review", {"days": 10, "focus": "job search"})]
    assert not conductor.pending
    assert reply.output_paths == [Path("/tmp/w.md")]
    assert "## Week at a Glance" in format_reply(reply)
    assert "Saved to: /tmp/w.md" in backend.seen[1][-1]["content"][0]["content"]


def test_plain_no_cancels_without_a_model_call() -> None:
    conductor, hub, backend = _conductor([
        _tools(("t1", "queue_overnight_task", {"agent": "career", "task": "x"})),
    ])
    conductor.handle("queue the career coach tonight")
    reply = conductor.handle("no")
    assert reply.text == "OK, I won't run that."
    assert hub.ran == [] and len(backend.seen) == 1 and not conductor.pending


def test_other_reply_goes_back_to_the_model() -> None:
    conductor, hub, backend = _conductor([
        _tools(("t1", "weekly_review", {"days": 7})),
        _tools(("t2", "weekly_review", {"days": 14})),
        _text("Done: two-week review."),
    ])
    conductor.handle("weekly review please")
    reply = conductor.handle("make it two weeks")
    assert reply.awaiting_confirmation and hub.ran == []
    sent = backend.seen[1][-1]["content"][0]["content"]
    assert "The user replied instead: make it two weeks" in sent
    conductor.handle("go ahead")
    assert hub.ran == [("weekly_review", {"days": 14})]


def test_mixed_round_runs_reads_and_holds_the_rest() -> None:
    conductor, hub, backend = _conductor([
        _tools(("r1", "list_agents", {}), ("w1", "run_agent", {"agent": "career", "task": "t"})),
        _text("Career coach answered."),
    ])
    reply = conductor.handle("ask the career coach what to do next")
    assert hub.ran == [("list_agents", {})] and reply.awaiting_confirmation
    conductor.handle("ok")
    assert hub.ran == [("list_agents", {}), ("run_agent", {"agent": "career", "task": "t"})]
    results = backend.seen[1][-1]["content"]
    assert [r["tool_use_id"] for r in results] == ["r1", "w1"]  # one round, both results


def test_openai_protocol_message_shape() -> None:
    conductor, hub, backend = _conductor(
        [_tools(("c1", "director_status", {})), _text("Nothing due.")], protocol="openai"
    )
    conductor.handle("what's the director doing?")
    msgs = backend.seen[1]
    assert msgs[-2]["role"] == "assistant"
    assert msgs[-2]["tool_calls"][0]["function"]["name"] == "director_status"
    assert msgs[-1] == {"role": "tool", "tool_call_id": "c1",
                        "content": "[ok] director_status result"}


def test_history_carries_into_follow_ups() -> None:
    conductor, _, backend = _conductor([
        _tools(("t1", "review_queue", {})), _text("Empty."), _text(PASS_TOKEN),
    ])
    conductor.handle("anything in the queue?")
    conductor.handle("thanks")
    first_turn = backend.seen[2]
    assert first_turn[0] == {"role": "user", "content": "anything in the queue?"}
    assert first_turn[1] == {
        "role": "assistant",
        "content": "[Actions run this turn]\n- review_queue (ok): review_queue result\n\nEmpty.",
    }


def test_history_without_actions_is_plain_text() -> None:
    conductor, _, backend = _conductor([_text("Hi, what should I run?"), _text(PASS_TOKEN)])
    conductor.handle("hello director")
    conductor.handle("nothing yet")
    assert backend.seen[1][1] == {"role": "assistant", "content": "Hi, what should I run?"}


def test_history_log_truncates_long_results() -> None:
    class _LongHub(_RecordingHub):
        def run(self, name, args=None):
            return ActionResult(True, "x" * 1000)

    backend = _ScriptedBackend([_tools(("t1", "search_vault", {"query": "q"})), _text("Found.")])
    conductor = Conductor(_LongHub(), backend)
    conductor.handle("search for q")
    remembered = conductor._history[0][1]
    assert "x" * 300 + "…" in remembered and "x" * 301 not in remembered


def test_stops_after_max_steps() -> None:
    responses = [_tools((f"t{i}", "review_queue", {})) for i in range(3)]
    hub = _RecordingHub()
    conductor = Conductor(hub, _ScriptedBackend(responses), max_steps=3)
    reply = conductor.handle("loop forever")
    assert len(hub.ran) == 3 and "Stopped after 3 steps" in reply.text


def test_unknown_tool_is_reported_not_held() -> None:
    conductor, hub, backend = _conductor([
        _tools(("t1", "make_coffee", {})), _text("I can't do that."),
    ])
    reply = conductor.handle("make coffee")
    assert not reply.awaiting_confirmation and reply.text == "I can't do that."


def test_format_reply_without_text() -> None:
    assert format_reply(ConductorReply(text="")) == "Done."


# --- build_conductor ---------------------------------------------------------


def _settings(**kw) -> SimpleNamespace:
    base = dict(journaler_director_mode=True, journaler_director_profile=None,
                prompts_dir=Path("prompts"))
    base.update(kw)
    return SimpleNamespace(**base)


def test_build_conductor_off_by_default() -> None:
    assert build_conductor(_settings(journaler_director_mode=False)) is None


def test_build_conductor_needs_tool_calling() -> None:
    class _NoTools:
        def complete(self, *a):  # noqa: ANN002
            return ""

    with patch("engineering_hub.agents.backends.create_backend", return_value=_NoTools()):
        assert build_conductor(_settings()) is None
    with patch("engineering_hub.agents.backends.create_backend",
               return_value=_ScriptedBackend([])):
        conductor = build_conductor(_settings())
    assert isinstance(conductor, Conductor)
    assert "director for the user's Engineering Hub" in conductor._system  # prompts/director.txt


def test_build_conductor_survives_backend_errors() -> None:
    boom = RuntimeError("no key")
    with patch("engineering_hub.agents.backends.create_backend", side_effect=boom):
        assert build_conductor(_settings()) is None


def test_with_local_labels_the_conductor_stays_on_this_machine() -> None:
    local = dict(llm_local_labels=True, llm_label_model="m")
    with patch("engineering_hub.agents.backends.create_backend",
               side_effect=AssertionError("cloud")):
        conductor = build_conductor(_settings(**local, llm_label_url="http://127.0.0.1:9/v1"))
        assert isinstance(conductor, Conductor)
        # Nothing is listening there: the Journaler model answers, not the cloud.
        assert conductor.handle("rough day").passed
        assert build_conductor(_settings(**local, llm_label_url="http://example.com/v1")) is None


def test_a_local_backend_ignores_proxies_and_redirects() -> None:
    backend = OpenAICompatBackend("http://127.0.0.1:9/v1", local_only=True, extra={"k": 1})
    assert backend._session is not None and backend._session.trust_env is False
    with patch.object(backend._session, "post", side_effect=requests.ConnectionError) as post:
        with pytest.raises(LLMBackendError):
            backend.complete("s", "u", 5)
    assert post.call_args.kwargs["allow_redirects"] is False
    assert post.call_args.kwargs["json"]["k"] == 1


def test_a_lost_model_after_a_yes_still_reports_what_ran() -> None:
    conductor, hub, backend = _conductor([_tools(("t1", "run_job", {"job": "librarian"}))])
    conductor.handle("run the librarian")
    with patch.object(backend, "complete_with_tools", side_effect=LLMBackendError("down")):
        reply = conductor.handle("yes")
    assert [name for name, _ in hub.ran] == ["run_job"] and not reply.passed
    assert reply.actions == [("run_job", True)]


@pytest.mark.parametrize("word", ["yes", "Y", "go ahead!", "do it", "sounds good"])
def test_yes_words(word: str) -> None:
    conductor, hub, _ = _conductor([_tools(("t1", "run_job", {"job": "librarian"})), _text("ok")])
    conductor.handle("run the librarian")
    conductor.handle(word)
    assert hub.ran == [("run_job", {"job": "librarian"})]
