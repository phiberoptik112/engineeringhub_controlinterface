"""Profiles in agent delegation (``/agent blender --backend deepseek-cloud``) and the
Ollama tool-calling round trip that the Blender agent relies on."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

pytest.importorskip("anthropic")
pytest.importorskip("fastmcp")

from engineering_hub.agents import backends as b  # noqa: E402
from engineering_hub.journaler import chat_server  # noqa: E402
from engineering_hub.journaler.delegator import AgentDelegator  # noqa: E402
from engineering_hub.llm.profiles import ProfileRegistry  # noqa: E402


class _Resp:
    def __init__(self, data: dict[str, Any]) -> None:
        self._data = data
        self.status_code = 200
        self.text = ""

    def raise_for_status(self) -> None:
        pass

    def json(self) -> dict[str, Any]:
        return self._data


def test_ollama_tool_round_trip_matches_the_worker_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    sent: list[dict[str, Any]] = []
    replies = [
        {
            "message": {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"function": {"name": "blender_call_tool", "arguments": '{"name": "add_cube"}'}}
                ],
            },
            "prompt_eval_count": 900,
            "eval_count": 40,
        },
        {
            "message": {"role": "assistant", "content": "Cube added."},
            "done_reason": "stop",
            "prompt_eval_count": 1000,
            "eval_count": 10,
        },
    ]

    def fake_post(url: str, json: dict[str, Any], timeout: int) -> _Resp:
        sent.append(json)
        return _Resp(replies[len(sent) - 1])

    monkeypatch.setattr(b.requests, "post", fake_post)
    backend = b.OllamaBackend(model="deepseek-v4.1-flash:cloud", think=True)
    tools = [{"name": "blender_call_tool", "description": "d", "input_schema": {"type": "object"}}]
    messages: list[dict[str, Any]] = [{"role": "user", "content": "add a cube"}]

    first = backend.complete_with_tools("sys", messages, tools, 500)
    assert first.stop_reason == "tool_use"
    assert first.tool_calls[0].arguments == {"name": "add_cube"}
    assert backend.last_usage == {"prompt_tokens": 900, "output_tokens": 40}
    # Same steps AgentWorker takes between turns:
    messages.append({"role": "assistant", "content": first.raw["content"]})
    messages.append(
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": first.tool_calls[0].id, "content": "ok"}
            ],
        }
    )
    second = backend.complete_with_tools("sys", messages, tools, 500)

    assert second.text == "Cube added." and second.stop_reason == "stop"
    assert sent[0]["think"] is True
    turn = sent[1]["messages"]
    assert turn[2]["tool_calls"][0]["function"]["name"] == "blender_call_tool"
    assert turn[3] == {"role": "tool", "content": "ok", "tool_name": "blender_call_tool"}


class _ToolBackend:
    def complete(self, system: str, user_message: str, max_tokens: int) -> str:
        return "ok"

    def complete_with_tools(self, system, messages, tools, max_tokens):
        return b.ToolAwareResponse(text="done")


def _delegator(tmp_path) -> AgentDelegator:
    settings = SimpleNamespace(
        llm_profiles={
            "deepseek-cloud": {"provider": "ollama", "model": "deepseek-v4.1-flash:cloud"}
        },
        journaler_state_dir=tmp_path,
    )
    reg = ProfileRegistry.from_settings(settings, builders={"ollama": lambda p: _ToolBackend()})
    return AgentDelegator(mlx_backend=None, profile_registry=reg, output_dir=tmp_path)


def test_delegator_runs_agents_on_a_profile(tmp_path) -> None:
    d = _delegator(tmp_path)
    assert d.is_known_backend("deepseek-cloud") and d.is_known_backend("MLX")
    worker = d._select_worker("deepseek-cloud")
    assert worker is not None and worker is not d._mlx_worker
    assert hasattr(worker._backend, "complete_with_tools")  # Blender tools stay on
    assert d._backend_label("deepseek-cloud", worker).startswith("deepseek-cloud")
    assert "deepseek-cloud (model profile)" in d._available_backends_summary()


def test_delegator_rejects_unknown_backend(tmp_path) -> None:
    d = _delegator(tmp_path)
    assert d.delegate("blender", "make a cube", backend="gpt5").startswith("Unknown backend 'gpt5'")


def test_backend_flag_accepts_profile_names() -> None:
    m = chat_server._BACKEND_FLAG_RE.search("/agent blender add a cube --backend deepseek-cloud")
    assert m and m.group(1) == "deepseek-cloud"
    assert chat_server._BACKEND_FLAG_RE.search("--backend mlx").group(1) == "mlx"
