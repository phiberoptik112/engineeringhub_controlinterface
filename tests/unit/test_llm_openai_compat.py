"""OpenAI-compatible local servers (llama-server, oMLX): backend, message
translation, profile wiring and the local/cloud guess."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pytest
import requests

from engineering_hub.core.exceptions import LLMBackendError
from engineering_hub.llm import openai_compat
from engineering_hub.llm.messages import to_openai_messages
from engineering_hub.llm.openai_compat import OpenAICompatBackend, is_local_host
from engineering_hub.llm.profiles import LLMProfile, ProfileRegistry


class FakeResponse:
    def __init__(self, data: dict[str, Any], status: int = 200) -> None:
        self._data = data
        self.status_code = status
        self.text = json.dumps(data)

    def json(self) -> dict[str, Any]:
        return self._data


def _capture(monkeypatch: pytest.MonkeyPatch, reply: dict[str, Any], status: int = 200):
    sent: list[dict[str, Any]] = []

    def fake_post(url, json=None, headers=None, timeout=None):  # noqa: A002
        sent.append({"url": url, "json": json, "headers": headers})
        return FakeResponse(reply, status)

    monkeypatch.setattr(openai_compat.requests, "post", fake_post)
    return sent


def test_complete_posts_chat_and_records_usage(monkeypatch: pytest.MonkeyPatch) -> None:
    sent = _capture(
        monkeypatch,
        {
            "choices": [{"message": {"content": "hello", "reasoning_content": "hm"}}],
            "usage": {"prompt_tokens": 12, "completion_tokens": 3},
        },
    )
    backend = OpenAICompatBackend(
        host="http://localhost:8080/v1/", model="ds", temperature=1.0, reasoning_effort="low"
    )
    assert backend.complete("sys", "hi", 50) == "hello"
    body = sent[0]["json"]
    assert sent[0]["url"] == "http://localhost:8080/v1/chat/completions"
    assert body["model"] == "ds" and body["max_tokens"] == 50
    assert body["temperature"] == 1.0 and body["reasoning_effort"] == "low"
    assert body["messages"][0] == {"role": "system", "content": "sys"}
    assert backend.last_usage == {"prompt_tokens": 12, "output_tokens": 3}
    assert backend.last_thinking == "hm"


def test_tool_calls_come_back_in_agent_shape(monkeypatch: pytest.MonkeyPatch) -> None:
    sent = _capture(
        monkeypatch,
        {
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "message": {
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "c1",
                                "type": "function",
                                "function": {
                                    "name": "get_scene_info",
                                    "arguments": '{"detail": "full"}',
                                },
                            }
                        ],
                    },
                }
            ]
        },
    )
    backend = OpenAICompatBackend(model="ds")
    tools = [{"name": "get_scene_info", "description": "d", "input_schema": {"type": "object"}}]
    resp = backend.complete_with_tools("sys", [{"role": "user", "content": "go"}], tools, 100)
    assert resp.stop_reason == "tool_use"
    assert resp.tool_calls[0].name == "get_scene_info"
    assert resp.tool_calls[0].arguments == {"detail": "full"}
    assert resp.raw["content"] == [
        {"type": "tool_use", "id": "c1", "name": "get_scene_info", "input": {"detail": "full"}}
    ]
    assert sent[0]["json"]["tools"][0]["function"]["parameters"] == {"type": "object"}


def test_errors_become_backend_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    _capture(monkeypatch, {"error": "model not loaded"}, status=500)
    with pytest.raises(LLMBackendError, match="HTTP error 500"):
        OpenAICompatBackend().complete("s", "u", 5)

    def refuse(*a, **k):
        raise requests.ConnectionError("nope")

    monkeypatch.setattr(openai_compat.requests, "post", refuse)
    with pytest.raises(LLMBackendError, match="Cannot reach"):
        OpenAICompatBackend(host="http://localhost:9/v1").complete("s", "u", 5)


def test_bearer_token_comes_from_the_named_env_var(monkeypatch: pytest.MonkeyPatch) -> None:
    sent = _capture(monkeypatch, {"choices": [{"message": {"content": "x"}}]})
    monkeypatch.setenv("MY_SERVER_TOKEN", "abc")
    OpenAICompatBackend(api_key_env="MY_SERVER_TOKEN").complete("s", "u", 5)
    assert sent[0]["headers"]["Authorization"] == "Bearer abc"


def test_to_openai_messages_translates_tool_turns() -> None:
    turns = [
        {"role": "user", "content": "add a cube"},
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "ok"},
                {"type": "tool_use", "id": "t1", "name": "execute_code", "input": {"code": "x"}},
            ],
        },
        {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "done"}],
        },
    ]
    out = to_openai_messages(turns)
    assert out[0] == {"role": "user", "content": "add a cube"}
    call = out[1]["tool_calls"][0]
    assert call["id"] == "t1" and call["function"]["name"] == "execute_code"
    assert json.loads(call["function"]["arguments"]) == {"code": "x"}
    assert out[2] == {"role": "tool", "tool_call_id": "t1", "content": "done"}


def test_local_host_detection_and_profile_cloud_guess() -> None:
    assert is_local_host("http://localhost:8080/v1")
    assert is_local_host("http://127.0.0.1:8000/v1")
    assert not is_local_host("http://studio.local:8080/v1")
    assert not is_local_host("https://api.example.com/v1")

    local = LLMProfile.from_dict("deepseek-local", {"provider": "openai", "model": "ds"})
    remote = LLMProfile.from_dict(
        "remote", {"provider": "openai", "host": "https://api.example.com/v1"}
    )
    lan = LLMProfile.from_dict(
        "studio", {"provider": "openai", "host": "http://studio.local:8080/v1", "cloud": False}
    )
    assert not local.is_cloud
    assert remote.is_cloud
    assert not lan.is_cloud


def test_registry_builds_openai_profile(tmp_path) -> None:
    settings = SimpleNamespace(
        llm_profiles={
            "deepseek-local": {
                "provider": "openai",
                "host": "http://localhost:8080/v1",
                "model": "ds",
                "think": "high",
                "api_key_env": "X",
            }
        },
        llm_private_tags=["private"],
        llm_private_dirs=[],
        journaler_state_dir=tmp_path,
    )
    reg = ProfileRegistry.from_settings(settings)
    backend = reg.build("deepseek-local")
    inner = backend.inner
    assert isinstance(inner, OpenAICompatBackend)
    assert inner.model == "ds"
    assert inner._reasoning_effort == "high"
    assert hasattr(backend, "complete_with_tools")
