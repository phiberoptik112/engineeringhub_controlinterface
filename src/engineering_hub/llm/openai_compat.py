"""Backend for OpenAI-compatible chat servers (``/v1/chat/completions``).

Large local models that Ollama can't hold on a 128 GB Mac are usually served by
something else: llama.cpp's ``llama-server`` (which can stream DeepSeek
V4.1 Flash's Engram table from SSD), oMLX, or LM Studio.  All of them speak the
OpenAI chat API, so one small backend covers them.

Only ``requests`` and the standard library are imported, so this loads and
tests without the Anthropic SDK or MLX.  Responses use the same shape as
``agents.backends.ToolAwareResponse`` (``text``, ``tool_calls``,
``stop_reason``, ``raw`` with Anthropic-style ``content`` blocks), so
AgentWorker's tool loop runs on it unchanged.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from functools import partial
from typing import Any

import requests

from engineering_hub.core.exceptions import LLMBackendError
from engineering_hub.llm.answers import stop_reason
from engineering_hub.llm.messages import to_openai_messages

logger = logging.getLogger(__name__)

PROVIDER = "openai"


@dataclass
class ToolCall:
    """A tool call requested by the model (same fields as the agents backend)."""

    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class ToolAwareResponse:
    """Same shape as ``agents.backends.ToolAwareResponse``."""

    text: str | None
    tool_calls: list[ToolCall] = field(default_factory=list)
    stop_reason: str = "end_turn"
    raw: dict[str, Any] = field(default_factory=dict)


def _args(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if isinstance(value, str) and value.strip():
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return {"input": value}
        return parsed if isinstance(parsed, dict) else {"input": parsed}
    return {}


class OpenAICompatBackend:
    """Chat completions against ``{host}/chat/completions``.

    ``host`` is the API base, e.g. ``http://localhost:8080/v1`` for llama-server
    or ``http://localhost:8000/v1`` for oMLX.  ``api_key_env`` names an
    environment variable holding a bearer token, for servers that want one.
    ``local_only`` refuses any host but this machine.  ``extra`` is added to
    every request.
    """

    def __init__(
        self,
        host: str = "http://localhost:8080/v1",
        model: str = "",
        timeout: int = 600,
        temperature: float | None = None,
        top_p: float | None = None,
        reasoning_effort: str | None = None,
        api_key_env: str | None = None,
        local_only: bool = False,
        extra: dict[str, Any] | None = None,
    ) -> None:
        self._host = host.rstrip("/")
        self._model = model
        self._timeout = timeout
        self._temperature = temperature
        self._top_p = top_p
        self._reasoning_effort = reasoning_effort
        self._api_key_env = api_key_env
        self._extra = dict(extra or {})
        self._session: requests.Session | None = None
        if local_only:
            from engineering_hub.vault.sensitivity import require_loopback

            require_loopback(host)
            # No proxy from the environment: it could carry a message off this machine.
            self._session = requests.Session()
            self._session.trust_env = False
        self.last_usage: dict[str, int] = {}
        self.last_thinking: str = ""
        self.last_stop_reason = ""

    @property
    def model(self) -> str:
        return self._model

    # -- HTTP ------------------------------------------------------------------

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self._api_key_env:
            token = os.environ.get(self._api_key_env, "")
            if token:
                headers["Authorization"] = f"Bearer {token}"
        return headers

    def _post(self, payload: dict[str, Any]) -> dict[str, Any]:
        if self._model:
            payload["model"] = self._model
        if self._temperature is not None:
            payload["temperature"] = self._temperature
        if self._top_p is not None:
            payload["top_p"] = self._top_p
        if self._reasoning_effort:
            payload["reasoning_effort"] = self._reasoning_effort
        payload.update(self._extra)
        url = f"{self._host}/chat/completions"
        # A redirect could leave this machine too.
        post = partial(self._session.post, allow_redirects=False) if self._session \
            else requests.post
        try:
            resp = post(url, json=payload, headers=self._headers(), timeout=self._timeout)
        except requests.ConnectionError as exc:
            raise LLMBackendError(
                f"Cannot reach the model server at {self._host}. Is llama-server/oMLX running?",
                provider=PROVIDER,
            ) from exc
        except requests.RequestException as exc:
            raise LLMBackendError(str(exc), provider=PROVIDER) from exc
        if resp.status_code >= 400:
            raise LLMBackendError(
                f"Model server HTTP error {resp.status_code}: {resp.text[:300]}",
                provider=PROVIDER,
            )
        try:
            data: dict[str, Any] = resp.json()
        except ValueError as exc:
            raise LLMBackendError(
                f"Model server returned non-JSON: {resp.text[:200]}", provider=PROVIDER
            ) from exc
        usage = data.get("usage") or {}
        self.last_usage = {
            "prompt_tokens": int(usage.get("prompt_tokens") or 0),
            "output_tokens": int(usage.get("completion_tokens") or 0),
        }
        return data

    @staticmethod
    def _message(data: dict[str, Any]) -> tuple[dict[str, Any], str]:
        choices = data.get("choices") or []
        if not choices:
            raise LLMBackendError("Model server returned no choices", provider=PROVIDER)
        choice = choices[0] or {}
        return choice.get("message") or {}, str(choice.get("finish_reason") or "")

    # -- Backend API -----------------------------------------------------------

    def complete(self, system: str, user_message: str, max_tokens: int) -> str:
        data = self._post(
            {
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user_message},
                ],
                "max_tokens": max_tokens,
                "stream": False,
            }
        )
        msg, finish = self._message(data)
        self.last_stop_reason = stop_reason(finish)
        self.last_thinking = str(msg.get("reasoning_content") or "")
        return str(msg.get("content") or "")

    def complete_with_tools(
        self,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        max_tokens: int,
    ) -> ToolAwareResponse:
        payload: dict[str, Any] = {
            "messages": [{"role": "system", "content": system}] + to_openai_messages(messages),
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": t["name"],
                        "description": t.get("description", ""),
                        "parameters": t.get("input_schema", {}),
                    },
                }
                for t in tools
            ],
            "max_tokens": max_tokens,
            "stream": False,
        }
        data = self._post(payload)
        msg, finish = self._message(data)
        self.last_thinking = str(msg.get("reasoning_content") or "")
        calls = [
            ToolCall(
                id=str(tc.get("id") or f"call_{i}"),
                name=str((tc.get("function") or {}).get("name") or ""),
                arguments=_args((tc.get("function") or {}).get("arguments")),
            )
            for i, tc in enumerate(msg.get("tool_calls") or [])
        ]
        text = msg.get("content") or None
        blocks: list[dict[str, Any]] = []
        if text:
            blocks.append({"type": "text", "text": text})
        for call in calls:
            blocks.append(
                {"type": "tool_use", "id": call.id, "name": call.name, "input": call.arguments}
            )
        raw = dict(data)
        raw["content"] = blocks
        stop = "tool_use" if calls else ("max_tokens" if finish == "length" else "end_turn")
        return ToolAwareResponse(text=text, tool_calls=calls, stop_reason=stop, raw=raw)

    def test_connection(self) -> bool:
        try:
            resp = requests.get(f"{self._host}/models", headers=self._headers(), timeout=5)
            return resp.status_code < 400
        except Exception as exc:  # noqa: BLE001
            logger.error("Model server connection test failed: %s", exc)
            return False


def is_local_host(host: str) -> bool:
    """True when *host* points at this machine (prompts stay local)."""
    from urllib.parse import urlparse

    if not host:
        return True
    netloc = urlparse(host if "://" in host else f"http://{host}").hostname or ""
    # Only loopback counts: another machine, even on the home network, is
    # treated as off-machine unless the profile says ``cloud: false``.
    return netloc in {"localhost", "127.0.0.1", "::1", "0.0.0.0"}
