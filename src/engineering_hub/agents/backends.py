"""LLM backend abstraction layer.

Provides a Protocol-based interface so AgentWorker can use either the
Anthropic API, local MLX models, or a remote Ollama server transparently.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import anthropic
import requests

from engineering_hub.core.constants import AgentType
from engineering_hub.core.exceptions import LLMBackendError
from engineering_hub.llm.answers import stop_reason
from engineering_hub.llm.messages import to_ollama_messages

if TYPE_CHECKING:
    from engineering_hub.agents.registry import AgentRegistry
    from engineering_hub.config.settings import Settings

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Tool-aware response types
# ---------------------------------------------------------------------------


@dataclass
class ToolCall:
    """A single tool invocation requested by the model."""

    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class ToolAwareResponse:
    """Response from a tool-capable completion call."""

    text: str | None
    tool_calls: list[ToolCall] = field(default_factory=list)
    stop_reason: str = "end_turn"
    raw: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Protocol
# ---------------------------------------------------------------------------


@runtime_checkable
class LLMBackend(Protocol):
    """Minimal interface every LLM backend must satisfy."""

    def complete(self, system: str, user_message: str, max_tokens: int) -> str: ...

    def test_connection(self) -> bool: ...


# ---------------------------------------------------------------------------
# Anthropic
# ---------------------------------------------------------------------------


class AnthropicBackend:
    """Wraps the Anthropic Messages API."""

    def __init__(self, api_key: str, model: str = "claude-sonnet-5-6") -> None:
        self._client = anthropic.Anthropic(api_key=api_key)
        self.model = model
        self.last_stop_reason = ""

    def complete(self, system: str, user_message: str, max_tokens: int) -> str:
        try:
            message = self._client.messages.create(
                model=self.model,
                max_tokens=max_tokens,
                system=system,
                messages=[{"role": "user", "content": user_message}],
            )
        except anthropic.APIError as exc:
            raise LLMBackendError(str(exc), provider="anthropic") from exc

        self.last_stop_reason = stop_reason(getattr(message, "stop_reason", ""))
        text_parts = [block.text for block in message.content if hasattr(block, "text")]
        return "\n".join(text_parts)

    def complete_with_tools(
        self,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        max_tokens: int,
    ) -> ToolAwareResponse:
        """Completion call that passes tool schemas and returns structured results."""
        try:
            response = self._client.messages.create(
                model=self.model,
                max_tokens=max_tokens,
                system=system,
                messages=messages,  # type: ignore[arg-type]
                tools=tools,  # type: ignore[arg-type]
            )
        except anthropic.APIError as exc:
            raise LLMBackendError(str(exc), provider="anthropic") from exc

        tool_calls = [
            ToolCall(id=b.id, name=b.name, arguments=b.input)
            for b in response.content
            if b.type == "tool_use"
        ]
        text_parts = [b.text for b in response.content if hasattr(b, "text")]
        text = "\n".join(text_parts) if text_parts else None

        return ToolAwareResponse(
            text=text,
            tool_calls=tool_calls,
            stop_reason=response.stop_reason or "end_turn",
            raw=response.model_dump(),
        )

    def complete_with_web_search(
        self,
        system: str,
        user_message: str,
        max_tokens: int,
        *,
        tool_version: str = "web_search_20250305",
        max_uses: int = 3,
    ) -> str:
        """Complete using Anthropic's server-side web search tool."""
        try:
            message = self._client.messages.create(
                model=self.model,
                max_tokens=max_tokens,
                system=system,
                messages=[{"role": "user", "content": user_message}],
                tools=[
                    {
                        "type": tool_version,
                        "name": "web_search",
                        "max_uses": max_uses,
                    }
                ],
            )
        except anthropic.APIError as exc:
            raise LLMBackendError(str(exc), provider="anthropic") from exc

        text_parts = [block.text for block in message.content if hasattr(block, "text")]
        return "\n".join(text_parts)

    def test_connection(self) -> bool:
        try:
            self._client.messages.create(
                model=self.model,
                max_tokens=10,
                messages=[{"role": "user", "content": "Hi"}],
            )
            return True
        except Exception as exc:
            logger.error(f"Anthropic connection test failed: {exc}")
            return False


# ---------------------------------------------------------------------------
# MLX
# ---------------------------------------------------------------------------


@dataclass
class MLXSamplingConfig:
    """Sampling parameters for MLX generation."""

    temp: float = 0.7
    top_p: float = 0.9
    min_p: float = 0.05
    repetition_penalty: float = 1.1
    repetition_context_size: int = 20


class MLXBackend:
    """Wraps mlx-lm for local on-device inference.

    Accepts either a HuggingFace model ID (e.g. ``mlx-community/gemma-3-27b-it-qat-4bit``)
    or an explicit local path to a snapshot directory containing ``config.json``
    and ``*.safetensors`` weights.

    MLX does not support structured tool calling. Tool-use agents should use
    Anthropic or Ollama backends instead.
    """

    def __init__(
        self,
        model_path: str,
        sampling: MLXSamplingConfig | None = None,
    ) -> None:
        try:
            import mlx_lm
            from mlx_lm.sample_utils import make_logits_processors, make_sampler
        except ImportError as exc:
            raise LLMBackendError(
                "mlx-lm is not installed. Install with: pip install 'engineering-hub[mlx]'",
                provider="mlx",
            ) from exc

        self._mlx_lm = mlx_lm
        self._make_sampler = make_sampler
        self._make_logits_processors = make_logits_processors
        self._sampling = sampling or MLXSamplingConfig()
        self._model_path = model_path

        resolved = str(Path(model_path).expanduser())
        if Path(resolved).is_dir():
            load_path = resolved
        else:
            load_path = model_path

        logger.info(f"Loading MLX model from: {load_path}")
        try:
            self._model, self._tokenizer = mlx_lm.load(load_path)
        except Exception as exc:
            raise LLMBackendError(
                f"Failed to load MLX model from '{load_path}': {exc}",
                provider="mlx",
            ) from exc
        logger.info(f"MLX model loaded: {model_path}")

    def complete(self, system: str, user_message: str, max_tokens: int) -> str:
        messages: list[dict[str, str]] = [
            {"role": "system", "content": system},
            {"role": "user", "content": user_message},
        ]
        prompt = self._tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

        s = self._sampling
        sampler = self._make_sampler(temp=s.temp, top_p=s.top_p, min_p=s.min_p)
        logits_processors = self._make_logits_processors(
            repetition_penalty=s.repetition_penalty,
            repetition_context_size=s.repetition_context_size,
        )

        try:
            result: str = self._mlx_lm.generate(
                self._model,
                self._tokenizer,
                prompt=prompt,
                max_tokens=max_tokens,
                sampler=sampler,
                logits_processors=logits_processors,
            )
            return result
        except Exception as exc:
            raise LLMBackendError(
                f"MLX generation failed: {exc}", provider="mlx"
            ) from exc

    def test_connection(self) -> bool:
        return self._model is not None


# ---------------------------------------------------------------------------
# Ollama
# ---------------------------------------------------------------------------


def _tool_args(value: Any) -> dict[str, Any]:
    """Ollama usually returns tool arguments as an object; some models send a JSON string."""
    if isinstance(value, dict):
        return value
    if isinstance(value, str) and value.strip():
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return {"input": value}
        return parsed if isinstance(parsed, dict) else {"input": parsed}
    return {}


@dataclass
class OllamaSamplingConfig:
    """Sampling parameters for Ollama generation."""

    temp: float = 0.7
    top_p: float = 0.9


class OllamaBackend:
    """Wraps the Ollama /api/chat HTTP endpoint for local or networked inference.

    Works on any platform (Linux, macOS, Docker containers) — only needs
    network access to a running Ollama instance.
    """

    tool_protocol = "openai"

    def __init__(
        self,
        host: str = "http://localhost:11434",
        model: str = "llama3.1:8b",
        timeout: int = 120,
        sampling: OllamaSamplingConfig | None = None,
        think: bool | str | None = None,
    ) -> None:
        self._host = host.rstrip("/")
        self._model = model
        self._timeout = timeout
        self._sampling = sampling or OllamaSamplingConfig()
        # ``think``: None leaves the model's default; True/False or a level
        # ("low", "medium", "high") is sent as Ollama's ``think`` field.  With
        # thinking on, Ollama returns the reasoning in ``message.thinking`` and
        # only the answer in ``message.content``.
        self._think = think
        self.last_usage: dict[str, int] = {}
        self.last_thinking: str = ""
        self.last_stop_reason = ""

    @property
    def model(self) -> str:
        return self._model

    def _record(self, data: dict[str, Any]) -> None:
        self.last_usage = {
            "prompt_tokens": int(data.get("prompt_eval_count") or 0),
            "output_tokens": int(data.get("eval_count") or 0),
        }
        self.last_thinking = str((data.get("message") or {}).get("thinking") or "")
        self.last_stop_reason = stop_reason(data.get("done_reason"))

    def complete(self, system: str, user_message: str, max_tokens: int) -> str:
        messages: list[dict[str, str]] = [
            {"role": "system", "content": system},
            {"role": "user", "content": user_message},
        ]
        payload: dict[str, Any] = {
            "model": self._model,
            "messages": messages,
            "stream": False,
            "options": {
                "num_predict": max_tokens,
                "temperature": self._sampling.temp,
                "top_p": self._sampling.top_p,
            },
        }
        if self._think is not None:
            payload["think"] = self._think
        try:
            resp = requests.post(
                f"{self._host}/api/chat",
                json=payload,
                timeout=self._timeout,
            )
            resp.raise_for_status()
            data = resp.json()
            self._record(data)
            content: str = data.get("message", {}).get("content", "")
            return content
        except requests.ConnectionError as exc:
            raise LLMBackendError(
                f"Cannot reach Ollama at {self._host}. Start it with: ollama serve",
                provider="ollama",
            ) from exc
        except requests.HTTPError as exc:
            raise LLMBackendError(
                f"Ollama HTTP error {resp.status_code}: {resp.text[:300]}",
                provider="ollama",
            ) from exc
        except Exception as exc:
            raise LLMBackendError(
                f"Ollama generation failed: {exc}",
                provider="ollama",
            ) from exc

    def complete_with_tools(
        self,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        max_tokens: int,
    ) -> ToolAwareResponse:
        """Tool-capable completion via Ollama's /api/chat endpoint.

        Ollama uses a different tool schema format than Anthropic — each tool
        is wrapped in ``{"type": "function", "function": {...}}``.
        """
        ollama_tools: list[dict[str, Any]] = []
        for tool in tools:
            ollama_tools.append({
                "type": "function",
                "function": {
                    "name": tool["name"],
                    "description": tool.get("description", ""),
                    "parameters": tool.get("input_schema", {}),
                },
            })

        payload: dict[str, Any] = {
            "model": self._model,
            "messages": [{"role": "system", "content": system}]
            + to_ollama_messages(messages),
            "tools": ollama_tools,
            "stream": False,
            "options": {
                "temperature": self._sampling.temp,
                "top_p": self._sampling.top_p,
                "num_predict": max_tokens,
            },
        }
        if self._think is not None:
            payload["think"] = self._think
        try:
            resp = requests.post(
                f"{self._host}/api/chat",
                json=payload,
                timeout=self._timeout,
            )
            resp.raise_for_status()
            data = resp.json()
            self._record(data)
        except requests.ConnectionError as exc:
            raise LLMBackendError(
                f"Cannot reach Ollama at {self._host}. Start it with: ollama serve",
                provider="ollama",
            ) from exc
        except requests.HTTPError as exc:
            raise LLMBackendError(
                f"Ollama HTTP error {resp.status_code}: {resp.text[:300]}",
                provider="ollama",
            ) from exc
        except requests.RequestException as exc:
            raise LLMBackendError(str(exc), provider="ollama") from exc

        msg: dict[str, Any] = data.get("message", {})
        tool_calls = [
            ToolCall(
                id=tc.get("id", f"call_{i}"),
                name=tc["function"]["name"],
                arguments=_tool_args(tc["function"].get("arguments")),
            )
            for i, tc in enumerate(msg.get("tool_calls") or [])
        ]
        text: str | None = msg.get("content") or None
        stop: str = "tool_use" if tool_calls else (data.get("done_reason") or "end_turn")

        # AgentWorker's tool loop echoes ``raw["content"]`` back as the assistant
        # turn (Anthropic block shape); give it that shape so the next request
        # can be translated back to Ollama's tool_calls by to_ollama_messages.
        blocks: list[dict[str, Any]] = []
        if text:
            blocks.append({"type": "text", "text": text})
        for call in tool_calls:
            blocks.append(
                {"type": "tool_use", "id": call.id, "name": call.name, "input": call.arguments}
            )
        raw = dict(data)
        raw["content"] = blocks

        return ToolAwareResponse(
            text=text,
            tool_calls=tool_calls,
            stop_reason=stop,
            raw=raw,
        )

    def test_connection(self) -> bool:
        try:
            resp = requests.get(f"{self._host}/api/tags", timeout=5)
            models = [m["name"] for m in resp.json().get("models", [])]
            return any(self._model in m for m in models)
        except Exception as exc:
            logger.error(f"Ollama connection test failed: {exc}")
            return False


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def _resolve_model_for_agent(
    settings: Settings,
    agent_type: AgentType | None,
    registry: AgentRegistry | None,
) -> str | None:
    """Return the model override string for *agent_type*, or ``None`` to use
    the provider's global default.

    Resolution order:
      1. ``AgentConfig.model_override`` (per-agent escape hatch)
      2. Class-level model from settings (``agents_reasoning_model`` /
         ``agents_tool_use_model``)
      3. ``None`` -- global model (existing behaviour, unchanged)
    """
    from engineering_hub.agents.registry import ModelClass

    if agent_type is None or registry is None:
        return None

    config = registry.get_config(agent_type)
    if config is None:
        return None

    if config.model_override:
        return config.model_override

    if config.model_class == ModelClass.REASONING and settings.agents_reasoning_model:
        return settings.agents_reasoning_model
    if config.model_class == ModelClass.TOOL_USE and settings.agents_tool_use_model:
        return settings.agents_tool_use_model

    return None


def create_backend(
    settings: Settings,
    agent_type: AgentType | None = None,
    registry: AgentRegistry | None = None,
) -> LLMBackend:
    """Factory: build the appropriate LLM backend from application settings.

    When *agent_type* and *registry* are provided, the model tag may be
    overridden per agent class.  The provider (anthropic / mlx / ollama) is
    always determined by the global ``llm_provider`` setting.
    """
    resolved_model = _resolve_model_for_agent(settings, agent_type, registry)
    provider = settings.llm_provider.lower()

    if provider == "anthropic":
        if not settings.anthropic_api_key.get_secret_value():
            raise LLMBackendError(
                "Anthropic API key is required when llm_provider is 'anthropic'. "
                "Set ENGINEERING_HUB_ANTHROPIC_API_KEY or add to config.",
                provider="anthropic",
            )
        return AnthropicBackend(
            api_key=settings.anthropic_api_key.get_secret_value(),
            model=settings.anthropic_model,
        )

    if provider == "mlx":
        model_path = resolved_model or settings.mlx_model_path
        if not model_path:
            raise LLMBackendError(
                "mlx.model_path is required when llm_provider is 'mlx'. "
                "Set it to a HuggingFace model ID or a local snapshot path.",
                provider="mlx",
            )
        mlx_sampling = MLXSamplingConfig(
            temp=settings.mlx_temp,
            top_p=settings.mlx_top_p,
            min_p=settings.mlx_min_p,
            repetition_penalty=settings.mlx_repetition_penalty,
        )
        return MLXBackend(model_path=model_path, sampling=mlx_sampling)

    if provider == "ollama":
        model = resolved_model or settings.ollama_chat_model
        if not model:
            raise LLMBackendError(
                "ollama.chat_model is required when llm_provider is 'ollama'. "
                "Set it to an Ollama model tag (e.g. 'llama3.1:8b').",
                provider="ollama",
            )
        ollama_sampling = OllamaSamplingConfig(
            temp=settings.ollama_temp,
            top_p=settings.ollama_top_p,
        )
        return OllamaBackend(
            host=settings.ollama_host,
            model=model,
            timeout=settings.ollama_chat_timeout,
            sampling=ollama_sampling,
        )

    raise LLMBackendError(
        f"Unknown llm_provider '{provider}'. Choose 'anthropic', 'mlx', or 'ollama'.",
    )
