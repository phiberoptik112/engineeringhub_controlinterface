"""Named model profiles, spend metering, fallback and the cloud privacy guard.

A *profile* names one model on one provider with its own token budgets, e.g.::

    llm_profiles:
      qwen-local:
        provider: mlx
        model: mlx-community/Qwen3.5-35B-A3B-4bit
      deepseek-local:            # llama-server / oMLX on this Mac
        provider: openai
        host: http://localhost:8080/v1
        model: deepseek-v4.1-flash
      deepseek-cloud:
        provider: ollama
        model: deepseek-v4.1-flash:cloud
        think: true
        max_input_tokens: 200000
        response_tokens: 8000
        price_in_per_m: 0.30
        price_out_per_m: 1.20
        monthly_cap_usd: 5
        fallback: qwen-local

Director jobs, ``vault`` commands and ``/agent`` delegation pick a profile by
name; everything else keeps using the global ``llm_provider``.

This module only imports the standard library, ``requests`` and the hub's
exception types at import time.  Backends are built lazily, so it can be
loaded (and tested) without the Anthropic SDK or MLX installed.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any

from engineering_hub.core.exceptions import LLMBackendError

logger = logging.getLogger(__name__)

CHARS_PER_TOKEN = 3  # same rough estimate the vault reviewers use
PROVIDERS = ("ollama", "anthropic", "mlx", "openai")


class SpendCapReached(LLMBackendError):
    """Raised before a call that would run a profile past its monthly cap."""


# ── Profiles ──────────────────────────────────────────────────────────────────


@dataclass
class LLMProfile:
    """One named model on one provider, with its own budgets and price."""

    name: str
    provider: str
    model: str = ""
    host: str = ""
    think: bool | str | None = None
    max_input_tokens: int | None = None
    response_tokens: int | None = None
    timeout: int | None = None
    temperature: float | None = None
    top_p: float | None = None
    cloud: bool | None = None
    fallback: str | None = None
    price_in_per_m: float = 0.0
    price_out_per_m: float = 0.0
    monthly_cap_usd: float | None = None
    api_key_env: str | None = None

    @classmethod
    def from_dict(cls, name: str, data: dict[str, Any]) -> LLMProfile:
        provider = str(data.get("provider", "ollama")).lower()
        if provider not in PROVIDERS:
            raise LLMBackendError(
                f"llm_profiles.{name}: unknown provider '{provider}' "
                f"(choose {', '.join(PROVIDERS)})",
            )

        def _opt_int(key: str) -> int | None:
            return int(data[key]) if data.get(key) is not None else None

        def _opt_float(key: str) -> float | None:
            return float(data[key]) if data.get(key) is not None else None

        return cls(
            name=name,
            provider=provider,
            model=str(data.get("model") or ""),
            host=str(data.get("host") or ""),
            think=data.get("think"),
            max_input_tokens=_opt_int("max_input_tokens"),
            response_tokens=_opt_int("response_tokens"),
            timeout=_opt_int("timeout"),
            temperature=_opt_float("temperature"),
            top_p=_opt_float("top_p"),
            cloud=data.get("cloud"),
            fallback=str(data["fallback"]) if data.get("fallback") else None,
            price_in_per_m=float(data.get("price_in_per_m") or 0.0),
            price_out_per_m=float(data.get("price_out_per_m") or 0.0),
            monthly_cap_usd=_opt_float("monthly_cap_usd"),
            api_key_env=str(data["api_key_env"]) if data.get("api_key_env") else None,
        )

    @property
    def is_cloud(self) -> bool:
        """True when prompts leave the machine.

        Anthropic, an Ollama ``:cloud`` tag, or an OpenAI-compatible server that
        isn't on this machine's loopback address.  ``cloud:`` in the profile
        overrides the guess.
        """
        if self.cloud is not None:
            return bool(self.cloud)
        if self.provider == "anthropic":
            return True
        if self.provider == "openai":
            from engineering_hub.llm.openai_compat import is_local_host

            return not is_local_host(self.host or "http://localhost:8080/v1")
        return self.provider == "ollama" and self.model.lower().endswith("cloud")

    @property
    def label(self) -> str:
        return f"{self.name} ({self.provider}:{self.model})" if self.model else self.name

    def cost(self, prompt_tokens: int, output_tokens: int) -> float:
        return (
            prompt_tokens * self.price_in_per_m + output_tokens * self.price_out_per_m
        ) / 1_000_000


# ── Privacy guard ─────────────────────────────────────────────────────────────


@dataclass
class PrivacyRules:
    """Which notes never go to a cloud profile: by filetag or by folder."""

    tags: list[str] = field(default_factory=lambda: ["private"])
    dirs: list[str] = field(default_factory=list)

    def is_private(self, note: Any) -> bool:
        tags = {t.lower() for t in getattr(note, "tags", []) or []}
        if tags & {t.lower() for t in self.tags}:
            return True
        rel = PurePosixPath(str(getattr(note, "path", "")))
        for d in self.dirs:
            d = d.strip("/")
            if d and (rel.parts[: len(PurePosixPath(d).parts)] == PurePosixPath(d).parts):
                return True
        return False

    def filter_index(self, index: Any) -> tuple[Any, list[str]]:
        """Return ``(index_without_private_notes, dropped_paths)``."""
        kept = {p: n for p, n in index.notes.items() if not self.is_private(n)}
        dropped = sorted(set(index.notes) - set(kept))
        if not dropped:
            return index, []
        return type(index)(index.root, kept), dropped


# ── Usage log and metering ────────────────────────────────────────────────────


class UsageLog:
    """Append-only JSONL of model calls: tokens and estimated cost per profile."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)

    def append(self, record: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")

    def records(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        out: list[dict[str, Any]] = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return out

    def month_spend(self, profile: str, now: datetime | None = None) -> float:
        month = (now or datetime.now(UTC)).strftime("%Y-%m")
        return sum(
            float(r.get("cost_usd") or 0.0)
            for r in self.records()
            if r.get("profile") == profile and str(r.get("ts", "")).startswith(month)
        )

    def day_spend(self, profile: str, now: datetime | None = None) -> float:
        day = (now or datetime.now(UTC)).strftime("%Y-%m-%d")
        return sum(
            float(r.get("cost_usd") or 0.0)
            for r in self.records()
            if r.get("profile") == profile and str(r.get("ts", "")).startswith(day)
        )

    def summary(self, now: datetime | None = None) -> dict[str, dict[str, float]]:
        """This month's calls, tokens and cost per profile."""
        month = (now or datetime.now(UTC)).strftime("%Y-%m")
        out: dict[str, dict[str, float]] = {}
        for r in self.records():
            if not str(r.get("ts", "")).startswith(month):
                continue
            row = out.setdefault(
                str(r.get("profile")),
                {"calls": 0, "prompt_tokens": 0, "output_tokens": 0, "cost_usd": 0.0},
            )
            row["calls"] += 1
            row["prompt_tokens"] += int(r.get("prompt_tokens") or 0)
            row["output_tokens"] += int(r.get("output_tokens") or 0)
            row["cost_usd"] += float(r.get("cost_usd") or 0.0)
        return out


def _usage_from(inner: Any, prompt_chars: int, output_chars: int) -> tuple[int, int, bool]:
    """Token counts from the backend if it reports them, else a char estimate."""
    usage = getattr(inner, "last_usage", None) or {}
    if usage.get("prompt_tokens") or usage.get("output_tokens"):
        return int(usage.get("prompt_tokens") or 0), int(usage.get("output_tokens") or 0), False
    return prompt_chars // CHARS_PER_TOKEN, output_chars // CHARS_PER_TOKEN, True


class MeteredBackend:
    """Wraps a backend: refuses calls past the monthly cap and logs every call."""

    def __init__(
        self,
        inner: Any,
        profile: LLMProfile,
        log: UsageLog | None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self.inner = inner
        self.profile = profile
        self.log = log
        self._clock = clock or (lambda: datetime.now(UTC))
        self.last_usage: dict[str, Any] = {}

    def __getattr__(self, name: str) -> Any:
        return getattr(self.inner, name)

    def _check_cap(self) -> None:
        cap = self.profile.monthly_cap_usd
        if cap is None or self.log is None:
            return
        spent = self.log.month_spend(self.profile.name, self._clock())
        if spent >= cap:
            raise SpendCapReached(
                f"Profile '{self.profile.name}' reached its ${cap:.2f} monthly cap "
                f"(${spent:.2f} spent this month).",
                provider=self.profile.provider,
            )

    def _record(self, kind: str, prompt_chars: int, output_chars: int, seconds: float) -> None:
        pin, pout, estimated = _usage_from(self.inner, prompt_chars, output_chars)
        cost = self.profile.cost(pin, pout)
        self.last_usage = {
            "prompt_tokens": pin,
            "output_tokens": pout,
            "estimated": estimated,
            "cost_usd": cost,
            "seconds": round(seconds, 2),
        }
        if self.log is not None:
            self.log.append(
                {
                    "ts": self._clock().isoformat(),
                    "profile": self.profile.name,
                    "provider": self.profile.provider,
                    "model": self.profile.model,
                    "kind": kind,
                    **self.last_usage,
                }
            )

    def complete(self, system: str, user_message: str, max_tokens: int) -> str:
        self._check_cap()
        start = self._clock()
        text = self.inner.complete(system, user_message, max_tokens)
        seconds = (self._clock() - start).total_seconds()
        self._record("complete", len(system) + len(user_message), len(text or ""), seconds)
        return text


class MeteredToolBackend(MeteredBackend):
    """MeteredBackend for inner backends that support tool calling."""

    def complete_with_tools(
        self,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        max_tokens: int,
    ) -> Any:
        self._check_cap()
        start = self._clock()
        resp = self.inner.complete_with_tools(system, messages, tools, max_tokens)
        seconds = (self._clock() - start).total_seconds()
        prompt_chars = (
            len(system)
            + len(json.dumps(messages, default=str))
            + len(json.dumps(tools, default=str))
        )
        self._record("tools", prompt_chars, len(getattr(resp, "text", "") or ""), seconds)
        return resp


def metered(inner: Any, profile: LLMProfile, log: UsageLog | None, **kw: Any) -> MeteredBackend:
    cls = MeteredToolBackend if hasattr(inner, "complete_with_tools") else MeteredBackend
    return cls(inner, profile, log, **kw)


_FALLBACK_ERRORS: tuple[type[BaseException], ...] = (LLMBackendError, ConnectionError, TimeoutError)
try:  # requests is a core dependency, but keep this module importable without it
    import requests as _requests

    _FALLBACK_ERRORS = (*_FALLBACK_ERRORS, _requests.RequestException)
except ImportError:  # pragma: no cover
    pass


class FallbackBackend:
    """Use the primary profile; on an error or a spend cap, use the fallback."""

    def __init__(
        self,
        primary: Any,
        fallback_factory: Callable[[], Any],
        primary_name: str,
        fallback_name: str,
    ) -> None:
        self.primary = primary
        self._fallback_factory = fallback_factory
        self._fallback: Any = None
        self.primary_name = primary_name
        self.fallback_name = fallback_name
        self.used: str = primary_name

    def __getattr__(self, name: str) -> Any:
        return getattr(self.primary, name)

    @property
    def last_stop_reason(self) -> str:
        """Why the last answer ended, from the backend that gave it."""
        gave = self.primary if self.used == self.primary_name else self._fallback
        return str(getattr(gave, "last_stop_reason", ""))

    def _fb(self) -> Any:
        if self._fallback is None:
            self._fallback = self._fallback_factory()
        return self._fallback

    def complete(self, system: str, user_message: str, max_tokens: int) -> str:
        try:
            self.used = self.primary_name
            return self.primary.complete(system, user_message, max_tokens)
        except _FALLBACK_ERRORS as exc:
            logger.warning(
                "Profile %s failed (%s); falling back to %s",
                self.primary_name,
                exc,
                self.fallback_name,
            )
            self.used = self.fallback_name
            return self._fb().complete(system, user_message, max_tokens)


class FallbackToolBackend(FallbackBackend):
    def complete_with_tools(
        self,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        max_tokens: int,
    ) -> Any:
        try:
            self.used = self.primary_name
            return self.primary.complete_with_tools(system, messages, tools, max_tokens)
        except _FALLBACK_ERRORS as exc:
            fb = self._fb()
            if not hasattr(fb, "complete_with_tools"):
                raise
            logger.warning(
                "Profile %s failed (%s); falling back to %s",
                self.primary_name,
                exc,
                self.fallback_name,
            )
            self.used = self.fallback_name
            return fb.complete_with_tools(system, messages, tools, max_tokens)


# ── Registry ──────────────────────────────────────────────────────────────────


Builder = Callable[[LLMProfile], Any]


class ProfileRegistry:
    """Builds metered backends (with fallback) for named profiles."""

    def __init__(
        self,
        profiles: dict[str, LLMProfile],
        *,
        settings: Any = None,
        privacy: PrivacyRules | None = None,
        usage_log: UsageLog | None = None,
        builders: dict[str, Builder] | None = None,
        routing: Any = None,
    ) -> None:
        self.profiles = profiles
        self.settings = settings
        self.privacy = privacy or PrivacyRules()
        self.usage_log = usage_log
        self._builders = builders or {}
        # engineering_hub.llm.routing.RoutingRules, or None when not configured
        self.routing = routing

    @classmethod
    def from_settings(cls, settings: Any, **kw: Any) -> ProfileRegistry:
        raw = getattr(settings, "llm_profiles", None) or {}
        profiles = {str(n): LLMProfile.from_dict(str(n), dict(d or {})) for n, d in raw.items()}
        privacy = PrivacyRules(
            tags=list(getattr(settings, "llm_private_tags", ["private"]) or []),
            dirs=list(getattr(settings, "llm_private_dirs", []) or []),
        )
        log = None
        state_dir = getattr(settings, "journaler_state_dir", None)
        if state_dir is not None:
            log = UsageLog(Path(state_dir) / "llm_usage.jsonl")
        kw.setdefault("privacy", privacy)
        kw.setdefault("usage_log", log)
        raw_routing = getattr(settings, "llm_routing", None)
        if raw_routing and "routing" not in kw:
            from engineering_hub.llm.routing import RoutingRules

            kw["routing"] = RoutingRules.from_dict(dict(raw_routing))
        return cls(profiles, settings=settings, **kw)

    def __contains__(self, name: object) -> bool:
        return name in self.profiles

    def names(self) -> list[str]:
        return sorted(self.profiles)

    def get(self, name: str) -> LLMProfile:
        try:
            return self.profiles[name]
        except KeyError:
            known = ", ".join(self.names()) or "none configured"
            raise LLMBackendError(f"Unknown model profile '{name}' (profiles: {known})") from None

    # -- building ------------------------------------------------------------

    def _raw_backend(self, profile: LLMProfile) -> Any:
        if profile.provider in self._builders:
            return self._builders[profile.provider](profile)
        return _default_builder(profile, self.settings)

    def build(self, name: str, *, _seen: tuple[str, ...] = ()) -> Any:
        profile = self.get(name)
        backend: Any = metered(self._raw_backend(profile), profile, self.usage_log)
        fb = profile.fallback
        if fb and fb != name and fb not in _seen:
            fb_profile = self.get(fb)
            if profile.is_cloud or not fb_profile.is_cloud:
                cls = (
                    FallbackToolBackend
                    if hasattr(backend, "complete_with_tools")
                    else FallbackBackend
                )
                backend = cls(
                    backend,
                    lambda: self.build(fb, _seen=(*_seen, name)),
                    primary_name=name,
                    fallback_name=fb,
                )
            else:
                # Never fall back from a local profile to a cloud one: that
                # would send notes off the machine without the caller asking.
                logger.warning("Ignoring cloud fallback %s for local profile %s", fb, name)
        return backend

    def factory(self, name: str) -> Callable[[], Any]:
        """A zero-arg backend factory carrying ``.profile`` and ``.privacy``."""
        profile = self.get(name)

        def _factory() -> Any:
            return self.build(name)

        _factory.profile = profile  # type: ignore[attr-defined]
        _factory.privacy = self.privacy  # type: ignore[attr-defined]
        return _factory


def _default_builder(profile: LLMProfile, settings: Any) -> Any:
    """Construct the real backend for *profile* (imports happen here, lazily)."""
    if profile.provider == "openai":
        # Import-light: no Anthropic SDK or MLX needed for this provider.
        from engineering_hub.llm.openai_compat import OpenAICompatBackend

        think = profile.think
        return OpenAICompatBackend(
            host=profile.host or "http://localhost:8080/v1",
            model=profile.model,
            timeout=profile.timeout or 600,
            temperature=profile.temperature,
            top_p=profile.top_p,
            reasoning_effort=think if isinstance(think, str) else None,
            api_key_env=profile.api_key_env,
        )
    from engineering_hub.agents import backends as b

    s = settings
    if profile.provider == "ollama":
        if not profile.model:
            raise LLMBackendError(f"llm_profiles.{profile.name}: 'model' is required")
        return b.OllamaBackend(
            host=profile.host or getattr(s, "ollama_host", "http://localhost:11434"),
            model=profile.model,
            timeout=profile.timeout or getattr(s, "ollama_chat_timeout", 120),
            sampling=b.OllamaSamplingConfig(
                temp=profile.temperature
                if profile.temperature is not None
                else getattr(s, "ollama_temp", 0.7),
                top_p=profile.top_p
                if profile.top_p is not None
                else getattr(s, "ollama_top_p", 0.9),
            ),
            think=profile.think,
        )
    if profile.provider == "anthropic":
        key = getattr(s, "anthropic_api_key", None)
        key_value = key.get_secret_value() if key is not None else ""
        if not key_value:
            raise LLMBackendError(
                f"llm_profiles.{profile.name}: Anthropic API key is not set", provider="anthropic"
            )
        return b.AnthropicBackend(
            api_key=key_value, model=profile.model or getattr(s, "anthropic_model", "")
        )
    if profile.provider == "mlx":
        model_path = profile.model or getattr(s, "mlx_model_path", "")
        if not model_path:
            raise LLMBackendError(f"llm_profiles.{profile.name}: 'model' is required")
        return b.MLXBackend(
            model_path=model_path,
            sampling=b.MLXSamplingConfig(
                temp=profile.temperature
                if profile.temperature is not None
                else getattr(s, "mlx_temp", 0.7),
                top_p=profile.top_p if profile.top_p is not None else getattr(s, "mlx_top_p", 0.8),
                min_p=getattr(s, "mlx_min_p", 0.0),
                repetition_penalty=getattr(s, "mlx_repetition_penalty", 1.0),
            ),
        )
    raise LLMBackendError(f"Unknown provider '{profile.provider}'")


def guard_index(index: Any, backend_factory: Any) -> tuple[Any, list[str]]:
    """Drop private notes from *index* when the factory's profile is a cloud one.

    With ``llm_privacy.local_labels`` on, passages not cleared by the local
    labeller are blanked too, also for the global provider when that is a cloud
    one.  Local profiles and providers are left alone.
    """
    profile = getattr(backend_factory, "profile", None)
    privacy = getattr(backend_factory, "privacy", None)
    if profile is None or privacy is None:
        from engineering_hub.vault.cloud_view import _load_settings, active_view, provider_is_local

        settings = _load_settings()
        if backend_factory is None or settings is None or provider_is_local(settings):
            return index, []
        dropped: list[str] = []
        view = active_view(settings)
    elif not profile.is_cloud:
        return index, []
    else:
        from engineering_hub.vault.cloud_view import active_view

        index, dropped = privacy.filter_index(index)
        view = active_view()
    if view is None:
        return index, dropped
    seen = view.index(index)
    return seen, sorted({*dropped, *(set(index.notes) - set(seen.notes))})


def parse_model_list(value: str | Iterable[str]) -> list[str]:
    if isinstance(value, str):
        return [v.strip() for v in value.split(",") if v.strip()]
    return [str(v).strip() for v in value if str(v).strip()]
