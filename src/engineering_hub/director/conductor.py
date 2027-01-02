"""The conductor: a thin director agent you talk to in plain language.

It reads your message, picks Hub actions (:mod:`engineering_hub.director.actions`)
and runs them with a tool-call loop on any backend that can call tools
(Claude, Ollama, the MLX server, OpenAI-compatible servers).

- ``read`` actions run straight away.
- ``run`` and ``write`` actions are held: the conductor says what it wants to
  do and waits.  Your next message decides: "yes" runs them, "no" cancels, and
  anything else goes back to the model as your answer.
- Messages that need no action (journaling, chat) are passed back to the
  caller, so the Journaler's own model, which has your journal context, answers.
  So is every message while the conductor's model can't be reached.

The conductor keeps a short plain-text history of its own turns so follow-ups
("and the career coach too") make sense; tool calls within a turn use the
backend's own message format (``tool_protocol``).
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

from engineering_hub.agents.backends import LLMBackendError
from engineering_hub.director.actions import READ, ActionResult, HubActions

logger = logging.getLogger(__name__)

PASS_TOKEN = "PASS"
MAX_STEPS = 8
HISTORY_TURNS = 6
RESULT_CHARS_FOR_MODEL = 6000
LOCAL_TIMEOUT = 120

_YES = re.compile(
    r"^\s*(y|yes|yeah|yep|yup|sure|ok|okay|go|go ahead|do it|please do|run it|"
    r"sounds good|confirm|approved?|proceed)\s*[.!]*\s*$",
    re.IGNORECASE,
)
_NO = re.compile(
    r"^\s*(n|no|nope|nah|cancel|stop|don'?t|never ?mind|skip( it)?|not now)\s*[.!]*\s*$",
    re.IGNORECASE,
)

DEFAULT_PROMPT = """You are the director for the user's Engineering Hub: a thin layer \
that turns plain-language requests into Hub actions. Today is {today}.

Use the tools to do what the user asks: run agents (career coach, research, writers, \
reviewers), write the weekly review, queue overnight tasks, check and resolve the \
review queue, run director jobs, and search the vault. Pick arguments from the \
user's words; ask one short question only when a required detail is missing.

Rules:
- If the message is journaling, reflection, conversation or a question about \
engineering in general, reply with exactly {pass_token} and nothing else.
- Just call the tool. The system asks the user before anything that runs a model \
or changes notes; don't ask for permission yourself.
- After actions run, reply in 1-4 sentences: what ran, the key result, where the \
output was saved. Don't paste long outputs back; the user sees them.
- Never claim an action ran unless its result says so. Report failures plainly.
- Journal content is personal: summarize, don't quote at length.
"""


@dataclass
class _Call:
    id: str
    name: str
    args: dict[str, Any]
    result: ActionResult | None = None


@dataclass
class _Pending:
    """A tool round waiting for your OK: the in-flight messages and the calls."""

    messages: list[dict[str, Any]]
    assistant_text: str | None
    raw: dict[str, Any]
    calls: list[_Call]

    def held(self) -> list[_Call]:
        return [c for c in self.calls if c.result is None]


@dataclass
class ConductorReply:
    """What to show for one user message."""

    text: str
    passed: bool = False  # nothing to do: let the Journaler model answer
    awaiting_confirmation: bool = False
    actions: list[tuple[str, bool]] = field(default_factory=list)  # (name, ok) that ran
    outputs: list[str] = field(default_factory=list)  # full result text, for display
    output_paths: list[Path] = field(default_factory=list)
    log: list[str] = field(default_factory=list)  # one line per action, kept in history


HISTORY_RESULT_CHARS = 300


def _history_text(reply: ConductorReply) -> str:
    """The assistant turn as remembered: which actions ran, then the reply.

    Without the action log the model sees past answers with no evidence behind
    them and tends to re-run lookups to "check" itself.
    """
    if not reply.log:
        return reply.text
    return "[Actions run this turn]\n" + "\n".join(reply.log) + "\n\n" + reply.text


def supports_tools(backend: Any) -> bool:
    return callable(getattr(backend, "complete_with_tools", None))


class Conductor:
    """Plain-language front end over :class:`HubActions`."""

    def __init__(
        self,
        hub: HubActions,
        backend: Any,
        *,
        system_prompt: str | None = None,
        max_tokens: int = 2048,
        max_steps: int = MAX_STEPS,
    ) -> None:
        self.hub = hub
        self.backend = backend
        self.max_tokens = max_tokens
        self.max_steps = max_steps
        self._system = (system_prompt or DEFAULT_PROMPT).format(
            today=date.today().isoformat(), pass_token=PASS_TOKEN
        )
        self._tools = hub.tool_schemas()
        self._protocol = str(getattr(backend, "tool_protocol", "anthropic"))
        self._history: list[tuple[str, str]] = []
        self._pending: _Pending | None = None

    @property
    def pending(self) -> bool:
        return self._pending is not None

    # -- public -------------------------------------------------------------

    def handle(self, message: str) -> ConductorReply:
        """Answer one user message (a new request, or the reply to a held action)."""
        if self._pending is not None:
            reply = self._resolve_pending(message)
        else:
            messages = self._history_messages() + [{"role": "user", "content": message}]
            reply = self._loop(messages, ConductorReply(text=""))
        if not reply.passed:
            self._history.append((message, _history_text(reply)))
            self._history = self._history[-HISTORY_TURNS:]
        return reply

    def reset(self) -> None:
        self._history.clear()
        self._pending = None

    # -- loop ---------------------------------------------------------------

    def _loop(self, messages: list[dict[str, Any]], reply: ConductorReply) -> ConductorReply:
        for step in range(self.max_steps):
            try:
                response = self.backend.complete_with_tools(
                    system=self._system, messages=messages, tools=self._tools,
                    max_tokens=self.max_tokens,
                )
            except LLMBackendError as exc:
                logger.warning("Director: no answer from its model (%s)", exc)
                reply.passed = not reply.actions
                reply.text = self._fallback_text(reply) if reply.actions else ""
                return reply
            text = (response.text or "").strip()
            if response.stop_reason != "tool_use" or not response.tool_calls:
                # Local models write "pass" or "PASS." too, and one that ran out of room
                # without calling a tool has nothing to run.
                passed = text.strip(" .*`\"'").upper() in ("", PASS_TOKEN)
                lost = response.stop_reason == "max_tokens"
                if step == 0 and not reply.actions and (passed or lost):
                    reply.passed = True
                    return reply
                reply.text = text if text and not passed else self._fallback_text(reply)
                return reply

            calls = [_Call(c.id, c.name, dict(c.arguments or {})) for c in response.tool_calls]
            for call in calls:
                spec = self.hub.get(call.name)
                if spec is None or spec.risk == READ:
                    self._run(call, reply)
            pending = _Pending(messages, response.text, response.raw, calls)
            if pending.held():
                self._pending = pending
                reply.awaiting_confirmation = True
                reply.text = self._confirm_text(pending, text)
                return reply
            messages = self._append_round(pending)

        reply.text = (
            self._fallback_text(reply) + f"\n\n(Stopped after {self.max_steps} steps.)"
        ).strip()
        return reply

    def _resolve_pending(self, message: str) -> ConductorReply:
        pending, self._pending = self._pending, None
        assert pending is not None
        reply = ConductorReply(text="")
        if _YES.match(message):
            for call in pending.held():
                self._run(call, reply)
        else:
            note = (
                "Not run: the user declined."
                if _NO.match(message)
                else f"Not run. The user replied instead: {message}"
            )
            for call in pending.held():
                call.result = ActionResult(False, note)
            if _NO.match(message):
                # A plain "no" needs no model call.
                reply.text = "OK, I won't run that."
                ran = [c for c in pending.calls if c.result and c.result.ok]
                if not ran:
                    return reply
        return self._loop(self._append_round(pending), reply)

    # -- helpers ------------------------------------------------------------

    def _run(self, call: _Call, reply: ConductorReply) -> None:
        call.result = self.hub.run(call.name, call.args)
        reply.actions.append((call.name, call.result.ok))
        excerpt = " ".join((call.result.text or "").split())
        if len(excerpt) > HISTORY_RESULT_CHARS:
            excerpt = excerpt[:HISTORY_RESULT_CHARS] + "…"
        status = "ok" if call.result.ok else "failed"
        line = f"- {call.name} ({status})"
        reply.log.append(f"{line}: {excerpt}" if excerpt else line)
        if call.result.ok and call.result.text:
            reply.outputs.append(call.result.as_markdown())
        if call.result.output_path:
            reply.output_paths.append(call.result.output_path)

    def _result_for_model(self, call: _Call) -> str:
        result = call.result
        if result is None:
            return "Not run."
        text = result.text
        if len(text) > RESULT_CHARS_FOR_MODEL:
            text = text[:RESULT_CHARS_FOR_MODEL] + "\n[…truncated; the user sees the full output]"
        status = "ok" if result.ok else "failed"
        saved = f"\nSaved to: {result.output_path}" if result.output_path else ""
        return f"[{status}] {text}{saved}"

    def _append_round(self, pending: _Pending) -> list[dict[str, Any]]:
        """The in-flight messages plus this round's tool calls and results."""
        messages = list(pending.messages)
        if self._protocol == "openai":
            messages.append({
                "role": "assistant",
                "content": pending.assistant_text or "",
                "tool_calls": [
                    {"id": c.id, "type": "function",
                     "function": {"name": c.name, "arguments": json.dumps(c.args)}}
                    for c in pending.calls
                ],
            })
            for call in pending.calls:
                messages.append({
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": self._result_for_model(call),
                })
            return messages

        content = pending.raw.get("content") or [
            {"type": "tool_use", "id": c.id, "name": c.name, "input": c.args}
            for c in pending.calls
        ]
        messages.append({"role": "assistant", "content": content})
        messages.append({
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": c.id, "content": self._result_for_model(c)}
                for c in pending.calls
            ],
        })
        return messages

    def _history_messages(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for user, assistant in self._history:
            out.append({"role": "user", "content": user})
            out.append({"role": "assistant", "content": assistant or "(done)"})
        return out

    def _confirm_text(self, pending: _Pending, model_text: str) -> str:
        lines = [model_text] if model_text and model_text != PASS_TOKEN else []
        lines.append("I'd like to run:" if len(pending.held()) > 1 else "I'd like to run")
        for call in pending.held():
            spec = self.hub.get(call.name)
            risk = f" ({spec.risk})" if spec else ""
            args = ", ".join(f"{k}={v!r}" for k, v in call.args.items())
            lines.append(f"- `{call.name}`{risk}" + (f": {args}" if args else ""))
        lines.append("Go ahead? (yes / no, or tell me what to change)")
        return "\n".join(lines)

    @staticmethod
    def _fallback_text(reply: ConductorReply) -> str:
        if not reply.actions:
            return reply.text or "Done."
        ran = ", ".join(f"{name} ({'ok' if ok else 'failed'})" for name, ok in reply.actions)
        return f"Ran: {ran}."


def format_reply(reply: ConductorReply) -> str:
    """Markdown for a chat window: full action outputs, then the summary."""
    parts = [out for out in reply.outputs if out.strip()]
    if reply.text:
        parts.append(reply.text)
    saved = [p for p in reply.output_paths if str(p) not in reply.text]
    if saved:
        parts.append("\n".join(f"_Saved to `{p}`_" for p in saved))
    return "\n\n---\n\n".join(parts) if parts else "Done."


def load_director_prompt(prompts_dir: Path | None) -> str | None:
    """``prompts/director.txt`` if present (``{today}`` and ``{pass_token}`` are filled)."""
    if prompts_dir is None:
        return None
    path = Path(prompts_dir) / "director.txt"
    try:
        return path.read_text(encoding="utf-8")
    except OSError:
        return None


def build_conductor(settings: Any, *, delegator: Any | None = None) -> Conductor | None:
    """The conductor for chat, or None when director mode is off or no tool backend.

    The backend is the ``journaler.director_profile`` llm profile when set.
    Without one it is the model on this machine when ``llm_privacy.local_labels``
    is on, because it reads every chat message before anything has cleared it,
    and otherwise the global ``llm_provider``.  A backend without tool calling
    (in-process MLX) returns None, so chat keeps the classifier router.
    """
    if not getattr(settings, "journaler_director_mode", False):
        return None
    try:
        profile = getattr(settings, "journaler_director_profile", None)
        if profile:
            from engineering_hub.llm.profiles import ProfileRegistry

            backend = ProfileRegistry.from_settings(settings).build(profile)
        elif getattr(settings, "llm_local_labels", False) is True:
            from engineering_hub.llm.openai_compat import OpenAICompatBackend

            backend = OpenAICompatBackend(
                settings.llm_label_url, settings.llm_label_model, timeout=LOCAL_TIMEOUT,
                temperature=0.0, local_only=True,
                extra={"chat_template_kwargs": {"enable_thinking": False}},
            )
        else:
            from engineering_hub.agents.backends import create_backend

            backend = create_backend(settings)
    except Exception as exc:  # noqa: BLE001 - chat must still start
        logger.warning("Director mode: no backend (%s); using the classifier router", exc)
        return None
    if not supports_tools(backend):
        logger.warning(
            "Director mode: backend %s cannot call tools; using the classifier router",
            type(backend).__name__,
        )
        return None
    hub = HubActions(settings, delegator=delegator)
    return Conductor(hub, backend, system_prompt=load_director_prompt(settings.prompts_dir))
