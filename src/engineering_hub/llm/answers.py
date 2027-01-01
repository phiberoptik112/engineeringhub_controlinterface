"""Ask a model for an answer a program has to read: notice cut-offs, ask once more.

Backends leave why the last answer ended in ``last_stop_reason``.  An answer
that ran out of room looks like a bad one otherwise, and the fix is different:
more room, not another prompt.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)

CUT_OFF = "max_tokens"
MAX_RETRY_TOKENS = 16_000
_NAMES = {"length": CUT_OFF, "stop": "end_turn"}  # OpenAI and Ollama words for it

_TOO_LONG = (
    "\n\nYour last answer ran out of room before it was finished. Answer again from the start, "
    "shorter, in the format asked for."
)
_UNREADABLE = (
    "\n\nYour last answer could not be read by the program that uses it. Answer again in exactly "
    "the format asked for, with nothing before or after it."
)


def stop_reason(said: Any) -> str:
    """One name per reason, whichever provider said it."""
    text = str(said or "")
    return _NAMES.get(text, text)


def was_cut_off(backend: Any) -> bool:
    """Did the backend's last answer hit its token limit?  False if it can't tell."""
    return getattr(backend, "last_stop_reason", "") == CUT_OFF


@dataclass(frozen=True)
class Answer:
    text: str
    readable: bool
    cut_off: bool = False
    calls: int = 1

    @property
    def note(self) -> str:
        """For a status line: ``""`` when there is nothing to say."""
        said = ["asked twice"] if self.calls > 1 else []
        said += ["ran out of room"] if self.cut_off else []
        return f" ({', '.join(said)})" if said else ""


def ask(backend: Any, system: str, user: str, max_tokens: int,
        readable: Callable[[str], bool]) -> Answer:
    """The model's answer, asked for a second time if *readable* says no to the first.

    The second request says what went wrong: a model that always picks the
    likeliest words would otherwise repeat itself.  Errors of the first call are
    the caller's; if the second fails, the first answer is what there is.
    """
    raw = backend.complete(system, user, max_tokens) or ""
    first = Answer(raw, bool(readable(raw)), was_cut_off(backend))
    if first.readable:
        return first
    room = max(max_tokens, min(2 * max_tokens, MAX_RETRY_TOKENS)) if first.cut_off else max_tokens
    hint = _TOO_LONG if first.cut_off else _UNREADABLE
    try:
        raw = backend.complete(system, user + hint, room) or ""
    except Exception as exc:  # backend errors vary by provider
        logger.warning("second try failed: %s", exc)
        return Answer(first.text, False, first.cut_off, 2)
    if readable(raw):
        return Answer(raw, True, was_cut_off(backend), 2)
    return Answer(first.text, False, first.cut_off or was_cut_off(backend), 2)
