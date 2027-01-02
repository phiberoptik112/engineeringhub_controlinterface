"""A quiet check of what the user states, before the Journaler answers.

A prompt that makes a local model good company also makes it agree with mistakes.
This asks the same model one narrow question first, without thinking, and hands
what it finds to the answer.  Most messages have nothing to check.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable

logger = logging.getLogger(__name__)

MAX_TOKENS = 300
MAX_MESSAGE_CHARS = 4_000

CHECK_PROMPT = """\
You are the quiet engineer behind a conversation. You never speak to the person. You
read one message and check any physics, numbers, units, standards or cause and effect it
states or takes for granted. Work out the direction from the relation before you judge.
Most messages have nothing to check. Don't flag opinions, moods, plans that merely could
be better, or things you can't tell from the message.

First write at most 60 words of working. Then end with one line:
RESULT: OK
or
RESULT: WRONG - <what is wrong> | <what is right, with the relation or number>"""

_RESULT_RE = re.compile(r"RESULT:\W*WRONG\b[\s:*-]*(.+)")


def find_mistake(message: str, ask: Callable[[str, str], str]) -> str:
    """What is wrong in *message*, or "". *ask* takes a system and a user text."""
    if len(message.split()) < 4 or len(message) > MAX_MESSAGE_CHARS:
        return ""
    try:
        found = _RESULT_RE.findall(ask(CHECK_PROMPT, f"MESSAGE: {message}"))
    except Exception as exc:  # noqa: BLE001 - the answer matters more than the check
        logger.warning("Claim check failed (non-fatal): %s", exc)
        return ""
    return found[-1].strip(" *") if found else ""


def note_for(mistake: str) -> str:
    """The system prompt section that hands *mistake* to the answer."""
    return (
        "## Checked before you answer\n\n"
        f"Something in the user's message looks wrong: {mistake}\n"
        "If you agree after working it out, say so in your first two sentences, kindly, "
        "with the right direction or number."
    )
