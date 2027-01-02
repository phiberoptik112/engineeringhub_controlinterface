"""Chat talks by default, and an agent runs only on a plain yes to its proposal."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import requests

from engineering_hub.journaler import chat_server, claim_check
from engineering_hub.journaler.engine import ConversationalMLXBackend, ConversationEngine
from engineering_hub.journaler.prompts import SYSTEM_PROMPT, format_system_prompt

OFFER = "I can write that up.\nDISPATCH: /agent research list gaskets"


@pytest.mark.parametrize(
    "text", ["yes", "Yes, please!", "ok, run it", "go ahead.", "sure, do it", "dispatch it"]
)
def test_a_plain_yes_confirms(text: str) -> None:
    assert chat_server._message_confirms_dispatch(text)


@pytest.mark.parametrize("text", [
    "not sure where to start", "please explain the seal", "yes, it was a long day",
    "don't run it", "should I start over?", "",
])
def test_a_word_in_a_sentence_does_not_confirm(text: str) -> None:
    assert not chat_server._message_confirms_dispatch(text)


@pytest.fixture
def chat(tmp_path: Path):
    """``say(text)`` posts a message to a real server whose model always offers a run."""
    asked: list[str] = []
    ran: list[str] = []
    engine = SimpleNamespace(
        focus_is_active=lambda: True,  # straight to the model, past the router
        chat=lambda m: asked.append(m) or OFFER,
        inject_turn=lambda **kw: None,
    )
    server = chat_server.ChatServer(
        engine, SimpleNamespace(workspace_dir=tmp_path), port=0, start_time=datetime.now()
    )

    def run(cmd: str, *a, **kw) -> str:
        ran.append(cmd)
        return "three gaskets"

    with patch.object(chat_server, "run_agent_command", run):
        server.start_background()
        url = f"http://127.0.0.1:{server._server.server_address[1]}/chat"

        def say(text: str) -> dict:
            return requests.post(url, json={"message": text}, timeout=10).json()

        yield SimpleNamespace(say=say, asked=asked, ran=ran)
        server.stop()


def test_an_agent_runs_only_after_a_yes_to_its_proposal(chat) -> None:
    first = chat.say("please look at where to start")
    assert first["proposed_dispatch"] == "/agent research list gaskets"
    assert first["response"] == "I can write that up." and not chat.ran
    done = chat.say("yes")
    assert done["dispatched"] and done["agent_result"] == "three gaskets"
    assert chat.ran == ["/agent research list gaskets"] and len(chat.asked) == 1


def test_another_message_drops_the_proposal_and_a_bare_yes_runs_nothing(chat) -> None:
    assert not chat.say("yes")["dispatched"]  # a yes to something else, then an offer
    chat.say("tell me about the seal")
    assert not chat.ran
    assert chat.say("yes")["dispatched"]  # the newest offer
    assert len(chat.ran) == 1
    assert not chat.say("yes")["dispatched"]  # an offer runs once
    assert len(chat.ran) == 1


def test_the_chat_prompt_talks_first_and_keeps_what_the_program_needs() -> None:
    text = format_system_prompt(SYSTEM_PROMPT, "SNAPSHOT", "")
    assert "SNAPSHOT" in text and "{" not in text
    assert text.index("How you talk") < text.index("Doing work") < text.index("SNAPSHOT")
    for needed in ("DISPATCH: /agent", "ESCALATE: /agent", "@code-engineer", "/tasks commit"):
        assert needed in text
    assert "proactively" not in text


class _Model:
    """Answers the check with *verdict* and records the system prompt of each chat."""

    def __init__(self, verdict: str) -> None:
        self.verdict, self.systems = verdict, []

    def answer_briefly(self, messages: list[dict[str, str]], max_tokens: int) -> str:
        return self.verdict

    def chat(self, messages, max_tokens, max_thinking_tokens=0) -> str:  # noqa: ANN001
        self.systems.append(messages[0]["content"])
        return "Sure."


@pytest.mark.parametrize(("verdict", "noted"), [
    ("f = 1/sqrt(L).\nRESULT: WRONG - longer raises it | longer lowers it", True),
    ("Nothing to check.\nRESULT: OK", False),
    ("no verdict at all", False),
])
def test_a_mistake_the_check_finds_reaches_the_answer(
    tmp_path: Path, verdict: str, noted: bool
) -> None:
    model = _Model(verdict)
    engine = ConversationEngine(model, "system", tmp_path)
    engine.chat("Made the port longer to raise its tuning")
    assert ("longer raises it | longer lowers it" in model.systems[-1]) is noted
    assert all("RESULT" not in t["content"] for t in engine.history.as_messages())


def test_the_check_never_stops_an_answer_and_skips_short_messages() -> None:
    def broken(system: str, user: str) -> str:
        raise RuntimeError("out of memory")

    assert claim_check.find_mistake("the port is longer so it is higher", broken) == ""
    assert claim_check.find_mistake("good morning", broken) == ""


def test_the_brief_answer_turns_thinking_off_and_back_on() -> None:
    backend = ConversationalMLXBackend.__new__(ConversationalMLXBackend)
    backend._enable_thinking = True
    seen: list[bool | None] = []
    backend.chat = lambda messages, max_tokens: seen.append(backend._enable_thinking) or "ok"
    assert backend.answer_briefly([], 5) == "ok"
    assert seen == [False] and backend._enable_thinking is True
