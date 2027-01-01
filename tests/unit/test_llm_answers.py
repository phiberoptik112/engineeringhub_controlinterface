"""Cut-off and unreadable answers: noticed, and asked for once more."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from engineering_hub.agents.backends import AnthropicBackend, OllamaBackend
from engineering_hub.core.exceptions import LLMBackendError
from engineering_hub.llm.answers import ask, was_cut_off
from engineering_hub.llm.openai_compat import OpenAICompatBackend
from engineering_hub.llm.profiles import FallbackBackend, LLMProfile, metered
from engineering_hub.vault.sensitivity import LocalModel


class Scripted:
    """Gives (text, stop reason) in turn; an exception is raised."""

    def __init__(self, *answers) -> None:
        self.answers, self.calls = list(answers), []
        self.last_stop_reason = ""

    def complete(self, system: str, user: str, max_tokens: int) -> str:
        self.calls.append((user, max_tokens))
        said = self.answers.pop(0)
        if isinstance(said, Exception):
            raise said
        text, self.last_stop_reason = said
        return text


def _ok(raw: str) -> bool:
    return raw == "good"


def test_a_readable_answer_is_asked_for_once() -> None:
    b = Scripted(("good", "end_turn"))
    got = ask(b, "s", "u", 100, _ok)
    assert (got.text, got.calls, got.note) == ("good", 1, "")
    assert b.calls == [("u", 100)]


def test_cut_off_gets_more_room_and_unreadable_does_not() -> None:
    cut = Scripted(("goo", "max_tokens"), ("good", "end_turn"))
    got = ask(cut, "s", "u", 100, _ok)
    assert got.readable and not got.cut_off and got.note == " (asked twice)"
    assert cut.calls[1][1] == 200 and "ran out of room" in cut.calls[1][0]

    bad = Scripted(("sorry", "end_turn"), ("good", "end_turn"))
    assert ask(bad, "s", "u", 100, _ok).text == "good"
    assert bad.calls[1][1] == 100 and "could not be read" in bad.calls[1][0]


def test_two_bad_answers_keep_the_first_and_stop() -> None:
    b = Scripted(("first", "max_tokens"), ("second", "end_turn"))
    got = ask(b, "s", "u", 100, _ok)
    assert (got.text, got.readable, got.cut_off, len(b.calls)) == ("first", False, True, 2)


def test_only_the_first_calls_error_is_raised() -> None:
    with pytest.raises(LLMBackendError):
        ask(Scripted(LLMBackendError("down")), "s", "u", 100, _ok)
    got = ask(Scripted(("first", ""), LLMBackendError("spend cap")), "s", "u", 100, _ok)
    assert got.text == "first" and not got.readable


def test_every_backend_reports_a_cut_off(monkeypatch: pytest.MonkeyPatch) -> None:
    body = {"choices": [{"message": {"content": "x"}, "finish_reason": "length"}],
            "message": {"content": "x"}, "done_reason": "length"}
    reply = SimpleNamespace(status_code=200, json=lambda: body, raise_for_status=lambda: None)
    monkeypatch.setattr("requests.post", lambda *a, **k: reply)
    local = LocalModel("m")
    monkeypatch.setattr(local._session, "post", lambda *a, **k: reply)
    claude = AnthropicBackend("key")
    message = SimpleNamespace(content=[SimpleNamespace(text="x")], stop_reason="max_tokens")
    claude._client = SimpleNamespace(messages=SimpleNamespace(create=lambda **k: message))
    for b in (OpenAICompatBackend(), OllamaBackend(), local, claude):
        assert not was_cut_off(b)
        b.complete("s", "u", 5)
        assert was_cut_off(b), type(b).__name__
    assert not was_cut_off(object())


def test_wrappers_report_for_the_backend_that_answered() -> None:
    profile = LLMProfile(name="p", provider="openai_compat", model="m")
    b = metered(Scripted(("x", "max_tokens")), profile, None)
    b.complete("s", "u", 5)
    assert was_cut_off(b)
    primary = Scripted(LLMBackendError("down"))
    both = FallbackBackend(primary, lambda: Scripted(("x", "max_tokens")), "a", "b")
    both.complete("s", "u", 5)
    assert was_cut_off(both)
