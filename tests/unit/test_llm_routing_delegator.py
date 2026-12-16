"""The delegator's cloud hand-off: confirm step, unattended runs, client-project
guard, the hand-off brief, and the ESCALATE line in the Journaler chat."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

pytest.importorskip("anthropic")
pytest.importorskip("fastmcp")

from engineering_hub.journaler import chat_server  # noqa: E402
from engineering_hub.journaler.delegator import AgentDelegator  # noqa: E402
from engineering_hub.llm.profiles import ProfileRegistry  # noqa: E402


class _Recorder:
    """Stands in for a model; remembers what it was sent."""

    def __init__(self, name: str, seen: list) -> None:
        self.name = name
        self.seen = seen

    def complete(self, system: str, user_message: str, max_tokens: int) -> str:
        self.seen.append((self.name, system + "\n" + user_message))
        return f"answer from {self.name} citing [[id:nope-1][x]]"


def _delegator(tmp_path, **routing) -> tuple[AgentDelegator, list]:
    seen: list = []
    journal = tmp_path / "roam" / "journal"
    journal.mkdir(parents=True)
    (tmp_path / "roam" / "a.org").write_text(":PROPERTIES:\n:ID: real-1\n:END:\n")
    settings = SimpleNamespace(
        llm_profiles={
            "deepseek-cloud": {
                "provider": "ollama",
                "model": "deepseek-v4.1-flash:cloud",
                "price_in_per_m": 0.30,
                "price_out_per_m": 1.20,
            },
            "qwen-local": {
                "provider": "openai",
                "model": "qwen",
                "host": "http://127.0.0.1:8080/v1",
            },
        },
        llm_routing={"cloud_profile": "deepseek-cloud", "local_profile": "qwen-local", **routing},
        journaler_state_dir=tmp_path,
        org_journal_dir=journal,
    )
    builders = {
        "ollama": lambda p: _Recorder("cloud", seen),
        "openai": lambda p: _Recorder("local", seen),
    }
    reg = ProfileRegistry.from_settings(settings, builders=builders)
    d = AgentDelegator(mlx_backend=None, profile_registry=reg, output_dir=tmp_path)
    return d, seen


BIG = "x" * 180_000  # ~60k tokens of loaded context: over the 32k local limit


def test_small_job_runs_on_the_local_profile(tmp_path) -> None:
    d, seen = _delegator(tmp_path)
    out = d.delegate("research", "one quick question")
    assert seen and seen[-1][0] == "local"
    assert "Handed to" not in out


def test_big_job_hands_off_with_a_brief(tmp_path) -> None:
    d, seen = _delegator(tmp_path)
    out = d.delegate("research", "map every flanking note", journaler_context=BIG)
    assert seen[-1][0] == "cloud"
    assert "## Hand-off brief" in seen[-1][1]
    assert "Handed to deepseek-cloud (est. $" in out
    # The cloud answer cites a note id that isn't in the vault.
    assert "Check before filing: unknown note id nope-1" in out


def test_over_confirm_amount_waits_for_a_yes(tmp_path) -> None:
    d, seen = _delegator(tmp_path, confirm_above_usd=0.001)
    out = d.delegate("research", "map every flanking note", journaler_context=BIG)
    assert seen == []
    assert "hasn't run" in out and "--backend deepseek-cloud" in out


def test_unattended_job_over_confirm_amount_runs_locally(tmp_path) -> None:
    d, seen = _delegator(tmp_path, confirm_above_usd=0.001)
    out = d.delegate("research", "map every flanking note", journaler_context=BIG, unattended=True)
    assert seen[-1][0] == "local"
    assert "Kept local:" in out and "unattended" in out


def test_client_project_never_goes_to_cloud(tmp_path) -> None:
    d, seen = _delegator(tmp_path)
    refused = d.delegate("research", "summarize the specs", project_id=7, backend="deepseek-cloud")
    assert refused.startswith("Not sent to deepseek-cloud") and seen == []
    d.delegate("research", "summarize the specs", project_id=7, journaler_context=BIG)
    assert seen[-1][0] == "local"


def test_routing_off_leaves_auto_alone(tmp_path) -> None:
    d, _ = _delegator(tmp_path, enabled=False)
    assert d.route_task("research", "anything", BIG) is None


def test_escalate_line_becomes_an_agent_command() -> None:
    text = "That's a big one.\nESCALATE: /agent research map every flanking note"
    clean, cmd = chat_server._extract_dispatch(text)
    assert clean == "That's a big one."
    assert cmd == "/agent research map every flanking note --escalate"
    clean, cmd = chat_server._extract_dispatch(
        "ok\nDISPATCH: /agent research a\nESCALATE: /agent research b"
    )
    assert cmd == "/agent research a" and "ESCALATE" not in clean
