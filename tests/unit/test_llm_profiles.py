"""Model profiles: metering, spend cap, fallback, the cloud privacy guard, per-job
models in the director, ``vault eval`` and Ollama tool-turn translation."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from engineering_hub.core.exceptions import LLMBackendError
from engineering_hub.director.jobs import Director, DirectorState, load_job_specs
from engineering_hub.director.queue import ReviewQueue
from engineering_hub.llm.messages import to_ollama_messages
from engineering_hub.llm.profiles import (
    FallbackBackend,
    LLMProfile,
    MeteredBackend,
    PrivacyRules,
    ProfileRegistry,
    SpendCapReached,
    UsageLog,
    guard_index,
    metered,
)
from engineering_hub.vault.commands import run_note_review
from engineering_hub.vault.index import VaultIndex
from engineering_hub.vault.model_eval import run_model_eval
from tests.unit.vault_fixtures import ACOUSTICS_ID, make_vault

DEC = datetime(2026, 12, 16, 12, 0, tzinfo=UTC)
REVIEW_JSON = json.dumps(
    {
        "summary": "ok",
        "suggestions": [
            {
                "type": "add_link",
                "target_id": ACOUSTICS_ID,
                "where": "Purpose",
                "rationale": "same lab",
                "confidence": 0.8,
            }
        ],
    }
)


class FakeBackend:
    def __init__(self, reply: str = REVIEW_JSON, *, fail: bool = False, usage=None) -> None:
        self.reply = reply
        self.fail = fail
        self.calls: list[str] = []
        self.last_usage = usage or {}

    def complete(self, system: str, user_message: str, max_tokens: int) -> str:
        self.calls.append(user_message)
        if self.fail:
            raise LLMBackendError("cloud down", provider="ollama")
        return self.reply


def _profiles(**extra) -> dict:
    raw = {
        "qwen-local": {"provider": "mlx", "model": "qwen"},
        "deepseek-cloud": {
            "provider": "ollama",
            "model": "deepseek-v4.1-flash:cloud",
            "price_in_per_m": 0.30,
            "price_out_per_m": 1.20,
            "max_input_tokens": 50_000,
            "response_tokens": 6_000,
            "fallback": "qwen-local",
        },
    }
    raw.update(extra)
    return raw


def _registry(tmp_path: Path, backends: dict[str, FakeBackend], **extra) -> ProfileRegistry:
    settings = SimpleNamespace(
        llm_profiles=_profiles(**extra),
        llm_private_tags=["private"],
        llm_private_dirs=["personal"],
        journaler_state_dir=tmp_path / ".journaler",
    )
    builders = {p: (lambda prof: backends[prof.name]) for p in ("ollama", "mlx", "anthropic")}
    return ProfileRegistry.from_settings(settings, builders=builders)


@pytest.fixture
def vault(tmp_path: Path) -> Path:
    root = make_vault(tmp_path / "roam")
    (root / "personal").mkdir()
    (root / "personal" / "health.org").write_text(
        "#+title: Health log\n\n* Notes\nPrivate things about the Acoustics Lab visit.\n",
        encoding="utf-8",
    )
    (root / "projects" / "salary.org").write_text(
        "#+title: Offer notes\n#+filetags: :private:\n\n* Offer\nNumbers I keep to myself.\n",
        encoding="utf-8",
    )
    return root


# --------------------------------------------------------------------------- profiles


def test_profile_parsing_cloud_detection_and_cost() -> None:
    cloud = LLMProfile.from_dict(
        "d",
        {
            "provider": "ollama",
            "model": "deepseek-v4.1-flash:cloud",
            "price_in_per_m": 0.3,
            "price_out_per_m": 1.2,
        },
    )
    local = LLMProfile.from_dict("q", {"provider": "ollama", "model": "qwen3:30b"})
    assert cloud.is_cloud and not local.is_cloud
    assert LLMProfile.from_dict("c", {"provider": "anthropic"}).is_cloud
    assert LLMProfile.from_dict("x", {"provider": "ollama", "model": "m", "cloud": True}).is_cloud
    assert cloud.cost(1_000_000, 500_000) == pytest.approx(0.9)
    with pytest.raises(LLMBackendError):
        LLMProfile.from_dict("bad", {"provider": "openai"})


def test_unknown_profile_names_the_known_ones(tmp_path: Path) -> None:
    reg = _registry(tmp_path, {})
    with pytest.raises(LLMBackendError, match="deepseek-cloud, qwen-local"):
        reg.get("gpt")


# --------------------------------------------------------------------------- metering


def test_metered_backend_logs_usage_and_enforces_monthly_cap(tmp_path: Path) -> None:
    log = UsageLog(tmp_path / "usage.jsonl")
    prof = LLMProfile.from_dict(
        "d",
        {
            "provider": "ollama",
            "model": "x:cloud",
            "price_in_per_m": 1.0,
            "price_out_per_m": 2.0,
            "monthly_cap_usd": 0.01,
        },
    )
    inner = FakeBackend("hi", usage={"prompt_tokens": 4_000, "output_tokens": 1_000})
    b = metered(inner, prof, log, clock=lambda: DEC)
    assert isinstance(b, MeteredBackend) and not hasattr(b, "complete_with_tools")
    b.complete("s", "u", 10)
    [rec] = log.records()
    assert rec["profile"] == "d" and rec["prompt_tokens"] == 4_000
    assert rec["cost_usd"] == pytest.approx(0.006)
    b.complete("s", "u", 10)  # 0.012 spent now: past the cap
    with pytest.raises(SpendCapReached):
        b.complete("s", "u", 10)
    assert len(inner.calls) == 2
    assert log.summary(DEC)["d"]["calls"] == 2


def test_metering_estimates_tokens_when_backend_reports_none(tmp_path: Path) -> None:
    prof = LLMProfile.from_dict("d", {"provider": "mlx", "model": "q"})
    b = metered(FakeBackend("x" * 300), prof, UsageLog(tmp_path / "u.jsonl"), clock=lambda: DEC)
    b.complete("s" * 30, "u" * 270, 10)
    assert b.last_usage["estimated"] is True
    assert b.last_usage["prompt_tokens"] == 100 and b.last_usage["output_tokens"] == 100


def test_tool_capable_backend_keeps_tool_calls() -> None:
    class Tooly(FakeBackend):
        def complete_with_tools(self, system, messages, tools, max_tokens):
            return SimpleNamespace(text="done")

    prof = LLMProfile.from_dict("d", {"provider": "ollama", "model": "x:cloud"})
    b = metered(Tooly(), prof, None)
    assert b.complete_with_tools("s", [], [], 10).text == "done"


# --------------------------------------------------------------------------- fallback


def test_cloud_failure_falls_back_to_local(tmp_path: Path) -> None:
    cloud, local = FakeBackend(fail=True), FakeBackend("local answer")
    reg = _registry(tmp_path, {"deepseek-cloud": cloud, "qwen-local": local})
    b = reg.build("deepseek-cloud")
    assert isinstance(b, FallbackBackend)
    assert b.complete("s", "u", 10) == "local answer"
    assert b.used == "qwen-local"


def test_spend_cap_falls_back_too(tmp_path: Path) -> None:
    cloud, local = (
        FakeBackend(usage={"prompt_tokens": 10**6, "output_tokens": 0}),
        FakeBackend("local"),
    )
    reg = _registry(
        tmp_path,
        {"capped": cloud, "qwen-local": local},
        capped={
            "provider": "ollama",
            "model": "d:cloud",
            "price_in_per_m": 1.0,
            "monthly_cap_usd": 0.5,
            "fallback": "qwen-local",
        },
    )
    b = reg.build("capped")
    b.complete("s", "u", 10)  # $1 spent
    assert b.complete("s", "u", 10) == "local" and len(cloud.calls) == 1


def test_local_profile_never_falls_back_to_cloud(tmp_path: Path) -> None:
    reg = _registry(
        tmp_path,
        {"qwen-local": FakeBackend(fail=True), "deepseek-cloud": FakeBackend()},
        **{"qwen-local": {"provider": "mlx", "model": "q", "fallback": "deepseek-cloud"}},
    )
    b = reg.build("qwen-local")
    assert not isinstance(b, FallbackBackend)
    with pytest.raises(LLMBackendError):
        b.complete("s", "u", 10)


# --------------------------------------------------------------------------- privacy


def test_privacy_rules_drop_tagged_and_folder_notes(vault: Path) -> None:
    index = VaultIndex.build(vault)
    guarded, dropped = PrivacyRules(tags=["private"], dirs=["personal"]).filter_index(index)
    assert dropped == ["personal/health.org", "projects/salary.org"]
    assert "projects/acoustics_lab.org" in guarded.notes
    assert guarded.find("Offer notes") is None


def test_guard_only_applies_to_cloud_profiles(tmp_path: Path, vault: Path) -> None:
    reg = _registry(tmp_path, {})
    index = VaultIndex.build(vault)
    assert guard_index(index, reg.factory("qwen-local"))[1] == []
    assert len(guard_index(index, reg.factory("deepseek-cloud"))[1]) == 2
    assert guard_index(index, lambda: None)[1] == []  # global provider: unchanged


def test_review_refuses_private_note_on_cloud_but_not_local(tmp_path: Path, vault: Path) -> None:
    cloud, local = FakeBackend(), FakeBackend()
    reg = _registry(tmp_path, {"deepseek-cloud": cloud, "qwen-local": local})
    lines: list[str] = []
    rc = run_note_review(
        vault,
        "Offer notes",
        out_dir=tmp_path / "out",
        backend_factory=reg.factory("deepseek-cloud"),
        out=lines.append,
    )
    assert rc == 1 and "marked private" in lines[-1] and cloud.calls == []
    rc = run_note_review(
        vault,
        "Offer notes",
        out_dir=tmp_path / "out",
        backend_factory=reg.factory("qwen-local"),
        out=lambda s: None,
    )
    assert rc == 0 and len(local.calls) == 1


def test_cloud_review_context_leaves_private_mentions_out(tmp_path: Path, vault: Path) -> None:
    cloud = FakeBackend()
    reg = _registry(tmp_path, {"deepseek-cloud": cloud, "qwen-local": FakeBackend()})
    rc = run_note_review(
        vault,
        "Acoustics Lab",
        out_dir=tmp_path / "out",
        backend_factory=reg.factory("deepseek-cloud"),
        out=lambda s: None,
    )
    assert rc == 0
    assert "Health log" not in cloud.calls[0] and "Offer notes" not in cloud.calls[0]


# --------------------------------------------------------------------------- director


def _director(tmp_path: Path, specs, reg, backend=None) -> Director:
    return Director(
        specs=specs,
        queue=ReviewQueue.for_state_dir(tmp_path / ".journaler"),
        state=DirectorState(tmp_path / ".journaler" / "director" / "state.json"),
        roam_dir=tmp_path / "roam",
        output_dir=tmp_path / "outputs",
        state_dir=tmp_path / ".journaler",
        backend_factory=backend,
        profiles=reg,
    )


def test_director_job_runs_on_its_model_profile(tmp_path: Path, vault: Path) -> None:
    cloud, default = FakeBackend(), FakeBackend()
    reg = _registry(tmp_path, {"deepseek-cloud": cloud, "qwen-local": FakeBackend()})
    specs = load_job_specs(
        [{"name": "nr", "job": "note-review", "min_words": 0, "model": "deepseek-cloud"}]
    )
    d = _director(tmp_path, specs, reg, backend=lambda: default)
    spec, factory, label, err = d._model_for(specs[0])
    assert err is None and label.startswith("deepseek-cloud")
    assert spec.options["max_context_tokens"] == 50_000 and spec.options["response_tokens"] == 6_000
    assert d.run(datetime(2026, 12, 14, 9, 0), out=lambda s: None) == 0
    assert len(cloud.calls) == 1 and default.calls == []
    assert reg.usage_log.records()[0]["profile"] == "deepseek-cloud"


def test_director_job_with_unknown_profile_fails_cleanly(tmp_path: Path, vault: Path) -> None:
    reg = _registry(tmp_path, {})
    specs = load_job_specs([{"name": "nr", "job": "note-review", "model": "nope"}])
    d = _director(tmp_path, specs, reg, backend=lambda: FakeBackend())
    lines: list[str] = []
    assert d.run(datetime(2026, 12, 14, 9, 0), out=lines.append) == 1
    assert "unknown model profile 'nope'" in lines[-1]


# --------------------------------------------------------------------------- eval


def test_eval_writes_blind_side_by_side_and_skips_private_for_cloud(
    tmp_path: Path, vault: Path
) -> None:
    cloud, local = FakeBackend(), FakeBackend("not json at all")
    reg = _registry(tmp_path, {"deepseek-cloud": cloud, "qwen-local": local})
    rc = run_model_eval(
        vault,
        ["Drawings to Acoustics", "Offer notes"],
        models={n: reg.factory(n) for n in ("qwen-local", "deepseek-cloud")},
        out_dir=tmp_path / "evals",
        seed=1,
        now=datetime(2026, 12, 16, 9, 0),
        out=lambda s: None,
    )
    assert rc == 0
    org = (tmp_path / "evals" / "eval-20261216-090000.org").read_text()
    data = json.loads((tmp_path / "evals" / "eval-20261216-090000.json").read_text())
    assert "** Answer A" in org and "** Answer B" in org and "* Key and numbers" in org
    assert len(cloud.calls) == 1 and len(local.calls) == 2  # private note: local only
    first, second = data["notes"]
    statuses = {c["model"]: c["status"] for c in second["cells"]}
    assert statuses == {"qwen-local": "ok", "deepseek-cloud": "skipped_private"}
    parsed = {c["model"]: c["parsed"] for c in first["cells"]}
    assert parsed == {"qwen-local": False, "deepseek-cloud": True}
    assert data["totals"]["deepseek-cloud"]["kept"] == 1


# --------------------------------------------------------------------------- Ollama tool turns


def test_to_ollama_messages_translates_anthropic_tool_turns() -> None:
    messages = [
        {"role": "user", "content": "make a cube"},
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "Checking Blender."},
                {"type": "tool_use", "id": "t1", "name": "blender_health", "input": {}},
            ],
        },
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "t1", "content": "ok"},
            ],
        },
    ]
    out = to_ollama_messages(messages)
    assert out[0] == {"role": "user", "content": "make a cube"}
    assert out[1]["role"] == "assistant" and out[1]["content"] == "Checking Blender."
    assert out[1]["tool_calls"] == [{"function": {"name": "blender_health", "arguments": {}}}]
    assert out[2]["role"] == "tool" and out[2]["tool_name"] == "blender_health"
    assert out[2]["content"] == "ok"
