"""Cloud hand-off routing: rules, scope estimate, caps, privacy, hand-off brief,
result check and the ESCALATE line.  No model is called."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from types import SimpleNamespace

from engineering_hub.llm.profiles import LLMProfile, PrivacyRules, ProfileRegistry, UsageLog
from engineering_hub.llm.routing import (
    RouteDecision,
    RoutingRules,
    TaskScope,
    check_result,
    collect_org_ids,
    estimate_scope,
    handoff_brief,
    loaded_file_labels,
    private_material,
    route,
)

DEC = datetime(2026, 12, 16, 12, 0, tzinfo=UTC)


def _registry(tmp_path, *, monthly_cap=None, records=()) -> ProfileRegistry:
    log = UsageLog(tmp_path / "llm_usage.jsonl")
    for r in records:
        log.append(r)
    cloud = LLMProfile.from_dict(
        "deepseek-cloud",
        {
            "provider": "ollama",
            "model": "deepseek-v4.1-flash:cloud",
            "price_in_per_m": 0.30,
            "price_out_per_m": 1.20,
            "monthly_cap_usd": monthly_cap,
        },
    )
    local = LLMProfile.from_dict("qwen-122b", {"provider": "ollama", "model": "qwen3.5:122b"})
    return ProfileRegistry({"deepseek-cloud": cloud, "qwen-122b": local}, usage_log=log)


def _rules(**kw) -> RoutingRules:
    data = {"cloud_profile": "deepseek-cloud", "local_profile": "qwen-122b"}
    data.update(kw)
    return RoutingRules.from_dict(data)


def _big(rules: RoutingRules, **kw) -> TaskScope:
    # ~60k tokens of context: over the 32k local limit.
    return estimate_scope(
        rules, "research", "find every past note on flanking", "x" * 180_000, **kw
    )


# ── rules ────────────────────────────────────────────────────────────────────


def test_rules_from_dict_defaults_and_overrides() -> None:
    assert RoutingRules.from_dict(None).enabled is False
    rules = _rules(max_local_notes=5, confirm_above_usd="0.10", cloud_projects=[42, "acme"])
    assert rules.enabled is True  # a cloud_profile turns routing on
    assert rules.max_local_notes == 5 and rules.confirm_above_usd == 0.10
    assert rules.cloud_projects == ["42", "acme"]
    assert rules.agent_tool_calls["blender"] == 12
    assert RoutingRules.from_dict({"cloud_profile": "x", "enabled": False}).enabled is False
    over = RoutingRules.from_dict({"agent_output_tokens": {"research": 9000}})
    assert over.agent_output_tokens["research"] == 9000
    assert over.agent_output_tokens["technical-writer"] == 6000


def test_project_allowed_only_for_listed_projects() -> None:
    rules = _rules(cloud_projects=["42", "Acme"])
    assert rules.project_allowed(None) and rules.project_allowed("")
    assert rules.project_allowed(42) and rules.project_allowed("acme")
    assert not rules.project_allowed(7)


# ── scope and decision ───────────────────────────────────────────────────────


def test_estimate_scope_uses_agent_defaults() -> None:
    rules = _rules()
    s = estimate_scope(rules, "Blender", "make a cube", "y" * 3000)
    assert s.agent == "blender" and s.tool_calls == 12
    assert s.input_tokens == (len("make a cube") + 3000) // 3 + 2000
    assert s.prompt_tokens_total == s.input_tokens * 13
    w = estimate_scope(rules, "technical-writer", "draft", tool_calls=0, output_tokens=100)
    assert w.tool_calls == 0 and w.output_tokens == 100


def test_small_job_stays_local(tmp_path) -> None:
    rules = _rules()
    d = route(estimate_scope(rules, "research", "one quick question"), rules, _registry(tmp_path))
    assert d.tier == "local" and d.backend == "qwen-122b"
    assert d.reasons == ["fits the local model"] and d.kept_local_because is None


def test_routing_off_never_goes_to_cloud(tmp_path) -> None:
    rules = _rules(enabled=False)
    d = route(_big(rules), rules, _registry(tmp_path), now=DEC)
    assert d.tier == "local" and d.kept_local_because is None


def test_big_job_goes_to_cloud_with_reasons_and_cost(tmp_path) -> None:
    rules = _rules()
    d = route(_big(rules, notes=30), rules, _registry(tmp_path), now=DEC)
    assert d.is_cloud and d.backend == "deepseek-cloud"
    assert any("tokens to read" in r for r in d.reasons)
    assert any("30 notes" in r for r in d.reasons)
    # 62k in at $0.30/M + 3k out at $1.20/M is about two cents: no confirm needed.
    assert 0.01 < d.est_cost_usd < 0.03 and d.needs_confirm is False
    assert any(line.startswith("Estimated cost:") for line in d.explain())


def test_escalate_alone_is_a_reason(tmp_path) -> None:
    rules = _rules()
    s = estimate_scope(rules, "research", "small but tricky", escalate=True)
    d = route(s, rules, _registry(tmp_path), now=DEC)
    assert d.is_cloud and d.reasons == ["the local model asked to hand it off"]


def test_confirm_above_amount(tmp_path) -> None:
    rules = _rules(confirm_above_usd=0.01)
    d = route(_big(rules), rules, _registry(tmp_path), now=DEC)
    assert d.is_cloud and d.needs_confirm
    assert "Needs your OK" in " ".join(d.explain())


def test_missing_cloud_profile_keeps_local(tmp_path) -> None:
    rules = _rules(cloud_profile="nope")
    d = route(_big(rules), rules, _registry(tmp_path), now=DEC)
    assert d.tier == "local" and "no cloud profile" in d.kept_local_because
    assert route(_big(rules), rules, None).tier == "local"


def test_client_project_stays_local_unless_listed(tmp_path) -> None:
    rules = _rules()
    d = route(_big(rules, project=7), rules, _registry(tmp_path), now=DEC)
    assert d.tier == "local" and "client project '7'" in d.kept_local_because
    listed = _rules(cloud_projects=[7])
    assert route(_big(listed, project=7), listed, _registry(tmp_path), now=DEC).is_cloud


def test_private_notes_stay_local(tmp_path) -> None:
    rules = _rules()
    names = ["a.org", "b.org", "c.org", "d.org"]
    d = route(_big(rules, private_notes=names), rules, _registry(tmp_path), now=DEC)
    assert d.tier == "local"
    assert "a.org, b.org, c.org and 1 more" in d.kept_local_because


def test_run_cap_keeps_local(tmp_path) -> None:
    rules = _rules(run_cap_usd=0.001)
    d = route(_big(rules), rules, _registry(tmp_path), now=DEC)
    assert d.tier == "local" and "per-run cap" in d.kept_local_because


def test_daily_cap_counts_only_today(tmp_path) -> None:
    rules = _rules(daily_cap_usd=1.00)
    spent = [
        {"ts": "2026-12-16T09:00:00+00:00", "profile": "deepseek-cloud", "cost_usd": 0.99},
        {"ts": "2026-12-15T09:00:00+00:00", "profile": "deepseek-cloud", "cost_usd": 5.0},
        {"ts": "2026-12-16T09:00:00+00:00", "profile": "other", "cost_usd": 5.0},
    ]
    reg = _registry(tmp_path, records=spent)
    assert reg.usage_log.day_spend("deepseek-cloud", DEC) == 0.99
    d = route(_big(rules), rules, reg, now=DEC)
    assert d.tier == "local" and "daily cap" in d.kept_local_because


def test_monthly_cap_keeps_local(tmp_path) -> None:
    rules = _rules(daily_cap_usd=100)
    spent = [{"ts": "2026-12-02T09:00:00+00:00", "profile": "deepseek-cloud", "cost_usd": 4.99}]
    d = route(_big(rules), rules, _registry(tmp_path, monthly_cap=5, records=spent), now=DEC)
    assert d.tier == "local" and "monthly cap" in d.kept_local_because


def test_registry_reads_llm_routing_from_settings(tmp_path) -> None:
    settings = SimpleNamespace(
        llm_profiles={"deepseek-cloud": {"provider": "ollama", "model": "m:cloud"}},
        llm_routing={"cloud_profile": "deepseek-cloud", "daily_cap_usd": 2},
        journaler_state_dir=tmp_path,
    )
    reg = ProfileRegistry.from_settings(settings)
    assert reg.routing.enabled and reg.routing.daily_cap_usd == 2.0
    assert ProfileRegistry.from_settings(SimpleNamespace(llm_profiles={})).routing is None


# ── context reading, brief and result check ──────────────────────────────────


CONTEXT = """### roam/acoustics.org
```
#+title: Acoustics
#+filetags: :acoustics:
```
### roam/health/doctor.org
```
#+title: Doctor
```
### roam/diary.org
```
#+filetags: :journal:private:
```"""


def test_private_material_by_tag_and_folder() -> None:
    assert loaded_file_labels(CONTEXT) == [
        "roam/acoustics.org",
        "roam/health/doctor.org",
        "roam/diary.org",
    ]
    privacy = PrivacyRules(tags=["private"], dirs=["roam/health"])
    assert private_material(CONTEXT, privacy) == ["roam/health/doctor.org", "roam/diary.org"]
    assert private_material("#+filetags: :private:", privacy) == ["the job's context"]
    assert private_material("nothing here", privacy) == []
    assert private_material(CONTEXT, None) == []


def test_handoff_brief_names_reasons_and_limits() -> None:
    scope = TaskScope(agent="research", input_tokens=40_000, output_tokens=3000)
    d = RouteDecision("cloud", "deepseek-cloud", scope, reasons=["40 notes (local limit 20)"])
    brief = handoff_brief(d, "  map every flanking note  ")
    assert brief.startswith("## Hand-off brief")
    assert "40 notes (local limit 20)" in brief
    assert "Goal: map every flanking note" in brief and "3,000 tokens" in brief
    assert "Don't invent links" in brief


def test_check_result_flags_unknown_ids_and_missing_files(tmp_path) -> None:
    (tmp_path / "roam").mkdir()
    (tmp_path / "roam" / "a.org").write_text(":PROPERTIES:\n:ID: abc-1\n:END:\n")
    ids = collect_org_ids([tmp_path])
    assert ids == {"abc-1"}
    text = (
        "See [[id:abc-1][A]] and [[id:zzz-9][Z]], also [[file:roam/a.org][a]] "
        "and [[file:roam/gone.org]] and [[id:zzz-9]] again."
    )
    warnings = check_result(text, roots=[tmp_path], known_ids=ids)
    assert warnings == ["unknown note id zzz-9", "missing file roam/gone.org"]
    # Without known ids, id links aren't judged.
    assert check_result("[[id:whatever]]", known_ids=None) == []


def test_route_dry_run_command_prints_json(tmp_path, monkeypatch, capsys) -> None:
    import pytest

    cli = pytest.importorskip("engineering_hub.cli")
    settings = SimpleNamespace(
        llm_profiles={
            "deepseek-cloud": {
                "provider": "ollama",
                "model": "deepseek-v4.1-flash:cloud",
                "price_in_per_m": 0.3,
                "price_out_per_m": 1.2,
            }
        },
        llm_routing={"cloud_profile": "deepseek-cloud"},
        journaler_state_dir=tmp_path,
    )
    monkeypatch.setattr(cli, "load_settings", lambda _path: settings)
    args = argparse.Namespace(
        config=None,
        task="summarize the year",
        agent="research",
        project=None,
        file=[],
        notes=40,
        context_tokens=50_000,
        tool_calls=None,
        output_tokens=None,
        escalate=False,
        force=False,
        json=True,
    )
    assert cli.cmd_route(args) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["tier"] == "cloud" and out["backend"] == "deepseek-cloud"
    assert out["notes"] == 40 and out["needs_confirm"] is False
