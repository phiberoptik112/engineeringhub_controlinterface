"""``vault qualify``: cases, free measurements, blind review, privacy and agreement."""

from __future__ import annotations

import json
from datetime import date, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from engineering_hub.vault import cloud_view, hub_suggest, qualify
from engineering_hub.vault.cloud_view import CloudView
from engineering_hub.vault.discuss import Persona
from engineering_hub.vault.index import VaultIndex
from engineering_hub.vault.qualify import (
    Case,
    agreement,
    build_cases,
    latest_run,
    load_cases,
    measure,
    parse_verdicts,
    plan_review,
    quiz_cases,
    run_models,
    run_review,
    save_cases,
    still_cleared,
)
from engineering_hub.vault.store import chunk_note, passage_hash
from engineering_hub.vault.topic_hubs import read_topic_hubs

TODAY = date(2026, 12, 20)
NOW = datetime(2026, 12, 20, 12, 0)
SECRET = "zebra"
IDS = [f"22222222-0000-0000-0000-00000000000{i}" for i in range(1, 7)]


def _note(node_id: str, title: str, body: str) -> str:
    return f":PROPERTIES:\n:ID:       {node_id}\n:END:\n#+title: {title}\n\n{body}"


FILES = {
    "CLAUDE.md": f"""## Topic hubs

| Journal name | Node | ID | Kind |
|---|---|---|---|
| Widget | widget_testbed | `{IDS[0]}` | project |
| Gizmo | gizmo_bench | `{IDS[1]}` | project |
""",
    "projects/widget.org": _note(IDS[0], "widget_testbed", "* Status\nWaiting for a gasket.\n"),
    "projects/gizmo.org": _note(IDS[1], "gizmo_bench", "* Status\nIdle since spring.\n"),
    "references/seal.org": _note(IDS[2], "Seal notes", "Silicone and cork.\n"),
    "journal/2026-12-15.org": _note(IDS[3], "2026-12-15", f"""* Today's Notes
** Bench
The Widget gasket arrived and the seal leaks at 200 Hz.
** Evening
The Widget made me think of the {SECRET}.
"""),
    "journal/2026-12-16.org": _note(IDS[4], "2026-12-16", """* Today's Notes
The Gizmo ran for two hours without a fault.
"""),
}
PEOPLE = [
    Persona("sam-id", "Sam (Engineer)", "measures", "plain", ["seal"]),
    Persona("nora-id", "Nora (Modeler)", "simulates", "plain", ["models"]),
]
HUB_ANSWER = """TYPE: section
TITLE: Leak tests
WHY: Only in the journal.
TEXT:
- Leak at 200 Hz [P1 "the seal leaks at 200 Hz"]
- Invented [P1 "the seal leaks at 300 Hz"]

TYPE: idea
TITLE: Try cork
WHY: It may seal better.
TEXT: - Cut one ring."""
POINTS = '- It leaks [P1 "seal leaks at 200 Hz"]\n- Measure again (general)\n- Made up [P1]'


class Writer:
    def __init__(self, quiz: str = "ANSWER: 63 dB") -> None:
        self.quiz, self.prompts = quiz, []

    def complete(self, system: str, user: str, max_tokens: int) -> str:
        self.prompts.append(system + user)
        if "ANSWER:" in user:
            return self.quiz
        return HUB_ANSWER if "TYPE: section" in user else POINTS


class Judge:
    def __init__(self, fail: int = 0) -> None:
        self.prompts, self.fail = [], fail

    def complete(self, system: str, user: str, max_tokens: int) -> str:
        self.prompts.append(system + user)
        if self.fail:
            self.fail -= 1
            raise RuntimeError("busy")
        if system.startswith("You improve"):
            return "TASK: hub\nADD: Copy the quote before you\nwrite the point.\nTASK: quiz\nADD: x"
        return ("1: supported=yes right=yes useful=yes - fine\n"
                "**2**: supported=no right=unsure useful=no - not in the notes\n"
                "3: supported=general right=yes useful=yes - ok\nFIX: Quote first.")


@pytest.fixture
def vault(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "vault"
    for rel, text in FILES.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text, encoding="utf-8")

    def view(settings=None) -> CloudView:
        return CloudView(
            passage_hash(n.display_title, c.heading, c.text)
            for n in VaultIndex.build(root).notes.values()
            for c in chunk_note(n)
            if SECRET not in c.text
        )

    monkeypatch.setattr(cloud_view, "active_view", view)
    monkeypatch.setattr(
        cloud_view, "_load_settings", lambda: SimpleNamespace(llm_provider="anthropic")
    )
    return root


@pytest.fixture(autouse=True)
def _short_notes_count(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(qualify, "SUMMARY_MIN_CHARS", 50)


def _index(vault: Path) -> VaultIndex:
    return hub_suggest.cleared_index(VaultIndex.build(vault), None, read_topic_hubs(vault))


def _run(vault: Path, models=None, **kw):
    cases = build_cases(vault, PEOPLE, TODAY)
    run_dir = vault.parent / "out" / "runs" / "1"
    log: list[str] = []
    data = run_models(cases, models or {"small": Writer}, run_dir, now=NOW, out=log.append,
                      **{"repeat": 1, **kw})
    return data, run_dir, log


def test_cases_cover_the_tasks_and_hold_cleared_text_only(vault: Path) -> None:
    cases = build_cases(vault, PEOPLE, TODAY)
    assert {c.task for c in cases} == {"hub", "discuss", "summary"}
    assert {c.split for c in cases if c.task == "hub"} == {"tune", "unseen"}
    save_cases(vault.parent / "cases.json", cases, NOW)
    assert SECRET not in (vault.parent / "cases.json").read_text(encoding="utf-8")
    assert load_cases(vault.parent / "cases.json") == cases
    assert all(still_cleared(c, _index(vault)) for c in cases)


def test_periods_with_next_to_nothing_are_not_summarized(vault: Path, monkeypatch) -> None:
    monkeypatch.setattr(qualify, "SUMMARY_MIN_CHARS", 5_000)
    assert not [c for c in build_cases(vault, PEOPLE, TODAY) if c.task == "summary"]


def test_measures_quotes_usable_answers_and_claims(vault: Path) -> None:
    cases = {c.id: c for c in build_cases(vault, PEOPLE, TODAY)}
    hub = next(c for c in cases.values() if c.task == "hub" and "gasket arrived" in c.context
               and "widget" in c.hub_path)
    got = measure(hub, HUB_ANSWER)
    assert (got["points"], got["backed"], got["proposals_kept"]) == (2, 1, 2)
    assert len(got["claims"]) == 3 and got["claims"][2].startswith('idea "Try cork"')
    got = measure(cases["summary-1"], POINTS)
    assert (got["points"], got["backed"], len(got["claims"])) == (2, 1, 3)
    assert not measure(hub, "")["answered"] and not measure(hub, "Nice note!")["usable"]


@pytest.mark.parametrize(
    "number, answer, right",
    [
        (1, "125-4000 Hz", True), (1, "125 Hz to 4 kHz", True), (1, "100-3150", False),
        (2, "80 - 4,000", True), (2, "180-4000", False), (4, "283", True), (4, "141", False),
        (5, "a factor of 4", True), (5, "2", False), (8, "3,430 Hz", True), (11, "No", True),
        (11, "not known", False), (12, "0.5", True), (14, "1.04 ms", True), (14, "1.05", False),
    ],
)
def test_quiz_answers(number: int, answer: str, right: bool) -> None:
    got = measure(quiz_cases()[number - 1], f"Thinking... 125-4000\nANSWER: {answer}")
    assert got["right"] is right


def test_run_keeps_going_past_a_broken_model_and_writes_a_scorecard(vault: Path) -> None:
    def broken():
        raise RuntimeError("no such model")

    class Down:
        def complete(self, *a) -> str:
            raise RuntimeError("offline")

    data, run_dir, log = _run(
        vault, {"broken": broken, "down": Down, "small": Writer}, repeat=2
    )
    assert "broken: can't be used: no such model" in log
    assert sum(r["model"] == "down" for r in data["results"]) == 3  # given up on
    small = [r for r in data["results"] if r["model"] == "small"]
    assert len(small) == 2 * len(data["cases"]) and {r["round"] for r in small} == {1, 2}
    card = (run_dir / "scorecard.org").read_text(encoding="utf-8")
    assert "| small | 100%" in card and "offline" in card
    assert "small gave the same answers in every round" in card
    assert latest_run(vault.parent / "out") == run_dir


def test_review_is_blind_and_learns_from_tuning_cases_only(vault: Path) -> None:
    data, run_dir, _ = _run(vault, {"small-model": Writer, "other-model": Writer})
    plan = plan_review(data, _index(vault))
    assert len(plan.rows) == len(data["results"]) and "$" in plan.describe(3, 15)
    judge = Judge()
    run_review(run_dir, data, plan, judge, judge_label="big", out=lambda s: None)
    assert not any("small-model" in p or "other-model" in p for p in judge.prompts)
    coach = judge.prompts[-1]
    unseen = next(c for c in data["cases"] if c["task"] == "hub" and c["split"] == "unseen")
    assert coach.startswith("You improve") and unseen["hub_text"] not in coach
    prompts = json.loads((run_dir / "prompts.json").read_text(encoding="utf-8"))
    assert prompts == {"hub": "Copy the quote before you write the point."}
    card = (run_dir / "scorecard.org").read_text(encoding="utf-8")
    assert "What the reviewer said (big)" in card and "67% (" in card
    assert not plan_review(data, _index(vault)).rows  # nothing is paid for twice

    writer = Writer()
    run_models(load_cases_from(data), {"m": lambda: writer}, run_dir.parent / "2", repeat=1,
               extra=prompts, now=NOW, out=lambda s: None)
    assert sum("Copy the quote before" in p for p in writer.prompts) == 2  # the hub cases


def load_cases_from(data) -> list[Case]:
    return [Case(**c) for c in data["cases"]]


def test_cases_no_longer_cleared_are_not_sent(vault: Path, monkeypatch) -> None:
    data, run_dir, _ = _run(vault)
    journal = vault / "journal/2026-12-15.org"
    journal.write_text(
        journal.read_text(encoding="utf-8").replace("the seal leaks", f"the {SECRET} leaks"),
        encoding="utf-8",
    )
    plan = plan_review(data, _index(vault))
    sent = {data["results"][i]["case"] for i in plan.rows}
    with_it = {c["id"] for c in data["cases"] if "the seal leaks" in c["context"]}
    assert with_it and with_it == set(plan.left_out) and not with_it & sent


def test_an_interrupted_review_goes_on_where_it_stopped(vault: Path) -> None:
    data, run_dir, _ = _run(vault)
    plan = plan_review(data, _index(vault))
    run_review(run_dir, data, plan, Judge(fail=3), out=lambda s: None)
    assert len(plan_review(data, _index(vault)).rows) == len(plan.rows)
    assert not (run_dir / "prompts.json").exists()


def test_your_grades_are_compared_and_never_overwritten(vault: Path) -> None:
    data, run_dir, _ = _run(vault)
    run_review(run_dir, data, plan_review(data, _index(vault)), Judge(), out=lambda s: None)
    path = run_dir / "grade.org"
    text = path.read_text(encoding="utf-8")
    assert "small" not in text and "not in the notes" not in text
    graded = text.replace("Grade:\n", "Grade: y y y\n")
    path.write_text(graded, encoding="utf-8")
    got = agreement(data, graded)
    total = got["supported"][1]
    assert total == graded.count("Grade: y y y") and 0 < got["right"][0] < total
    assert agreement(data, text)["right"] == (0, 0)
    qualify.run_review(run_dir, data, plan_review(data, _index(vault)), Judge(),
                       out=lambda s: None)
    assert path.read_text(encoding="utf-8") == graded


def test_verdicts_outside_the_list_are_ignored() -> None:
    found, fix = parse_verdicts(
        "1: supported=yes right=no useful=yes - wrong sign\n9: supported=yes right=yes useful=yes\n"
        "2: maybe\nFIX: NONE", 2)
    assert list(found) == [1] and found[1]["reason"] == "wrong sign" and fix == ""
