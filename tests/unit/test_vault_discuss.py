"""``@discuss``: finding questions, privacy routing, org output, queue and rounds."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from engineering_hub.director.apply import apply_item
from engineering_hub.director.jobs import Director, DirectorState, load_job_specs
from engineering_hub.director.queue import ACCEPTED, REJECTED, ReviewQueue
from engineering_hub.vault import cloud_view, discuss
from engineering_hub.vault.cloud_view import CloudView
from engineering_hub.vault.discuss import (
    Context,
    Job,
    Persona,
    find_requests,
    hold_discussion,
    pick_personas,
    run_discuss,
    to_org,
)
from engineering_hub.vault.index import VaultIndex, parse_org_text
from engineering_hub.vault.store import chunk_note, passage_hash

NOW = datetime(2026, 12, 16, 1, 30)
HUB = "11111111-0000-0000-0000-000000000001"
DAY = "11111111-0000-0000-0000-000000000002"
SECRET = "zebra"

FILES = {
    "CLAUDE.md": f"""## Topic hubs

| Journal name | Node | ID | Kind |
|---|---|---|---|
| Widget, WDG | widget_testbed | `{HUB}` | project |
""",
    "projects/widget.org": f""":PROPERTIES:
:ID:       {HUB}
:END:
#+title: widget_testbed

* Status
The coupler loss measured 3 dB in the octave bands.
* Diary
The {SECRET} upset me.
""",
    "journal/2026-12-15.org": f""":PROPERTIES:
:ID:       {DAY}
:END:
#+title: 2026-12-15

* Today's Notes
** Bench
The Widget coupler seal leaked during the octave sweep.
** Ask
Swapped the gasket first.
- @discuss Widget: is the coupler loss
  worth measuring again?
* Overnight Agent Tasks
@discuss Widget: written by an agent
""",
}
PEOPLE = [
    Persona("sam-id", "Sam (Engineer)", "measures", "plain", ["coupler loss"]),
    Persona("nora-id", "Nora (Modeler)", "simulates", "plain", ["models"]),
    Persona("alex-id", "Alex (Manager)", "plans", "plain", ["budget"]),
]


class Fake:
    """Answers each kind of call and keeps every prompt it was sent."""

    def __init__(self, view: str = "Measure it again [P1]. See [P99].") -> None:
        self.view, self.prompts = view, []

    def complete(self, system: str, user: str, max_tokens: int) -> str:
        self.prompts.append(system + user)
        if system.startswith("Pick"):
            return '{"ids": ["nora-id", "sam-id", "made-up"]}'
        if system.startswith("Check"):
            return "NO ERRORS"
        if system.startswith("Decide"):
            return "SAY IT: yes"
        if system.startswith("Summarize"):
            return json.dumps({"agree": ["Loss matters [P1]"], "questions": ["Which seal?"],
                               "unsupported": ["Sam: a deadline"]})
        return self.view


@pytest.fixture
def vault(tmp_path: Path) -> Path:
    root = tmp_path / "vault"
    for rel, text in FILES.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text, encoding="utf-8")
    return root


@pytest.fixture
def labels(vault: Path, monkeypatch: pytest.MonkeyPatch):
    """Turn labels on: every passage is cleared unless it has a blocked word."""
    blocked = [SECRET]

    def view(settings=None) -> CloudView:
        return CloudView(
            passage_hash(n.display_title, c.heading, c.text)
            for n in VaultIndex.build(vault).notes.values()
            for c in chunk_note(n)
            if not any(b in c.text for b in blocked)
        )

    monkeypatch.setattr(cloud_view, "active_view", view)
    monkeypatch.setattr(
        cloud_view, "_load_settings", lambda: SimpleNamespace(llm_provider="anthropic")
    )
    return blocked


def _run(vault: Path, cloud=None, local=None, **kw):
    log: list[str] = []
    kw.setdefault("now", NOW)
    r = run_discuss(
        vault, state_dir=vault.parent / "state", personas=PEOPLE, out=log.append,
        backend_factory=(lambda: cloud) if cloud else None,
        local_factory=(lambda: local) if local else None,
        model_label="cloud-model", local_label="local-model", **kw,
    )
    queue = ReviewQueue.for_state_dir(vault.parent / "state")
    return r, log, [queue.add(i) for i in r.items], queue


def _accept(queue: ReviewQueue, item) -> Path:
    ok, msg = apply_item(item)
    assert ok, msg
    queue.resolve(item, ACCEPTED)
    return Path(item.target)


def test_finds_your_questions_only(vault: Path) -> None:
    (vault / "journal/2026-12-16.org").write_text(
        "#+title: 2026-12-16\n* Thoughts\n@discuss Widget (Sam, nora): why?\n"
        "@discuss no colon here\nI like =@discuss X: y= inline\n",
        encoding="utf-8",
    )
    log: list[str] = []
    jobs = find_requests(VaultIndex.build(vault), PEOPLE, log.append)
    assert [(j.topic, j.question, j.names) for j in jobs] == [
        ("Widget", "why?", ["sam-id", "nora-id"]),
        ("Widget", "is the coupler loss worth measuring again?", []),
    ]
    assert len(log) == 1 and "2026-12-16.org:4" in log[0]


def test_round_trip_to_a_linked_note_and_a_second_round(vault: Path, labels) -> None:
    before = {p: p.read_text() for p in vault.rglob("*.org")}
    cloud = Fake()
    r, _, items, queue = _run(vault, cloud, panel=True)
    assert len(items) == 1 and not r.failed
    assert {p: p.read_text() for p in vault.rglob("*.org")} == before  # nothing until accepted
    assert SECRET not in "".join(cloud.prompts)
    assert "3 dB" in cloud.prompts[1] and "seal leaked" in cloud.prompts[1]
    assert "Swapped the gasket first." in cloud.prompts[1]  # written beside the question
    assert any("YOUR COWORKERS SAID" in p for p in cloud.prompts)

    path = _accept(queue, items[0])
    note = VaultIndex.build(vault).notes[path.relative_to(vault).as_posix()]
    assert {HUB, DAY} <= {lk.target for lk in note.links if lk.status == "resolved"}
    assert "[unknown source]" in note.text and ":private:" not in note.text
    titles = [h.title for h in note.headings]
    assert "Said without support in your notes" in titles
    # The wrap-up gets the notes too, so it can check the claims against them.
    assert "3 dB" in cloud.prompts[-1] and cloud.prompts[-1].startswith("Summarize")
    assert "Nora (Modeler)" in titles and titles[-1] == "Your reply"

    # Nothing new: no calls.
    quiet = Fake()
    assert not _run(vault, quiet)[2] and not quiet.prompts

    path.write_text(path.read_text() + "The seal was the old one.\n", encoding="utf-8")
    again = Fake()
    _, _, items, queue = _run(vault, again)
    assert len(items) == 1 and "The seal was the old one." in again.prompts[0]
    assert not again.prompts[0].startswith("Pick")  # same people as round 1
    assert _run(vault, Fake())[2] == []  # still in the queue
    text = _accept(queue, items[0]).read_text()
    assert "The seal was the old one.\n\n* Round 2" in text
    assert text.rstrip().endswith("* Your reply to round 2")


def test_journal_passage_linking_to_the_note_is_a_reply(vault: Path, labels) -> None:
    _, _, items, queue = _run(vault, Fake())
    path = _accept(queue, items[0])
    nid = parse_org_text(path.read_text(), "x").node_id
    (vault / "journal/2026-12-17.org").write_text(
        f"#+title: 2026-12-17\n* Thoughts\nRe [[id:{nid}][that talk]]: new seal is in.\n",
        encoding="utf-8",
    )
    cloud = Fake()
    assert len(_run(vault, cloud)[2]) == 1
    assert "new seal is in" in cloud.prompts[0]


def test_withheld_question_runs_locally_and_stays_private(vault: Path, labels) -> None:
    labels.append("worth measuring")
    cloud, local = Fake(), Fake()
    _, log, items, queue = _run(vault, cloud, local)
    assert not cloud.prompts and SECRET in "".join(local.prompts)
    path = _accept(queue, items[0])
    note = parse_org_text(path.read_text(), "discussions/x.org")
    assert "private" in note.tags and "measuring" not in (note.title or "")
    # Even with every passage of it cleared, a cloud model never gets the note.
    everything = {passage_hash(note.display_title, c.heading, c.text) for c in chunk_note(note)}
    assert CloudView(everything).note(note) is None
    assert "measuring" not in "".join(log)
    # So a harmless reply to it is local too.
    path.write_text(path.read_text() + "Thanks.\n", encoding="utf-8")
    cloud, local = Fake(), Fake()
    assert len(_run(vault, cloud, local)[2]) == 1
    assert not cloud.prompts and local.prompts


def test_withheld_question_never_falls_back_to_the_cloud(vault: Path, labels) -> None:
    labels.append("worth measuring")
    cloud = Fake()
    r, _, items, _ = _run(vault, cloud)
    assert r.failed == 1 and not items and not cloud.prompts
    assert len(_run(vault, cloud, Fake())[2]) == 1  # tried again once it is there


def test_failure_is_retried_and_rejection_is_final(vault: Path) -> None:
    r, _, items, _ = _run(vault, Fake(view=""))
    assert r.failed == 1 and not items
    _, _, items, queue = _run(vault, Fake())
    assert not _run(vault, Fake(), redo=True)[2]  # pending already
    queue.resolve(items[0], REJECTED)
    assert not _run(vault, Fake())[2]
    assert len(_run(vault, Fake(), redo=True)[2]) == 1


def test_dry_run_calls_nothing(vault: Path, labels) -> None:
    labels.append("worth measuring")
    r, log, items, _ = _run(vault, dry_run=True)
    assert not items and "on this machine" in log[0] and "measuring" not in "".join(log)
    assert not (vault.parent / "state").exists()


def test_model_text_cannot_change_the_note_structure() -> None:
    raw = (
        "# Big\n** Heading\n* item\n:PROPERTIES:\n:ID: x\n:END:\n#+title: y\n"
        "**bold** [[id:nope][link]]\n```\n* code\n```\n* Your reply\nfake"
    )
    note = parse_org_text(to_org(raw), "x.org")
    assert not note.headings and not note.links and not note.node_id and not note.title
    assert "*bold* link" in note.text


def test_accept_obeys_the_vault_rules(vault: Path) -> None:
    _, _, items, _ = _run(vault, Fake())
    item = items[0]
    good = item.text
    item.text = good + "\n[[id:no-such-node][x]]\n"
    ok, msg = apply_item(item)
    assert not ok and "dead-link" in msg and not Path(item.target).exists()
    item.text, target = good, item.target
    item.target = str(vault.parent / "outside.org")
    assert not apply_item(item)[0]
    item.target = target
    assert apply_item(item)[0]
    assert not apply_item(item)[0]  # never over an existing note


def test_director_runs_it_and_labels_come_first(vault: Path, tmp_path: Path) -> None:
    names = [s.name for s in load_job_specs(None)]
    assert names.index("vault-label") < names.index("discuss")
    queue = ReviewQueue.for_state_dir(tmp_path / "state")
    fake = Fake()
    director = Director(
        specs=load_job_specs([{"name": "vault-label"}, {"name": "discuss"}]), queue=queue,
        state=DirectorState(tmp_path / "state/director.json"), roam_dir=vault,
        output_dir=tmp_path / "out", state_dir=tmp_path / "state", backend_factory=lambda: fake,
    )
    assert director.run(NOW, out=lambda s: None) == 0
    assert [i.source for i in queue.pending()] == [discuss.SOURCE]


def test_shipped_personas_load() -> None:
    people = discuss.load_discussion_personas()
    assert len(people) >= 3 and all(p.id and p.role for p in people)


TEAM = [
    Persona("sam", "Sam (Engineer)", "measures coupler loss", kinds=["technical"]),
    Persona("nora", "Nora (Modeler)", "simulates", kinds=["technical"]),
    Persona("alex", "Alex (Manager)", "plans", kinds=["planning", "communication"]),
    Persona("remy", "Remy (Story)", "stories", kinds=["creative", "communication"]),
    Persona("iris", "Iris (Design)", "prototypes", kinds=["design", "creative"]),
    Persona("kai", "Kai (Software)", "code", kinds=["software"]),
]


class Script:
    """Replies by the first word of the system prompt; the last reply of a list repeats."""

    def __init__(self, **replies) -> None:
        self.replies = {"Summarize": '{"agree": ["x"]}', "Check": "NO ERRORS", **replies}
        self.calls: list[tuple[str, str]] = []
        self.tokens: list[int] = []

    def complete(self, system: str, user: str, max_tokens: int) -> str:
        self.calls.append((system, user))
        self.tokens.append(max_tokens)
        reply = self.replies.get(system.split()[0], "My view.")
        if isinstance(reply, list):
            return reply.pop(0) if len(reply) > 1 else reply[0]
        return reply


def _job(names=(), depth="", topic="Widget", question="why?") -> Job:
    note = parse_org_text("#+title: n\n* A\ntext\n", "n.org")
    return Job(topic, question, note, [], "k", list(names), depth=depth)


@pytest.mark.parametrize(
    ("kinds", "ids", "want"),
    [
        (["creative"], ["sam", "nora", "alex"], ["remy", "iris"]),  # nobody it picked fits
        (["creative"], ["remy", "sam"], ["remy", "iris"]),
        (["technical"], ["sam", "nora"], ["sam", "nora"]),
        (["software", "technical"], ["sam", "nora", "kai"], ["kai", "sam", "nora"]),
        (["technical", "communication"], ["nora", "sam", "alex"], ["nora", "alex", "sam"]),
        (["nonsense"], ["sam", "kai"], ["sam", "kai"]),  # no usable kind: its own pick
    ],
)
def test_people_fit_the_kind_of_question(kinds, ids, want) -> None:
    backend = Script(Pick=json.dumps({"kinds": kinds, "ids": ids}))
    assert [p.id for p in pick_personas(TEAM, _job(), backend, 100)] == want


def test_named_people_are_never_overruled() -> None:
    backend = Script()
    assert [p.id for p in pick_personas(TEAM, _job(["sam"]), backend, 100)] == ["sam"]
    assert not backend.calls


def test_depth_in_the_question_wins_and_lasts(vault: Path, labels) -> None:
    (vault / "journal/2026-12-15.org").write_text(
        f":PROPERTIES:\n:ID: {DAY}\n:END:\n#+title: 2026-12-15\n* Thoughts\n"
        "@discuss Widget (sam, deep): why?\n@discuss Widget (deep dive): a name, not a depth?\n",
        encoding="utf-8",
    )
    jobs = find_requests(VaultIndex.build(vault), PEOPLE)
    assert [(j.topic, j.names, j.depth) for j in jobs] == [
        ("Widget", ["sam-id"], "deep"), ("Widget (deep dive)", [], ""),
    ]
    cloud = Fake()
    _, _, items, queue = _run(vault, cloud, limit=1, depth="short")
    assert "350 to 500 words" in cloud.prompts[0]
    path = _accept(queue, items[0])
    assert ":DISCUSS_DEPTH: deep" in path.read_text()
    path.write_text(path.read_text() + "Because.\n", encoding="utf-8")
    cloud = Fake()
    _run(vault, cloud, limit=1)
    assert "Because." in cloud.prompts[0] and "350 to 500 words" in cloud.prompts[0]
    with pytest.raises(ValueError, match="depth"):
        _run(vault, Fake(), depth="huge")


def test_deep_answers_get_more_room() -> None:
    ctx = Context("notes", {}, "")
    for depth, tokens in (("short", 100), ("deep", discuss.DEEP_RESPONSE_TOKENS)):
        backend = Script()
        hold_discussion(_job(["sam", "nora"]), ctx, TEAM, backend, 100, depth=depth)
        assert set(backend.tokens) == {tokens}


def test_answering_yourself_is_asked_again() -> None:
    backend = Script(You=["View.", "View.", "Sam, I agree with Nora.", "Nora, I agree.",
                          "**Nora:** Sam, no."])
    talk = hold_discussion(
        _job(["sam", "nora"]), Context("notes", {}, ""), TEAM, backend, 100, panel=True
    )
    assert talk.responses == {"sam": "Nora, I agree.", "nora": "Sam, no."}
    assert sum("A first try" in u for _, u in backend.calls) == 1


def test_possible_errors_open_the_note_and_reach_the_wrap_up(vault: Path) -> None:
    found = (
        'WHO: Sam\nCLAIM: "more loss" is louder.\nWRONG: Backwards, $\\rho$.\n'
        "RIGHT: More loss is\nquieter [P1].\nSURE: no\n\nWHO: Nora\nCLAIM: only a claim\n"
    )

    def run(reply: str) -> tuple[str, Script]:
        backend = Script(Check=reply, Pick='{"ids": ["sam-id", "nora-id"]}')
        _, _, items, queue = _run(vault, backend, redo=True, panel=True)
        queue.resolve(items[0], REJECTED)
        return items[0].text, backend

    text, backend = run(found)
    assert text.index("** Possible errors") < text.index("** Where they agree")
    assert 'Look this up: Sam said: "more loss" is louder. Backwards, $\\rho$.' in text
    assert "Instead: More loss is quieter" in text
    assert "only a claim" not in text
    assert "POSSIBLE ERRORS:\n- Look this up: Sam" in backend.calls[-1][1]
    assert "not proof" in run("**NO ERRORS**")[0]
    text, backend = run("no idea")
    assert "nothing below was checked" in " ".join(text.split())
    assert "POSSIBLE ERRORS:" not in backend.calls[-1][1]


def test_latex_does_not_break_model_json() -> None:
    from engineering_hub.vault.review import _extract_json

    got = _extract_json(r'{"agree": ["$\rho c$ \"x\" \omega\n"]}')
    assert "x" in got["agree"][0] and "\\omega" in got["agree"][0]


def test_story_talk_is_not_fact_checked() -> None:
    backend = Script()
    talk = hold_discussion(_job(["remy", "iris"]), Context("x", {}, ""), TEAM, backend, 100)
    assert talk.corrections is None and not talk.check_failed
    assert not any(s.startswith("Check") for s, _ in backend.calls)


def test_models_are_told_today_and_how_old_a_passage_is(vault: Path) -> None:
    cloud = Fake()
    _run(vault, cloud)
    assert "TODAY: 2026-12-16 Wednesday" in cloud.prompts[1]
    assert "(2026-12-15, yesterday)" in cloud.prompts[1]
    assert discuss._ago(datetime(2026, 5, 18).date(), NOW.date()).endswith("7 months ago")


def test_shipped_roles_cover_every_kind_and_new_ones_stay_out_of_the_roundtable() -> None:
    from engineering_hub.journaler.discussion_briefing import DiscussionBriefingGenerator

    people = discuss.load_discussion_personas()
    covered = {k for p in people for k in p.kinds}
    assert covered == set(discuss.KINDS) and all(p.kinds for p in people)
    folder = Path(__file__).resolve().parents[2] / "personas"
    table = DiscussionBriefingGenerator.from_personas_dir(
        personas_dir=folder, history_store=None, engine=None
    )
    ids = {p.id for p in table._personas}
    assert ids == {p.id for p in people} - {"story-partner", "product-designer",
                                             "software-engineer"}


# ------------------------------------------------------------------ one or two people first

CTX = Context("notes", {}, "")
PICK = '{"kinds": ["technical"], "ids": ["sam", "nora"]}'


def _small(second: str, names=(), worth: str = "SAY IT: yes", team=TEAM, **job):
    backend = Script(Pick=PICK, You=["Up.", second, "More."], Decide=worth,
                     Summarize='{"agree": ["x"], "unsupported": ["a deadline"]}')
    the_job = _job(names)
    for k, v in job.items():
        setattr(the_job, k, v)
    return hold_discussion(the_job, CTX, team, backend, 100), backend


def test_a_talk_starts_with_one_answer_and_one_colleague() -> None:
    talk, backend = _small("VERDICT: ADD\nSeal it first.")
    assert talk.positions == {"sam": "Up.", "nora": "Seal it first."}
    assert not talk.panel and not talk.responses and set(talk.wrap) == {"unsupported"}
    assert "Sam (Engineer) ANSWERED:\nUp." in backend.calls[2][1]


@pytest.mark.parametrize(
    ("second", "worth"),
    [("VERDICT: NOTHING", "SAY IT: yes"), ("**VERDICT: ADD**\nPadding.", "SAY IT: no")],
)
def test_the_second_person_can_stay_quiet(second: str, worth: str) -> None:
    talk, _ = _small(second, worth=worth)
    assert talk.positions == {"sam": "Up."} and [p.id for p in talk.personas] == ["sam", "nora"]
    text = discuss.render_round(_job(), talk, CTX, model="m", local=True, now=NOW)
    assert "Nora read the answer and had nothing to add." in text and "** Nora" not in text
    assert text.index("** Sam") < text.index("** Said without support")


def test_a_disagreement_brings_in_a_third_and_they_answer_each_other() -> None:
    team = [*TEAM, Persona("jo", "Jo (Standards)", "coupler standards", kinds=["technical"])]
    talk, _ = _small("VERDICT: DISAGREE\nNo, down.", worth="SAY IT: no", team=team)
    assert talk.panel and talk.joined == "Jo" and talk.positions["nora"] == "No, down."
    assert set(talk.responses) == {"sam", "nora", "jo"} and talk.wrap["agree"] == ["x"]
    text = discuss.render_round(_job(), talk, CTX, model="m", local=True, now=NOW)
    assert "Nora disagreed with Sam, so Jo joined." in text


def test_people_you_named_speak_and_nobody_joins_them() -> None:
    talk, backend = _small("VERDICT: ADD\nPoint.", names=["sam", "nora"], worth="SAY IT: no")
    assert talk.positions["nora"] == "Point."
    assert not any(s.startswith(("Pick", "Decide")) for s, _ in backend.calls)
    talk, _ = _small("VERDICT: DISAGREE\nNo.", names=["sam", "nora"])
    assert set(talk.responses) == {"sam", "nora"} and not talk.joined


def test_you_can_ask_for_the_panel_and_it_lasts(vault: Path, labels) -> None:
    (vault / "journal/2026-12-15.org").write_text(
        f":PROPERTIES:\n:ID: {DAY}\n:END:\n#+title: 2026-12-15\n* Thoughts\n"
        "@discuss Widget (panel, short): why?\n@discuss Widget (sam, nora, alex): how?\n"
        "@discuss Widget (sam): when?\n",
        encoding="utf-8",
    )
    jobs = find_requests(VaultIndex.build(vault), PEOPLE)
    assert [(j.topic, j.depth, j.panel) for j in jobs] == [
        ("Widget", "short", True), ("Widget", "", True), ("Widget", "", False),
    ]
    _, _, items, queue = _run(vault, Fake(), limit=1)
    path = _accept(queue, items[0])
    assert ":DISCUSS_SIZE: panel" in path.read_text()
    path.write_text(path.read_text() + "Because.\n", encoding="utf-8")
    cloud = Fake()
    _run(vault, cloud, limit=1)
    assert any("YOUR COWORKERS SAID" in p for p in cloud.prompts)


def test_a_reply_can_turn_to_someone_by_name(vault: Path, labels) -> None:
    _, _, items, queue = _run(vault, Fake())
    path = _accept(queue, items[0])
    assert ":DISCUSS_PERSONAS: nora-id sam-id" in path.read_text()
    path.write_text(path.read_text() + "I asked Nora before.\nSam, would you?\n", encoding="utf-8")
    job = discuss.find_replies(VaultIndex.build(vault), {}, PEOPLE)[0]
    assert job.names == ["sam-id", "nora-id"] and not job.panel
    path.write_text(path.read_text() + "(panel)\n", encoding="utf-8")
    assert discuss.find_replies(VaultIndex.build(vault), {}, PEOPLE)[0].panel


def test_flags_do_not_bury_a_short_talk() -> None:
    talk, _ = _small("VERDICT: NOTHING")
    talk.corrections = [f"claim {n}" for n in range(5)]
    text = discuss.render_round(_job(), talk, CTX, model="m", local=True, now=NOW)
    assert "possibly wrong: 5" in text and "The first 3 of 5" in text and "claim 3" not in text
    assert text.index("possibly wrong") < text.index("** Sam") < text.index("** Possible errors")
    talk.panel = True
    text = discuss.render_round(_job(), talk, CTX, model="m", local=True, now=NOW)
    assert text.index("** Possible errors") < text.index("** Sam") and "claim 4" in text


def test_a_story_is_not_held_to_the_notes() -> None:
    backend = Script()
    talk = hold_discussion(_job(["remy"]), CTX, TEAM, backend, 100)
    assert talk.wrap == {} and len(backend.calls) == 1
