"""Hub suggestions: picking hubs, checks, second opinions, privacy and accepting."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from engineering_hub.director.apply import apply_item, preview
from engineering_hub.director.jobs import Director, DirectorState, load_job_specs
from engineering_hub.director.queue import KIND_NOTE_APPEND, KIND_REPORT, ReviewQueue
from engineering_hub.vault import cloud_view
from engineering_hub.vault.cloud_view import CloudView
from engineering_hub.vault.discuss import Persona
from engineering_hub.vault.hub_suggest import (
    SuggestState,
    build_context,
    check_quotes,
    find_hubs,
    name_pattern,
    parse_proposals,
    run_suggest,
)
from engineering_hub.vault.index import VaultIndex
from engineering_hub.vault.librarian import Library
from engineering_hub.vault.store import chunk_note, passage_hash
from engineering_hub.vault.topic_hubs import read_topic_hubs

NOW = datetime(2026, 12, 20, 4, 0)
HUB, QUIET, MOOD, SEAL, DAY = (f"11111111-0000-0000-0000-00000000000{i}" for i in range(1, 6))
SECRET = "zebra"


def _note(node_id: str, title: str, body: str) -> str:
    return f":PROPERTIES:\n:ID:       {node_id}\n:END:\n#+title: {title}\n\n{body}"


HUB_TEXT = _note(HUB, "widget_testbed", "* Status\nThe rig is waiting for a gasket.\n")
FILES = {
    "CLAUDE.md": f"""## Topic hubs

| Journal name | Node | ID | Kind |
|---|---|---|---|
| Widget | widget_testbed | `{HUB}` | project |
| WDG | widget_testbed | `{HUB}` | project |
| Gizmo | gizmo | `{QUIET}` | project |
| Mood | mood | `{MOOD}` | personal |
""",
    "projects/widget.org": HUB_TEXT,
    "projects/gizmo.org": _note(QUIET, "gizmo", "* Status\nIdle.\n"),
    "projects/mood.org": _note(MOOD, "mood", "* Log\nDiary.\n"),
    "references/gaskets.org": _note(SEAL, "Gasket materials", "Silicone and cork.\n"),
    "journal/2026-12-15.org": _note(DAY, "2026-12-15", f"""* Today's Notes
** Bench
The Widget gasket arrived and the seal leaks at 200 Hz.
** Evening
The Widget made me think of the {SECRET}. Mood was low.
"""),
}
PEOPLE = [
    Persona("sam-id", "Sam (Engineer)", "measures", "plain", ["seal"]),
    Persona("nora-id", "Nora (Modeler)", "simulates", "plain", ["models"]),
]
SECTION = """TYPE: section
TITLE: Leak tests
WHY: The leak is only in the journal [P1].
TEXT: - Leak at 200 Hz [P1 "the seal leaks at 200 Hz"]
* not a heading [P1: "Widget gasket arrived"]
WHY: still part of the draft"""
GOOD = f"""{SECTION}

TYPE: link
TITLE: N2
WHERE: a gasket
WHY: There is a note on gaskets.

TYPE: outdated
TITLE: Gasket status
WHERE: waiting for a gasket
WHY: It arrived [P1].
TEXT: The gasket is here [P1 "The Widget gasket arrived"]."""


class Fake:
    def __init__(self, sam: str = GOOD, nora: str = "NOTHING", verdict: str = "S1: agree - yes"):
        self.says = {"Sam": sam, "Nora": nora}
        self.verdict, self.prompts = verdict, []

    def complete(self, system: str, user: str, max_tokens: int) -> str:
        self.prompts.append(system + user)
        if "PROPOSALS:" in user:
            return self.verdict
        return next(v for k, v in self.says.items() if f"You are {k}" in system)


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


def _run(vault: Path, fake: Fake | None, **kw):
    log: list[str] = []
    state = vault.parent / "state"
    r = run_suggest(
        vault, state_dir=state, out_dir=vault.parent / "out", personas=PEOPLE, now=NOW,
        backend_factory=(lambda: fake) if fake else None, out=log.append, **{"limit": 5, **kw},
    )
    queue = ReviewQueue.for_state_dir(state)
    return r, log, [queue.add(i) for i in r.items], queue


def test_report_and_section_reach_the_queue_and_the_note_is_untouched(vault: Path) -> None:
    fake = Fake()
    _, log, items, _ = _run(vault, fake)
    assert [i.kind for i in items] == [KIND_REPORT, KIND_NOTE_APPEND]
    report = Path(items[0].target).read_text(encoding="utf-8")
    assert "* Missing links\n** Gasket materials" in report and f"[[id:{SEAL}]" in report
    assert "* Looks out of date" in report and "Nora agrees: yes" in report
    assert (vault / "projects/widget.org").read_text(encoding="utf-8") == HUB_TEXT
    assert "ALREADY PROPOSED" not in fake.prompts[0]
    assert "- section: Leak tests" in fake.prompts[1]  # so the next person adds something else
    assert log == ["widget_testbed: 3 suggestion(s) from Sam, Nora"]  # gizmo has no news


def test_accepted_sections_share_one_heading_agents_do_not_read(vault: Path) -> None:
    nora = SECTION.replace("Leak tests", "Seal model")
    _, _, items, _ = _run(vault, Fake(nora=nora, verdict="S1: agree - a\nS4: agree - b"))
    sections = [i for i in items if i.kind == KIND_NOTE_APPEND]
    assert len(sections) == 2 and "under '* Agent suggestions'" in preview(sections[0])
    for item in sections:
        ok, msg = apply_item(item)
        assert ok, msg
    text = (vault / "projects/widget.org").read_text(encoding="utf-8")
    assert text.startswith(HUB_TEXT.rstrip("\n"))
    assert text.count("* Agent suggestions") == 1
    assert "\n** Leak tests" in text and "\n** Seal model" in text
    assert "\n* not a heading" not in text and f"[[id:{DAY}][P1]]" in text
    hub = VaultIndex.build(vault).notes["projects/widget.org"]
    assert [c.heading for c in chunk_note(hub)] == ["Status"]


def test_private_text_and_personal_hubs_are_never_sent(vault: Path) -> None:
    fake = Fake()
    _run(vault, fake)
    hidden = (SECRET, "Diary", "] mood")
    assert fake.prompts and not any(h in p for p in fake.prompts for h in hidden)


def test_cleared_passages_only_even_for_a_local_model(vault: Path, monkeypatch) -> None:
    monkeypatch.setattr(cloud_view, "provider_is_local", lambda s: True)
    fake = Fake()
    _run(vault, fake)
    assert fake.prompts and not any(SECRET in p for p in fake.prompts)


@pytest.mark.parametrize(
    "block, why",
    [
        (SECTION.replace("leaks at", "sings at").replace("arrived", "left"), "no point has"),
        (SECTION.replace("Leak tests", "Status"), "the hub has that section"),
        ("TYPE: link\nTITLE: N77\nWHERE: a gasket\nWHY: x", "links to an unknown note"),
        ("TYPE: link\nTITLE: N1\nWHERE: a turbine\nWHY: x", "not in the hub"),
        ("TYPE: rewrite\nTITLE: All\nWHY: x", "unknown type"),
        ("I would add more detail.", "could not be read"),
    ],
)
def test_proposals_that_do_not_match_the_notes_are_dropped(vault: Path, block, why) -> None:
    _, log, items, _ = _run(vault, Fake(sam=block))
    assert not items and why in log[0]


def test_a_doubted_section_is_only_in_the_report(vault: Path) -> None:
    _, _, items, _ = _run(vault, Fake(sam=SECTION, verdict="**S1**: doubt - one reading only"))
    assert [i.kind for i in items] == [KIND_REPORT]
    assert "Nora has doubts: one reading only" in items[0].text


def test_looks_again_only_at_news_and_does_not_repeat_itself(vault: Path) -> None:
    _, _, items, queue = _run(vault, Fake())
    assert "No hub has new" in _run(vault, Fake())[1][0]
    (vault / "journal/2026-12-16.org").write_text(
        _note("11111111-0000-0000-0000-000000000009", "2026-12-16",
              "* Today's Notes\nWidget seal replaced.\n"), encoding="utf-8")
    assert "waiting" in _run(vault, Fake())[1][0]
    for i in items:
        queue.resolve(i, "rejected")
    fake = Fake()
    _, log, again, _ = _run(vault, fake)
    assert not again and "suggested before" in log[0]
    assert "ALREADY SUGGESTED" in fake.prompts[0]


def test_failure_is_retried_and_dry_run_calls_nothing(vault: Path) -> None:
    r, log, _, _ = _run(vault, Fake(sam=""))
    assert r.failed == 1 and "try again" in log[0]
    r, log, items, _ = _run(vault, None, dry_run=True, hub="wdg")
    assert not items and not r.failed and "Would look at widget_testbed" in log[0]


def test_parsing_keeps_labels_inside_a_draft() -> None:
    blocks = parse_proposals(GOOD)
    assert [b["TYPE"] for b in blocks] == ["section", "link", "outdated"]
    assert blocks[0]["TEXT"].endswith("WHY: still part of the draft")


NOTES = {"P1": "The seal leaks at 200 Hz, he said [twice].", "P2": "Cork swells when it is wet."}


@pytest.mark.parametrize(
    "point, want",
    [
        ('- Leaks [P1 "seal leaks at 200 hz"]', "- Leaks [P1]"),
        ('- Leaks [P1: “The seal leaks at 200 Hz”]', "- Leaks [P1]"),
        ('- Leaks [P1 "he said [twice]"]', "- Leaks [P1]"),
        ('- Swells [P1 "Cork swells when it is wet"]', "- Swells [P2]"),  # wrong label
        ('- Leaks [P1 "The seal leaks ... he said"]', "- Leaks [P1]"),
        ("- Wraps\n  over lines [P2 \"Cork swells when\"]", "- Wraps over lines [P2]"),
        ('- Invented [P1 "the seal leaks at 300 Hz"]', ""),
        ('- Too short [P1 "seal leaks"]', ""),
        ("- No quote [P1]", ""),
        ('- One of two [P1 "seal leaks at 200"] [P2 "cork is always dry"]', ""),
    ],
)
def test_a_point_stays_only_with_words_that_are_in_the_notes(point: str, want: str) -> None:
    assert check_quotes(point, NOTES) == (want, 0 if want else 1)


def test_removed_points_are_counted_in_the_report(vault: Path) -> None:
    _, _, items, _ = _run(vault, Fake(sam=SECTION.replace("leaks at", "sings at")))
    assert "1 point(s) left out" in items[0].text
    assert "Leak at 200 Hz" not in items[0].text and "not a heading" in items[0].text


def test_director_runs_it(vault: Path, tmp_path: Path) -> None:
    spec = {"name": "hub-suggest", "every": "weekly", "weekday": "sun", "at": "04:00"}
    queue = ReviewQueue.for_state_dir(tmp_path / "state")
    log: list[str] = []
    director = Director(
        specs=load_job_specs([spec]), queue=queue, state=DirectorState(tmp_path / "s.json"),
        roam_dir=vault, output_dir=tmp_path / "out", state_dir=tmp_path / "state",
        backend_factory=lambda: None,
    )
    assert director.run(NOW, dry_run=True, out=log.append) == 0
    assert "Would look at widget_testbed" in log[0]


def test_a_one_word_name_needs_its_capital() -> None:
    rx = name_pattern(["Beacon", "AlertBox", "site visit"])
    hits = ["The Beacon works", "alertbox noise", "Site Visit on Monday"]
    assert all(rx.search(t) for t in hits)
    assert not rx.search("a beacon on the roof") and not rx.search("Beacons")


def test_only_passages_about_the_hub_reach_the_prompt(tmp_path: Path) -> None:
    about = "gasket seal leak pressure chamber adhesive silicone"
    for rel, text in {
        "CLAUDE.md": FILES["CLAUDE.md"],
        "projects/widget.org": _note(HUB, "widget_testbed", f"* Status\nThe {about}.\n"),
        "projects/gizmo.org": _note(QUIET, "gizmo", f"* Status\nIts {about} too.\n"),
        "references/gaskets.org": _note(SEAL, "Gaskets", f"Any {about}.\n"),
        "references/other.org": _note(MOOD, "Tests", f"The Gizmo {about}.\n"),
        "journal/2026-12-15.org": _note(DAY, "2026-12-15", "* Today\n** widget\nIt moved.\n"
                                        "** Shop\nA widget is any small part.\n"
                                        "** Bench\nThe Widget and the Gizmo share a rig.\n"),
        "journal/2025-01-05.org": _note(
            "old-1", "2025-01-05", f"* Today\nWidget, Gizmo: {about}.\n"
        ),
        **{f"references/fill{i}.org": _note(f"fill-{i}", f"Fill {i}", f"Word{i} filler.\n")
           for i in range(90)},
    }.items():
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text(text, encoding="utf-8")
    index, table = VaultIndex.build(tmp_path), read_topic_hubs(tmp_path)
    lib = Library(index)
    hubs = find_hubs(index, table, lib, SuggestState(tmp_path / "none"), NOW.date())
    hub = next(h for h in hubs if h.title == "widget_testbed")
    assert {p.heading for p in hub.passages} == {"Today › widget", "Today › Bench"}
    ctx = build_context(index, hub, lib, [], NOW.date(), 4_000)
    assert {p.path for p in ctx.passages.values()} == {
        "journal/2026-12-15.org", "references/gaskets.org",
        "journal/2025-01-05.org",  # too old to be news, but it names the hub
    }
    # A note of another project can still be linked to.
    assert "gizmo" in {n.display_title for n in ctx.targets.values()}


def test_a_long_hub_shows_the_parts_near_the_passages_under_their_own_headings(
    tmp_path: Path,
) -> None:
    filler = "".join(f"* Part {i}\n{f'word{i} ' * 60}\n" for i in range(40))
    for rel, text in {
        "CLAUDE.md": FILES["CLAUDE.md"],
        "projects/widget.org": _note(HUB, "widget_testbed", f"{filler}* Seals\n** Leak log\n"
                                     "The gasket leak was 3 dB.\n"),
        "journal/2026-12-15.org": FILES["journal/2026-12-15.org"],
    }.items():
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text(text, encoding="utf-8")
    index, table = VaultIndex.build(tmp_path), read_topic_hubs(tmp_path)
    lib = Library(index)
    hubs = find_hubs(index, table, lib, SuggestState(tmp_path / "none"), NOW.date())
    hub = next(h for h in hubs if h.title == "widget_testbed")
    text = build_context(index, hub, lib, [], NOW.date(), 1_000).text
    # The last part of the note is the one the journal is about.
    assert "* Seals\n** Leak log\nThe gasket leak was 3 dB." in text
    assert "word3 word3" not in text and "- Part 3\n" in text  # still in the outline
    assert "of its 41 parts" in text
    whole = build_context(index, hub, lib, [], NOW.date(), 40_000).text
    assert "word3 word3" in whole and "A long note" not in whole


def test_labels_in_title_case_are_read() -> None:
    assert parse_proposals("TYPE: section\nTitle: A\nWhy: b\nText:\n- one\nWhy: two") == [
        {"TYPE": "section", "TITLE": "A", "WHY": "b", "TEXT": "- one\nWhy: two"}
    ]


def test_a_type_without_its_label_is_read_and_a_word_in_the_draft_is_not() -> None:
    raw = "section\nTITLE: A\nWHY: b\nTEXT:\n- one\n\n**idea**\nTITLE: C\nTEXT:\nsection\ntwo"
    assert parse_proposals(raw) == [
        {"TYPE": "section", "TITLE": "A", "WHY": "b", "TEXT": "- one"},
        {"TYPE": "idea", "TITLE": "C", "TEXT": "section\ntwo"},
    ]
