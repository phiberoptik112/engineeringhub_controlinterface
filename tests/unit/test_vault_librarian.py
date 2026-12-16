"""Tests for the librarian: topics from new journal days, back-references, briefs."""

from __future__ import annotations

import json
from datetime import date, datetime
from pathlib import Path

import pytest

from engineering_hub.vault.commands import run_librarian
from engineering_hub.vault.index import VaultIndex
from engineering_hub.vault.librarian import (
    Library,
    adhoc_topic,
    build_brief_context,
    build_passages,
    extract_topics,
    heuristic_brief,
    load_briefed,
    note_day,
    parse_brief_response,
    render_brief_message,
    render_digest,
)

TODAY = date(2026, 12, 16)
LVT_ID = "lvt-0001"
PM_ID = "pm-0002"
OLD_ID = "old-0003"

VAULT: dict[str, str] = {
    "projects/lvt.org": f""":PROPERTIES:
:ID:       {LVT_ID}
:ROAM_ALIASES: "LVT"
:END:
#+title: LVT Alert System
#+filetags: :project:lvt:
#+created: [2026-03-06 Fri 10:00]

* Scope
Directivity of the horn and louver candidates for the alert speaker.
* Decisions
We decided to mesh the louver in gmsh before running the BEM solve.
""",
    "projects/unrelated.org": """:PROPERTIES:
:ID:       unrel-0004
:END:
#+title: Sourdough

* Starter
Flour, water, patience. Feed the starter daily.
""",
    "projects/20260901-interview_postmortem.org": f""":PROPERTIES:
:ID:       {PM_ID}
:POSTMORTEM_KIND: interview
:END:
#+title: Post-mortem: DSP interview
#+filetags: :postmortem:

* What happened
They asked about room acoustics and measurement rigs.
* What to improve
I prepped DSP filter design for days but they asked almost nothing about it.
* Next time
- [ ] Prep measurement stories first, DSP second.
""",
    "journal/2026-08-14.org": f""":PROPERTIES:
:ID:       {OLD_ID}
:END:
#+title: Journal Entry 2026-08-14

* Today's Notes
** Resonance
Heads down in the Depot report. Got wrapped up in FGI guidelines, good detail there.
** Kidprooflapelmic
Still need to invoice. Next time invoice the same day the work ships.
* Morning Briefing
FGI FGI FGI agent text that must never be cited.
""",
    "journal/2026-12-15.org": f"""#+title: Journal Entry 2026-12-15

* Today's Notes
** LVT
Louver mesh is still too coarse for the BEM run, see [[id:{LVT_ID}][LVT Alert System]].
** Resonance
Second BOD this week. Brush up on FGI guidelines for medical facilities.
* Thoughts
Interview prep again: how much DSP should I study this time?
* Overnight Agent Tasks
** LVT agent summary
Agent text about LVT louver meshing that is not a topic.
* **Daily Summary:** louver louver louver
""",
    "journal/2026-12-16.org": """#+title: Journal Entry 2026-12-16

* Today's Notes
** LVT
Rerun the louver mesh tonight.
** Empty
* Tasks
""",
    "journal/2026-12-20.org": """#+title: Journal Entry 2026-12-20

* Today's Notes
** Resonance
A future day that a brief for an earlier window must not cite: FGI guidelines.
""",
}


def make(root: Path) -> Path:
    for rel, text in VAULT.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return root


@pytest.fixture()
def vault(tmp_path: Path) -> Path:
    return make(tmp_path / "roam")


@pytest.fixture()
def index(vault: Path) -> VaultIndex:
    return VaultIndex.build(vault)


class FakeBackend:
    def __init__(self, reply) -> None:
        self.reply = reply
        self.calls: list[str] = []

    def complete(self, system: str, user_message: str, max_tokens: int) -> str:
        self.calls.append(user_message)
        return self.reply(user_message) if callable(self.reply) else self.reply


# --------------------------------------------------------------------------- topics


def test_topics_from_window_skip_agent_sections_and_merge_days(index: VaultIndex) -> None:
    topics = extract_topics(index, since=date(2026, 12, 15), until=TODAY)
    by_key = {t.key: t for t in topics}
    assert set(by_key) == {"lvt", "resonance", "2026-12-15:thoughts"}
    lvt = by_key["lvt"]
    assert lvt.days == [date(2026, 12, 15), TODAY]
    assert "Rerun the louver mesh" in lvt.text and "too coarse" in lvt.text
    assert "Agent text" not in lvt.text  # Overnight Agent Tasks is skipped
    assert lvt.linked_paths == ["projects/lvt.org"]
    assert by_key["2026-12-15:thoughts"].title == "Thoughts (Dec 15)"
    assert by_key["2026-12-15:thoughts"].query_title == ""
    # Newest topics first.
    assert topics[0].key == "lvt"


def test_topic_fingerprint_changes_with_text(index: VaultIndex) -> None:
    [a] = [t for t in extract_topics(index, since=TODAY, until=TODAY) if t.key == "lvt"]
    [b] = [
        t for t in extract_topics(index, since=date(2026, 12, 15), until=TODAY) if t.key == "lvt"
    ]
    assert a.fingerprint() != b.fingerprint()


def test_note_day_sources(index: VaultIndex) -> None:
    assert note_day(index.notes["journal/2026-08-14.org"]) == date(2026, 8, 14)
    assert note_day(index.notes["projects/lvt.org"]) == date(2026, 3, 6)
    assert note_day(index.notes["projects/20260901-interview_postmortem.org"]) == date(2026, 9, 1)
    assert note_day(index.notes["projects/unrelated.org"]) is None


# --------------------------------------------------------------------------- passages


def test_passages_flag_lessons_and_decisions_and_skip_agent_text(index: VaultIndex) -> None:
    passages = build_passages(index)
    assert not any("must never be cited" in p.text for p in passages)
    improve = next(p for p in passages if p.heading == "What to improve")
    assert improve.lesson  # post-mortem lesson section
    decided = next(p for p in passages if p.heading == "Decisions")
    assert decided.decision and decided.node_id == LVT_ID
    invoice = next(p for p in passages if p.heading.endswith("Kidprooflapelmic"))
    assert invoice.lesson  # "Next time" in prose


def test_search_finds_the_past_and_leaves_out_window_and_future(index: VaultIndex) -> None:
    lib = Library(index)
    topics = {t.key: t for t in extract_topics(index, since=date(2026, 12, 15), until=TODAY)}
    hits = lib.search(
        topics["resonance"],
        exclude_paths=topics["resonance"].source_paths,
        before=date(2026, 12, 15),
        min_score=1.0,
    )
    paths = [h.passage.path for h in hits]
    assert "journal/2026-08-14.org" in paths
    assert "journal/2026-12-20.org" not in paths  # after the window
    assert all("Morning Briefing" not in h.passage.heading for h in hits)
    assert [h.label for h in hits] == [f"P{i}" for i in range(1, len(hits) + 1)]
    old = next(h for h in hits if h.passage.path == "journal/2026-08-14.org")
    assert old.reasons[0] == 'names "Resonance"'

    lvt_hits = lib.search(
        topics["lvt"],
        exclude_paths=topics["lvt"].source_paths,
        before=date(2026, 12, 15),
        min_score=1.0,
    )
    lvt = [h for h in lvt_hits if h.passage.path == "projects/lvt.org"]
    assert lvt and len(lvt) <= 2  # per-note cap
    assert "you linked this note" in lvt[0].reasons
    assert not any(h.passage.path == "projects/unrelated.org" for h in lvt_hits)
    # Oldest first.
    days = [h.passage.day or date.min for h in lvt_hits]
    assert days == sorted(days)


def test_adhoc_topic_searches_everything(index: VaultIndex) -> None:
    lib = Library(index)
    hits = lib.search(adhoc_topic("DSP interview prep"), min_score=1.0)
    assert any(h.passage.path == "projects/20260901-interview_postmortem.org" for h in hits)


# --------------------------------------------------------------------------- briefs


def _ctx(index: VaultIndex, key: str = "lvt", max_tokens: int = 8_000):
    lib = Library(index)
    topic = next(
        t for t in extract_topics(index, since=date(2026, 12, 15), until=TODAY) if t.key == key
    )
    hits = lib.search(
        topic, exclude_paths=topic.source_paths, before=date(2026, 12, 15), min_score=1.0
    )
    return build_brief_context(topic, hits, max_tokens=max_tokens)


def test_context_fits_budget_and_message_lists_passages(index: VaultIndex) -> None:
    ctx = _ctx(index)
    msg = render_brief_message(ctx)
    assert msg.startswith("TOPIC: LVT")
    assert "[P1]" in msg and "2026-03-06" in msg
    assert ctx.approx_tokens < 8_000
    tight = _ctx(index, max_tokens=900)
    assert len(tight.hits) <= len(ctx.hits)


def test_parse_brief_validates_labels_and_quotes(index: VaultIndex) -> None:
    ctx = _ctx(index)
    label = next(h.label for h in ctx.hits if h.passage.heading == "Decisions")
    raw = "<think>hmm</think>" + json.dumps(
        {
            "summary": "You chose gmsh for the louver mesh in March.",
            "references": [
                {"passage": label, "why": "the meshing decision"},
                {"passage": "P99", "why": "made up"},
            ],
            "decisions": [
                {
                    "passage": label,
                    "decision": "Mesh in gmsh first",
                    "quote": "mesh the louver in gmsh",
                },
                {
                    "passage": label,
                    "decision": "Invented",
                    "quote": "words that are not in the passage",
                },
            ],
            "lessons": [{"passage": "P42", "lesson": "x", "quote": "y y y y y y y y"}],
            "suggestions": ["Reuse the gmsh settings", "", 3],
            "questions": ["Is the coarse mesh the old gmsh setting?"],
        }
    )
    brief = parse_brief_response(raw, ctx)
    assert brief.parsed and brief.summary.startswith("You chose gmsh")
    assert [c.label for c in brief.references] == [label]
    assert [c.text for c in brief.decisions] == ["Mesh in gmsh first"]
    assert brief.lessons == []
    assert brief.suggestions == ["Reuse the gmsh settings"]
    assert brief.dropped == 3


def test_unparseable_brief_keeps_passages(index: VaultIndex) -> None:
    ctx = _ctx(index)
    brief = parse_brief_response("I cannot answer in JSON, sorry.", ctx)
    assert not brief.parsed
    assert len(brief.references) == len(ctx.hits)


def test_heuristic_brief_quotes_flagged_lines(index: VaultIndex) -> None:
    brief = heuristic_brief(_ctx(index))
    assert any("decided" in c.quote for c in brief.decisions)
    assert "older passage" in brief.summary
    digest = render_digest([brief], datetime(2026, 12, 16, 6, 30))
    assert digest.startswith("# Librarian 2026-12-16") and "**LVT**" in digest


# --------------------------------------------------------------------------- command


def _snapshot(root: Path) -> dict[Path, str]:
    return {p: p.read_text() for p in root.rglob("*.org")}


def test_run_writes_briefs_digest_and_skips_unchanged_topics(tmp_path: Path, vault: Path) -> None:
    before = _snapshot(vault)
    backend = FakeBackend(
        lambda msg: json.dumps(
            {
                "summary": "From the older notes.",
                "references": [{"passage": "P1", "why": "it matters"}],
            }
        )
    )
    out_dir, state = tmp_path / "out", tmp_path / "state"
    lines: list[str] = []
    code = run_librarian(
        vault,
        out_dir=out_dir,
        backend_factory=lambda: backend,
        today=TODAY,
        min_score=1.0,
        digest_dir=state,
        out=lines.append,
    )
    assert code == 0, lines
    assert _snapshot(vault) == before  # notes untouched
    [org] = list(out_dir.glob("librarian-*.org"))
    data = json.loads(org.with_suffix(".json").read_text())
    keys = [b["topic"]["key"] for b in data["briefs"]]
    assert set(keys) == {"lvt", "resonance", "2026-12-15:thoughts"}
    assert len(backend.calls) == sum(1 for b in data["briefs"] if b["passages"])
    assert "From the older notes." in org.read_text()
    assert "[[id:" in org.read_text()
    assert set(load_briefed(out_dir)) == set(keys)
    digest = (state / "librarian" / "2026-12-16.md").read_text()
    assert "From the older notes." in digest

    lines.clear()
    assert (
        run_librarian(
            vault,
            out_dir=out_dir,
            backend_factory=lambda: backend,
            today=TODAY,
            min_score=1.0,
            out=lines.append,
        )
        == 0
    )
    assert lines[0].startswith("No new topics")


def test_run_dry_run_and_no_llm(tmp_path: Path, vault: Path) -> None:
    out_dir = tmp_path / "out"
    prompt = tmp_path / "prompt.txt"
    lines: list[str] = []
    assert (
        run_librarian(
            vault,
            out_dir=out_dir,
            backend_factory=None,
            today=TODAY,
            dry_run=True,
            prompt_out=prompt,
            min_score=1.0,
            limit=1,
            out=lines.append,
        )
        == 0
    )
    assert not out_dir.exists()
    assert prompt.read_text().startswith("SYSTEM:")
    # Without a backend and without --no-llm it refuses; with it, keyword briefs.
    assert (
        run_librarian(vault, out_dir=out_dir, backend_factory=None, today=TODAY, out=lines.append)
        == 1
    )
    assert (
        run_librarian(
            vault,
            out_dir=out_dir,
            backend_factory=None,
            today=TODAY,
            use_model=False,
            min_score=1.0,
            out=lines.append,
        )
        == 0
    )
    assert list(out_dir.glob("librarian-*.org"))


def test_run_adhoc_topic_does_not_touch_briefed(tmp_path: Path, vault: Path) -> None:
    out_dir = tmp_path / "out"
    assert (
        run_librarian(
            vault,
            out_dir=out_dir,
            backend_factory=None,
            topics=["DSP interview prep"],
            use_model=False,
            min_score=1.0,
            out=lambda s: None,
        )
        == 0
    )
    assert load_briefed(out_dir) == {}
    text = next(out_dir.glob("librarian-*.org")).read_text()
    assert "Post-mortem: DSP interview" in text


def test_model_failure_keeps_earlier_briefs(tmp_path: Path, vault: Path) -> None:
    calls = {"n": 0}

    class Flaky:
        def complete(self, system, user_message, max_tokens):
            calls["n"] += 1
            if calls["n"] > 1:
                raise RuntimeError("ollama went away")
            return json.dumps({"summary": "first"})

    lines: list[str] = []
    code = run_librarian(
        vault,
        out_dir=tmp_path / "out",
        backend_factory=Flaky,
        today=TODAY,
        min_score=1.0,
        out=lines.append,
    )
    assert code == 1
    assert any("model call failed" in ln for ln in lines)
    data = json.loads(next((tmp_path / "out").glob("librarian-*.json")).read_text())
    assert len(data["briefs"]) == 1


def test_bad_dates_rejected(tmp_path: Path, vault: Path) -> None:
    lines: list[str] = []
    assert (
        run_librarian(vault, out_dir=tmp_path, backend_factory=None, since="soon", out=lines.append)
        == 1
    )
    assert (
        run_librarian(
            vault,
            out_dir=tmp_path,
            backend_factory=None,
            since="2026-12-20",
            until="2026-12-01",
            out=lines.append,
        )
        == 1
    )


# --------------------------------------------------------------------------- director job


def test_director_job_queues_one_report_per_topic(tmp_path: Path, vault: Path) -> None:
    from engineering_hub.director.jobs import (
        DEFAULT_JOBS,
        RUNNERS,
        DirectorState,
        JobContext,
        JobSpec,
    )
    from engineering_hub.director.queue import KIND_REPORT

    assert any(j["job"] == "librarian" for j in DEFAULT_JOBS)
    spec = JobSpec.from_dict({"name": "librarian", "job": "librarian", "min_score": 1.0})
    assert spec.uses_llm
    assert not JobSpec.from_dict({"name": "l", "job": "librarian", "use_model": False}).uses_llm
    backend = FakeBackend(json.dumps({"summary": "Older notes say gmsh."}))
    ctx = JobContext(
        roam_dir=vault,
        output_dir=tmp_path / "outputs",
        state_dir=tmp_path / "state",
        director_state=DirectorState(tmp_path / "state" / "director.json"),
        now=datetime(2026, 12, 16, 6, 30),
        backend_factory=lambda: backend,
        model_label="fake",
    )
    result = RUNNERS["librarian"](spec, ctx)
    assert result.ok, result.summary
    assert result.reports and all(r.kind == KIND_REPORT for r in result.reports)
    assert all(r.title.startswith("Librarian: ") for r in result.reports)
    assert any("Older notes say gmsh." in r.text for r in result.reports)
    assert (tmp_path / "state" / "librarian" / "2026-12-16.md").exists()
    # Nothing new the next morning: no reports.
    again = RUNNERS["librarian"](spec, ctx)
    assert again.ok and again.reports == []


def test_journaler_reads_todays_digest(tmp_path: Path) -> None:
    from engineering_hub.journaler.context import JournalContext

    jc = object.__new__(JournalContext)
    jc.state_dir = tmp_path
    assert jc._load_librarian_digest() == ""
    folder = tmp_path / "librarian"
    folder.mkdir()
    (folder / f"{date.today().isoformat()}.md").write_text(
        "# Librarian 2026-12-16\n\n- **LVT**: you chose gmsh in March.\n", encoding="utf-8"
    )
    text = jc._load_librarian_digest()
    assert text.startswith("- **LVT**") and "# Librarian" not in text
