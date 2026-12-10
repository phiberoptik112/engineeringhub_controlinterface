"""Tests for post-mortem notes, journal drafting and the cross-event patterns pass."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pytest

from engineering_hub.vault.commands import (
    run_postmortem_draft,
    run_postmortem_list,
    run_postmortem_new,
    run_postmortem_patterns,
)
from engineering_hub.vault.index import VaultIndex
from engineering_hub.vault.postmortem import (
    build_draft_context,
    build_patterns_context,
    collect_postmortems,
    heading_word_counts,
    journal_excerpts,
    parse_draft_response,
    parse_patterns_response,
    parse_postmortem,
    pending_postmortems,
    quote_in_text,
    render_draft_note,
    render_patterns_message,
    render_postmortem_note,
)
from engineering_hub.vault.index import parse_org_file


class FakeBackend:
    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.calls: list[tuple[str, str, int]] = []

    def complete(self, system: str, user_message: str, max_tokens: int) -> str:
        self.calls.append((system, user_message, max_tokens))
        return self.reply


PM_A_ID = "pm-aaaa"
PM_B_ID = "pm-bbbb"
J1_ID = "j-1111"
J2_ID = "j-2222"
PREP_ID = "prep-3333"

FILES: dict[str, str] = {
    "postmortems/20251113-postmortem-panel.org": f""":PROPERTIES:
:ID:       {PM_A_ID}
:POSTMORTEM_KIND: presentation
:EVENT_DATE: 2025-11-13
:ORG:      Acme
:KEYWORDS: panel, Wei
:FELT:     4
:OUTCOME:  negative
:END:
#+title: Post-mortem: Acme panel
#+filetags: :postmortem:presentation:

* What went well
The intro landed in under two minutes.
* What to improve
I felt frazzled on some basics when the questions went deep.
* Prep vs. reality
/What you prepped that never came up, and what came up that you hadn't prepped./
Prepped the talk, not the follow-up basics.
* Next time
- [ ] Review fundamentals the day before
- [x] Record the audio
""",
    "postmortems/20251218-postmortem-loop.org": f""":PROPERTIES:
:ID:       {PM_B_ID}
:POSTMORTEM_KIND: interview
:EVENT_DATE: 2025-12-18
:ORG:      Sesame
:KEYWORDS: Jesse
:FELT:     4
:OUTCOME:  negative
:END:
#+title: Post-mortem: Sesame loop
#+filetags: :postmortem:interview:

* What went well
The EE round went well overall.
* What to improve
Did not remember the characteristics of a biquad.
* Impressions
/Gut read, energy, mood, how it felt walking out./
* Next time
- [ ]
""",
    "journal/2025/2025-12-18.org": f""":PROPERTIES:
:ID:       {J1_ID}
:END:
#+title: Journal Entry 2025-12-18

here we go! EE with Matt for Sesame - that went well i think.
on to firmware next.
* Overnight Agent Tasks
Sesame agent noise that should be skipped.
""",
    "journal/2025/2025-12-19.org": f""":PROPERTIES:
:ID:       {J2_ID}
:END:
#+title: Journal Entry 2025-12-19

Jesse in 30. pretty good interview with jesse.
Unrelated line about the garden.
""",
    "journal/2025/2025-12-30.org": """#+title: Journal Entry 2025-12-30

nothing relevant here.
""",
    "projects/prep.org": f""":PROPERTIES:
:ID:       {PREP_ID}
:END:
#+title: Sesame prep

* DSP
one two three four five six seven eight nine ten
* PD
one two
""",
}


def make_vault(root: Path) -> Path:
    for rel, text in FILES.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    return root


def _snapshot(root: Path) -> dict[str, str]:
    return {str(p): p.read_text() for p in sorted(root.rglob("*")) if p.is_file()}


@pytest.fixture
def vault(tmp_path):
    return make_vault(tmp_path / "roam")


@pytest.fixture
def index(vault):
    return VaultIndex.build(vault)


# --------------------------------------------------------------------------- template


def test_template_round_trips(tmp_path):
    text = render_postmortem_note(
        "Sesame call with Jesse",
        kind="interview",
        event_date=date(2026, 12, 11),
        org="Sesame",
        keywords=["Jesse", "PD"],
        links=[("abc", "Journal 2026-12-11")],
        node_id="fixed-id",
    )
    assert ":ID:       fixed-id" in text
    assert ":EVENT_DATE: 2026-12-11" in text
    assert "#+filetags: :postmortem:interview:" in text
    assert "* Prep vs. reality" in text
    assert "[[id:abc][Journal 2026-12-11]]" in text
    # No markdown-style "# " lines that vault health would flag.
    assert not any(line.startswith("# ") for line in text.splitlines())

    path = tmp_path / "pm.org"
    path.write_text(text)
    pm = parse_postmortem(parse_org_file(path, "postmortems/pm.org"))
    assert pm.kind == "interview" and pm.org == "Sesame"
    assert pm.keywords == ["Jesse", "PD"]
    assert pm.sections == {}  # prompts and empty checkboxes are not content
    assert pm.outcome == "pending"


def test_quick_template_has_fewer_sections():
    text = render_postmortem_note("x", kind="report", event_date=date(2026, 1, 1), quick=True)
    assert "* What happened" in text and "* Impressions" in text
    assert "* Prep\n" not in text and "* Context" not in text


def test_bad_kind_rejected():
    with pytest.raises(ValueError):
        render_postmortem_note("x", kind="party", event_date=date(2026, 1, 1))


def test_parse_postmortem_sections_and_actions(index):
    pm = parse_postmortem(index.find("Post-mortem: Acme panel"))
    assert pm.felt == 4 and pm.outcome == "negative"
    assert pm.sections["Prep vs. reality"] == "Prepped the talk, not the follow-up basics."
    assert pm.open_actions == ["Review fundamentals the day before"]
    assert pm.done_actions == ["Record the audio"]


def test_collect_and_pending(index):
    pms = collect_postmortems(index)
    assert [p.title for p in pms] == ["Acme panel", "Sesame loop"]
    assert [p.title for p in collect_postmortems(index, kind="interview")] == ["Sesame loop"]
    assert [p.title for p in collect_postmortems(index, limit=1)] == ["Sesame loop"]

    blank = render_postmortem_note("Blank", kind="other", event_date=date(2026, 12, 1))
    future = render_postmortem_note("Later", kind="other", event_date=date(2027, 1, 1))
    root = index.root
    (root / "postmortems" / "blank.org").write_text(blank)
    (root / "postmortems" / "later.org").write_text(future)
    pms = collect_postmortems(VaultIndex.build(root), limit=0)
    due = pending_postmortems(pms, date(2026, 12, 10))
    assert [(p.title, r.split(" (")[0]) for p, r in due] == [("Blank", "not written up yet")]


# --------------------------------------------------------------------------- journals


def test_journal_excerpts_match_terms_and_skip_agent_sections(index):
    ex = journal_excerpts(index, date(2025, 12, 1), date(2025, 12, 31), ["Sesame", "jesse"])
    assert [e.day.isoformat() for e in ex] == ["2025-12-18", "2025-12-19"]
    assert "agent noise" not in ex[0].text
    assert "that went well" in ex[0].text
    whole = journal_excerpts(index, date(2025, 12, 30), date(2025, 12, 30), [])
    assert whole[0].text == "nothing relevant here."


def test_quote_in_text():
    text = "Jesse in 30. pretty   good interview with jesse.\nNext line"
    assert quote_in_text("pretty good interview", text)
    assert quote_in_text("Jesse in 30... good interview", text)
    assert not quote_in_text("great interview", text)
    assert not quote_in_text("good", text)  # too short to count


# --------------------------------------------------------------------------- draft


def test_draft_context_and_parse(index):
    ctx = build_draft_context(
        index,
        title="Sesame loop",
        kind="interview",
        event_date=date(2025, 12, 18),
        start=date(2025, 12, 1),
        end=date(2025, 12, 31),
        terms=["Sesame", "Jesse"],
        prep_notes=[index.find("Sesame prep")],
    )
    from engineering_hub.vault.postmortem import render_draft_message

    msg = render_draft_message(ctx)
    assert "- DSP: 10 words (83%)" in msg
    assert "pretty good interview with jesse" in msg
    assert ctx.approx_tokens < 12_000

    reply = json.dumps(
        {
            "sections": {
                "What went well": 'EE round: "that went well i think" (2025-12-18)',
                "What to improve": 'Said "I nailed the biquad" (2025-12-18)',
                "Made up section": "dropped",
            },
            "felt_hint": 4,
            "outcome_hint": "negative",
            "open_questions": ["What did PD ask?"],
        }
    )
    result = parse_draft_response(reply, ctx)
    assert set(result.sections) == {"What went well", "What to improve"}
    assert result.unverified_quotes == ["I nailed the biquad"]
    note = render_draft_note(ctx, result, org="Sesame", model_label="fake", node_id="d-1")
    assert ":FELT:     4" in note and ":OUTCOME:  negative" in note
    assert "** Quotes not found in the journal text" in note
    assert f"[[id:{J1_ID}][Journal 2025-12-18]]" in note
    assert "What did PD ask?" in note


def test_draft_unparseable_output_kept(index):
    ctx = build_draft_context(
        index,
        title="x",
        kind="other",
        event_date=date(2025, 12, 18),
        start=date(2025, 12, 18),
        end=date(2025, 12, 18),
        terms=[],
    )
    result = parse_draft_response("not json", ctx)
    assert not result.parsed
    assert "#+begin_example" in render_draft_note(ctx, result)


# --------------------------------------------------------------------------- patterns


def _ctx(index, max_tokens=12_000):
    return build_patterns_context(index, collect_postmortems(index), max_tokens=max_tokens)


def test_patterns_context_bundles_journals(index):
    ctx = _ctx(index)
    msg = render_patterns_message(ctx)
    keys = [b.key for b in ctx.bundles]
    assert keys == ["E1", "E2"]
    sesame = ctx.bundles[1]
    assert [k for k, _ in sesame.journals] == ["E2-J1", "E2-J2"]
    assert "[E2-J2] Journal 2025-12-19" in msg
    assert "- E1: felt 4/5, outcome negative" in msg
    assert "- E1: Review fundamentals the day before" in msg
    assert "Gut read, energy" not in msg  # template prompts stripped


def test_patterns_context_fits_small_budget(index):
    ctx = _ctx(index, max_tokens=2_000)
    assert ctx.approx_tokens <= 2_000


def test_parse_patterns_validates_quotes_and_event_count(index):
    ctx = _ctx(index)
    reply = json.dumps(
        {
            "summary": "Basics slip under deep questions.",
            "patterns": [
                {
                    "type": "gap",
                    "title": "Basics under pressure",
                    "evidence": [
                        {"source": "E1", "quote": "frazzled on some basics"},
                        {"source": "E2", "quote": "characteristics of a biquad"},
                        {"source": "E2-J1", "quote": "this quote is invented"},
                    ],
                    "rationale": "Both events.",
                    "try_next": "Drill fundamentals.",
                    "confidence": 0.8,
                },
                {
                    "type": "perception_gap",
                    "title": "Felt good, went badly",
                    "evidence": [{"source": "E2-J2", "quote": "pretty good interview with jesse"}],
                    "confidence": "high",
                },
                {
                    "type": "strength",
                    "title": "Fake",
                    "evidence": [{"source": "E9", "quote": "anything at all here"}],
                },
                {"type": "vibes", "title": "Bad type", "evidence": []},
            ],
            "questions": ["Why do basics slip?"],
        }
    )
    result = parse_patterns_response(reply, ctx, index)
    assert [p.title for p in result.patterns] == ["Basics under pressure"]
    assert result.patterns[0].events == ["E1", "E2"]
    assert len(result.patterns[0].evidence) == 2
    assert [p.title for p in result.observations] == ["Felt good, went badly"]
    assert result.observations[0].confidence == 0.8
    reasons = [d["reason"] for d in result.dropped]
    assert "quote not found in source" in reasons
    assert "unknown source 'E9'" in reasons
    assert "unknown type 'vibes'" in reasons


def test_patterns_unparseable(index):
    result = parse_patterns_response("<think>hmm", _ctx(index), index)
    assert not result.parsed


# --------------------------------------------------------------------------- commands


def test_new_command_writes_once(vault):
    lines: list[str] = []
    assert (
        run_postmortem_new(
            vault,
            "Sesame call with Jesse",
            kind="interview",
            event_date="2026-12-11",
            org="Sesame",
            link_queries=["Sesame prep"],
            out=lines.append,
        )
        == 0
    )
    dest = vault / "postmortems" / "20261211-postmortem-sesame-call-with-jesse.org"
    assert dest.is_file()
    assert f"[[id:{PREP_ID}][Sesame prep]]" in dest.read_text()
    before = dest.read_text()
    assert run_postmortem_new(
        vault, "Sesame call with Jesse", kind="interview", event_date="2026-12-11", out=lines.append
    ) == 1
    assert dest.read_text() == before
    assert "already exists" in lines[-1]


def test_list_and_due_commands(vault):
    lines: list[str] = []
    assert run_postmortem_list(vault, out=lines.append) == 0
    assert any("Acme panel" in line for line in lines)
    run_postmortem_new(vault, "Blank one", kind="other", event_date="2026-12-01", out=lambda _: None)
    lines.clear()
    code = run_postmortem_list(vault, pending_only=True, today=date(2026, 12, 10), out=lines.append)
    assert code == 3
    assert "Blank one" in "\n".join(lines)


def test_draft_and_patterns_commands_never_touch_notes(vault, tmp_path):
    before = _snapshot(vault)
    out_dir = tmp_path / "outputs"
    draft_reply = json.dumps({"sections": {"What went well": "EE round."}})
    backend = FakeBackend(draft_reply)
    lines: list[str] = []
    code = run_postmortem_draft(
        vault,
        "Sesame loop",
        kind="interview",
        event_date="2025-12-18",
        start=None,
        end=None,
        terms=["Sesame"],
        out_dir=out_dir / "drafts",
        backend_factory=lambda: backend,
        response_tokens=4_000,
        out=lines.append,
    )
    assert code == 0
    assert backend.calls and backend.calls[0][2] == 4_000
    assert len(list((out_dir / "drafts").glob("*.org"))) == 1

    pat_reply = json.dumps(
        {
            "summary": "s",
            "patterns": [
                {
                    "type": "gap",
                    "title": "Basics",
                    "evidence": [
                        {"source": "E1", "quote": "frazzled on some basics"},
                        {"source": "E2", "quote": "characteristics of a biquad"},
                    ],
                }
            ],
        }
    )
    code = run_postmortem_patterns(
        vault,
        out_dir=out_dir / "reviews",
        backend_factory=lambda: FakeBackend(pat_reply),
        out=lines.append,
    )
    assert code == 0
    org = next((out_dir / "reviews").glob("*.org")).read_text()
    assert "** Basics" in org
    assert f"[[id:{PM_A_ID}][Post-mortem: Acme panel]]" in org
    assert ":ID:" not in org
    sidecar = json.loads(next((out_dir / "reviews").glob("*.json")).read_text())
    assert sidecar["patterns"][0]["events"] == ["E1", "E2"]
    assert _snapshot(vault) == before


def test_dry_runs_call_no_model(vault, tmp_path):
    lines: list[str] = []
    prompt = tmp_path / "p.txt"
    assert (
        run_postmortem_patterns(
            vault,
            out_dir=tmp_path / "o",
            backend_factory=None,
            dry_run=True,
            prompt_out=prompt,
            out=lines.append,
        )
        == 0
    )
    assert "[E1]" in prompt.read_text()
    assert not (tmp_path / "o").exists()


def test_heading_word_counts(index):
    assert heading_word_counts(index.find("Sesame prep")) == [("DSP", 10), ("PD", 2)]


def test_output_dirs_excluded_from_index(vault):
    (vault / "postmortem-reviews").mkdir()
    (vault / "postmortem-reviews" / "r.org").write_text("#+title: r\n#+filetags: :postmortem:\n")
    assert "postmortem-reviews/r.org" not in VaultIndex.build(vault).notes
