"""Tests for ``vault links``: candidates, model picks, review file and accepting."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from engineering_hub.vault.commands import run_link_suggest, run_links_accepted
from engineering_hub.vault.index import VaultIndex
from engineering_hub.vault.links import (
    DEFAULT_SYSTEM_PROMPT,
    LinkRun,
    TermStats,
    build_link_context,
    content_lines,
    find_candidates,
    find_phrase,
    heuristic_result,
    load_link_prompt,
    parse_link_response,
    previously_suggested,
    read_accepted,
    render_link_message,
    select_notes,
    tokenize,
    write_link_review,
)

LVT_ID = "lvt-1111"
HORN_ID = "horn-2222"
GARDEN_ID = "garden-3333"

FILES: dict[str, str] = {
    "projects/lvt.org": f""":PROPERTIES:
:ID:       {LVT_ID}
:ROAM_ALIASES: "LVT"
:END:
#+title: LVT alert system consulting
#+filetags: :lvt:consulting:

* Scope
Outdoor alert speakers for LVT. Snow load on the mesh and louvers, speech
intelligibility at the parking lot.
""",
    "projects/horn.org": f""":PROPERTIES:
:ID:       {HORN_ID}
:END:
#+title: Horn Optimizer
#+filetags: :lvt:python:

* Purpose
Sweeps throat and flare geometry of a horn and simulates the waveguide response.
#+begin_src python
print("garden garden garden")
#+end_src
""",
    "projects/garden.org": f""":PROPERTIES:
:ID:       {GARDEN_ID}
:END:
#+title: Robot Zen Garden
#+filetags: :game:

* Idea
Small robots rake sand patterns in a zen garden simulation.
""",
    # Same ID as the garden note: org-roam resolves the ID to the first file.
    "projects/garden_copy.org": f""":PROPERTIES:
:ID:       {GARDEN_ID}
:END:
#+title: Robot Zen Garden copy

* Idea
Robots rake sand, again.
""",
    "journal/2026-11-06.org": """:PROPERTIES:
:ID:       j-1106
:END:
#+title: 2026-11-06

* Meetings
** LVT
Meeting about the horn cover. Snow builds up on the mesh, and the throat and
flare of the horn change the response above 2 kHz. Louvers sounded closest to
the plain mesh in the parking lot test.
** Dinner
Made soup for the kid and read a book after.
""",
    "journal/2026-11-07.org": """:PROPERTIES:
:ID:       j-1107
:END:
#+title: 2026-11-07

* Notes
Made soup again, walked to the park, read a book before bed and slept early
because the week was long and tiring and the weather turned cold.
""",
    "journal/2026-11-08.org": """#+title: 2026-11-08

* Notes
Sketched more of the Robot Zen Garden: the robots rake sand in waves and I want
the patterns to feel calm. Maybe procedural ripples around the rocks.
""",
    "journal/2026-11-01.org": f""":PROPERTIES:
:ID:       j-1101
:END:
#+title: 2026-11-01

* Notes
Kickoff for [[id:{LVT_ID}][LVT]]. Talked about horn throat sizes and mesh options
for the outdoor speakers and the snow testing plan for the winter.
""",
    "journal/2026-11-09.org": """#+title: 2026-11-09
Short day.
""",
    "engineering-hub/outputs/briefing.org": """#+title: Briefing
Horn throat flare mesh snow louvers LVT speakers parking lot.
""",
}


class FakeBackend:
    def __init__(self, replies: list[str] | str) -> None:
        self.replies = [replies] if isinstance(replies, str) else list(replies)
        self.calls: list[tuple[str, str, int]] = []

    def complete(self, system: str, user_message: str, max_tokens: int) -> str:
        self.calls.append((system, user_message, max_tokens))
        return self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]


class BrokenBackend:
    def __init__(self, fail_on: int = 1) -> None:
        self.n = 0
        self.fail_on = fail_on

    def complete(self, system: str, user_message: str, max_tokens: int) -> str:
        self.n += 1
        if self.n >= self.fail_on:
            raise RuntimeError("Cannot reach Ollama")
        return '{"links": []}'


def make_vault(root: Path) -> Path:
    for rel, text in FILES.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return root


def snapshot(root: Path) -> dict[str, str]:
    return {str(p): p.read_text() for p in sorted(root.rglob("*.org"))}


@pytest.fixture
def vault(tmp_path):
    return make_vault(tmp_path / "roam")


@pytest.fixture
def index(vault):
    return VaultIndex.build(vault)


@pytest.fixture
def stats(index):
    return TermStats(index)


# --------------------------------------------------------------------------- basics


def test_tokenize_splits_and_drops_stopwords():
    assert tokenize("LVT_alert-system and the https://x.com/horn Horn") == [
        "lvt",
        "alert",
        "system",
        "horn",
    ]


def test_content_lines_skip_blocks_drawers_and_keywords(index):
    texts = [t for _, t in content_lines(index.notes["projects/horn.org"])]
    assert not any("garden" in t for t in texts)
    assert not any(t.startswith((":ID:", "#+")) for t in texts)
    assert any("Sweeps throat" in t for t in texts)
    linked = [t for _, t in content_lines(index.notes["journal/2026-11-01.org"])]
    assert any("Kickoff for LVT." in t for t in linked)  # link replaced by its description


# --------------------------------------------------------------------------- candidates


def test_candidates_rank_mention_and_topic(index, stats):
    note = index.notes["journal/2026-11-06.org"]
    cands = find_candidates(index, stats, note)
    by_title = {c.title: c for c in cands}
    assert cands[0].title == "LVT alert system consulting"
    assert cands[0].label == "C1" and cands[0].node_id == LVT_ID
    assert cands[0].mention == "LVT"
    assert "Horn Optimizer" in by_title
    horn = by_title["Horn Optimizer"]
    assert "horn" in horn.title_words and "lvt" in horn.tag_words
    assert horn.line is not None and "horn" in note.lines[horn.line].lower()
    assert "Robot Zen Garden" not in by_title
    assert all(c.kind != "journal" for c in cands)  # journals are not targets by default


def test_candidates_skip_linked_duplicate_ids_and_journals(index, stats):
    linked = find_candidates(index, stats, index.notes["journal/2026-11-01.org"])
    assert LVT_ID not in {c.node_id for c in linked}  # already linked
    garden = find_candidates(index, stats, index.notes["journal/2026-11-08.org"])
    paths = [c.path for c in garden]
    assert "projects/garden.org" in paths
    assert "projects/garden_copy.org" not in paths  # duplicate ID resolves elsewhere
    with_journals = find_candidates(
        index, stats, index.notes["journal/2026-11-06.org"], include_journals=True
    )
    kinds = {c.path: c.kind for c in with_journals}
    assert "journal" in kinds.values()
    assert "journal/2026-11-08.org" not in kinds  # no :ID:, so nothing can link to it


def test_candidates_none_for_unrelated_note(index, stats):
    assert find_candidates(index, stats, index.notes["journal/2026-11-07.org"]) == []


def test_candidate_limit(index, stats):
    cands = find_candidates(index, stats, index.notes["journal/2026-11-06.org"], limit=1)
    assert [c.label for c in cands] == ["C1"]


# --------------------------------------------------------------------------- selection


def test_select_orphans_newest_first(index):
    picked = [n.path for n in select_notes(index, kinds=["journal"], limit=0)]
    # 11-01 links to LVT, 11-09 is too short, agent output is never picked.
    assert picked == ["journal/2026-11-08.org", "journal/2026-11-07.org", "journal/2026-11-06.org"]
    assert [n.path for n in select_notes(index, kinds=["journal"], limit=1)] == [
        "journal/2026-11-08.org"
    ]


def test_select_filters(index):
    from datetime import date

    got = select_notes(
        index, kinds=["journal"], since=date(2026, 11, 6), until=date(2026, 11, 7), limit=0
    )
    assert [n.path for n in got] == ["journal/2026-11-07.org", "journal/2026-11-06.org"]
    got = select_notes(index, kinds=["journal"], skip_paths={"journal/2026-11-08.org"}, limit=0)
    assert "journal/2026-11-08.org" not in [n.path for n in got]
    got = select_notes(index, kinds=["journal"], include_linked=True, limit=0)
    assert "journal/2026-11-01.org" in [n.path for n in got]
    assert all(n.kind != "agent" for n in select_notes(index, kinds=None, limit=0))


# --------------------------------------------------------------------------- context


def test_context_lists_candidates_and_note(index, stats):
    note = index.notes["journal/2026-11-06.org"]
    ctx = build_link_context(index, stats, note)
    msg = render_link_message(ctx)
    assert "Meeting about the horn cover." in msg
    assert "C1 | LVT alert system consulting | aka LVT | :lvt:consulting:" in msg
    assert 'Came up because: names "LVT"' in msg
    assert "Choose at most 5 candidates" in msg
    assert not ctx.excerpted
    assert ctx.approx_tokens <= ctx.max_tokens
    with pytest.raises(ValueError):
        build_link_context(index, stats, note, max_tokens=1000)


def test_long_note_is_excerpted_within_budget(tmp_path):
    vault = make_vault(tmp_path / "roam")
    filler = "\n".join(f"Filler line {i} about soup, weather and the bus." for i in range(1500))
    (vault / "journal/2026-11-10.org").write_text(
        ":PROPERTIES:\n:ID: j-1110\n:END:\n#+title: 2026-11-10\n* Day\n"
        + filler
        + "\n** LVT\nThe horn throat sweep for LVT finished overnight.\n"
        + filler,
        encoding="utf-8",
    )
    index = VaultIndex.build(vault)
    stats = TermStats(index)
    ctx = build_link_context(index, stats, index.notes["journal/2026-11-10.org"], max_tokens=3000)
    assert ctx.excerpted
    assert ctx.approx_tokens <= 3000
    assert "The horn throat sweep for LVT finished overnight." in ctx.body
    assert "[…]" in ctx.body


# --------------------------------------------------------------------------- parsing


def _ctx(index, stats, path="journal/2026-11-06.org", **kw):
    return build_link_context(index, stats, index.notes[path], **kw)


def test_parse_accepts_labels_ids_and_titles(index, stats):
    note = index.notes["journal/2026-11-06.org"]
    ctx = _ctx(index, stats)
    horn = next(c for c in ctx.candidates if c.title == "Horn Optimizer")
    raw = "<think>hmm {not json}</think>```json\n" + json.dumps(
        {
            "links": [
                {"candidate": "C1", "where": "Meeting about the horn cover",
                 "reason": "The LVT meeting notes belong to the LVT project.",
                 "confidence": 0.9},
                {"candidate": f"id:{horn.node_id}", "where": "throat and\nflare of the horn",
                 "reason": "Discusses horn geometry.", "confidence": "medium"},
                {"candidate": "C1", "reason": "dup"},
                {"candidate": "C99", "reason": "made up"},
                {"target_id": GARDEN_ID, "reason": "not a candidate"},
                "not a dict",
            ]
        }
    ) + "\n```"
    res = parse_link_response(raw, ctx, note)
    assert res.parsed
    assert [s.target_id for s in res.suggestions] == [LVT_ID, HORN_ID]
    first, second = res.suggestions
    assert first.where_found and note.lines[first.line].startswith("Meeting about")
    assert second.where_found  # phrase spans a line break
    assert second.confidence == 0.5
    assert first.evidence.startswith('names "LVT"')
    reasons = sorted(d["reason"] for d in res.dropped)
    assert reasons == ["duplicate", "not an object", "not one of the candidates",
                       "not one of the candidates"]


def test_parse_title_bare_list_and_missing_where(index, stats):
    note = index.notes["journal/2026-11-06.org"]
    ctx = _ctx(index, stats)
    raw = json.dumps(
        [{"title": "horn optimizer", "where": "words that are not in the note", "reason": ""}]
    )
    res = parse_link_response(raw, ctx, note)
    assert [s.target_title for s in res.suggestions] == ["Horn Optimizer"]
    assert res.suggestions[0].where_found is False
    assert res.suggestions[0].reason == res.suggestions[0].evidence  # falls back to evidence


def test_parse_respects_max_links_and_bad_output(index, stats):
    note = index.notes["journal/2026-11-06.org"]
    ctx = _ctx(index, stats, max_links=1)
    raw = json.dumps({"links": [
        {"candidate": "C1", "confidence": 0.4, "reason": "a"},
        {"candidate": "C2", "confidence": 0.8, "reason": "b"},
    ]})
    res = parse_link_response(raw, ctx, note)
    assert [s.label for s in res.suggestions] == ["C2"]
    assert res.dropped == [{"item": "C1", "reason": "over the per-note limit"}]
    bad = parse_link_response("I think C1 fits.", ctx, note)
    assert not bad.parsed and bad.suggestions == [] and bad.raw == "I think C1 fits."


def test_find_phrase(index):
    note = index.notes["journal/2026-11-06.org"]
    assert note.lines[find_phrase("SNOW builds up", note)].startswith("Meeting about")
    assert find_phrase("no such words here", note) is None
    assert find_phrase("ab", note) is None


def test_heuristic_result_needs_strong_evidence(index, stats):
    ctx = _ctx(index, stats)
    res = heuristic_result(ctx)
    assert res.suggestions and res.suggestions[0].target_id == LVT_ID
    assert all(s.source == "heuristic" for s in res.suggestions)
    assert all(c.score >= 1.0 for c in ctx.candidates if c.label in
               {s.label for s in res.suggestions})
    assert heuristic_result(ctx, min_score=100).suggestions == []


def test_prompt_override(tmp_path):
    assert load_link_prompt(None) == DEFAULT_SYSTEM_PROMPT
    (tmp_path / "link-suggester.txt").write_text("custom prompt", encoding="utf-8")
    assert load_link_prompt(tmp_path) == "custom prompt"


# --------------------------------------------------------------------------- output


def _run(when="2026-12-16T10:00:00"):
    from datetime import datetime

    return LinkRun(
        model_label="ollama",
        max_context_tokens=8000,
        candidates_per_note=12,
        max_links=5,
        started_at=datetime.fromisoformat(when),
        notes_selected=2,
    )


def test_review_file_has_checkboxes_and_no_id(index, stats, tmp_path):
    note = index.notes["journal/2026-11-06.org"]
    ctx = _ctx(index, stats)
    res = parse_link_response(
        json.dumps({"links": [{"candidate": "C1", "where": "Meeting about the horn cover",
                               "reason": "LVT meeting.", "confidence": 0.9}]}),
        ctx,
        note,
    )
    no_id = index.notes["journal/2026-11-08.org"]
    res2 = heuristic_result(_ctx(index, stats, "journal/2026-11-08.org"))
    out_dir = tmp_path / "out"
    org_path, json_path = write_link_review(
        _run(), [res, res2], out_dir, note_lines={note.path: note.lines, no_id.path: no_id.lines}
    )
    text = org_path.read_text()
    assert org_path.name == "20261216-100000-links.org"
    assert not re.search(r"^\s*:ID:", text, re.M)  # org-roam must not index the review file
    assert f"- [ ] [[id:{LVT_ID}][LVT alert system consulting]] :: LVT meeting. (0.90)" in text
    assert 'Where :: line 8, "Meeting about the horn cover"' in text
    assert ":NOTE_PATH: journal/2026-11-06.org" in text
    assert "has no :ID:" in text  # 2026-11-08 has no ID
    assert f"[[id:{GARDEN_ID}][Robot Zen Garden]]" in text
    data = json.loads(json_path.read_text())
    assert [n["note_path"] for n in data["notes"]] == [
        "journal/2026-11-06.org",
        "journal/2026-11-08.org",
    ]
    assert data["notes"][0]["candidates"][0]["id"] == LVT_ID
    assert previously_suggested(out_dir) == {"journal/2026-11-06.org", "journal/2026-11-08.org"}


def test_unparsed_output_is_kept(index, stats, tmp_path):
    note = index.notes["journal/2026-11-06.org"]
    res = parse_link_response("* not json\n#+end_example", _ctx(index, stats), note)
    org_path, _ = write_link_review(_run(), [res], tmp_path)
    text = org_path.read_text()
    assert "could not be parsed" in text
    assert "\n * not json" in text and "# +end_example" in text
    assert previously_suggested(tmp_path) == set()  # tried again next run


def test_review_dir_inside_vault_is_not_indexed(vault):
    (vault / "engineering-hub/outputs/link-suggestions").mkdir(parents=True)
    (vault / "engineering-hub/outputs/link-suggestions/x-links.org").write_text(
        f"#+title: x\n[[id:{LVT_ID}][LVT]]\n", encoding="utf-8"
    )
    index = VaultIndex.build(vault)
    assert not any("link-suggestions" in p for p in index.notes)


# --------------------------------------------------------------------------- commands


def test_suggest_end_to_end_never_edits_notes(vault, tmp_path):
    before = snapshot(vault)
    out_dir = tmp_path / "reviews"
    backend = FakeBackend(json.dumps({"links": [
        {"candidate": "C1", "where": "the robots rake sand", "reason": "Same game idea.",
         "confidence": 0.8}
    ]}))
    lines: list[str] = []
    code = run_link_suggest(
        vault,
        out_dir=out_dir,
        backend_factory=lambda: backend,
        kinds=["journal"],
        model_label="ollama",
        out=lines.append,
    )
    assert code == 0
    assert snapshot(vault) == before
    # 2026-11-07 has no candidates, so only two model calls for three notes.
    assert len(backend.calls) == 2
    system, user, max_tokens = backend.calls[0]
    assert system == DEFAULT_SYSTEM_PROMPT and max_tokens == 4000
    assert "# Note: 2026-11-08" in user
    reviews = list(out_dir.glob("*-links.org"))
    assert len(reviews) == 1
    text = reviews[0].read_text()
    assert f"[[id:{GARDEN_ID}][Robot Zen Garden]] :: Same game idea." in text
    assert "* Nothing to link (1 notes)" in text
    assert "- journal/2026-11-07.org (0 candidates considered)" in text
    assert any("3 unlinked notes (journal) to go" in s for s in lines)
    assert any("vault links accepted" in s for s in lines)

    # A second run skips notes an earlier run covered.
    again: list[str] = []
    assert run_link_suggest(
        vault, out_dir=out_dir, backend_factory=lambda: backend, kinds=["journal"],
        out=again.append,
    ) == 0
    assert any("covered by an earlier run" in s for s in again)
    assert len(backend.calls) == 2


def test_suggest_note_query_no_llm_and_dry_run(vault, tmp_path):
    out_dir = tmp_path / "reviews"
    lines: list[str] = []
    assert run_link_suggest(
        vault, out_dir=out_dir, backend_factory=None, note_queries=["2026-11-06"],
        use_model=False, out=lines.append,
    ) == 0
    text = next(out_dir.glob("*.org")).read_text()
    assert f"[[id:{LVT_ID}]" in text and "keyword candidates only" in text

    prompt = tmp_path / "prompt.txt"
    dry_dir = tmp_path / "dry"
    dry: list[str] = []
    assert run_link_suggest(
        vault, out_dir=dry_dir, backend_factory=None, kinds=["journal"], dry_run=True,
        prompt_out=prompt, out=dry.append,
    ) == 0
    assert not dry_dir.exists()
    assert (tmp_path / "prompt-1.txt").read_text().startswith("SYSTEM:\n")
    assert any("Dry run" in s for s in dry)

    assert run_link_suggest(
        vault, out_dir=out_dir, backend_factory=None, note_queries=["nope"], out=lines.append
    ) == 1
    assert run_link_suggest(
        vault, out_dir=out_dir, backend_factory=None, kinds=["journal"], out=lines.append
    ) == 1  # model wanted but no backend
    assert run_link_suggest(
        tmp_path / "missing", out_dir=out_dir, backend_factory=None, out=lines.append
    ) == 1


def test_backend_failure_keeps_finished_notes(vault, tmp_path):
    out_dir = tmp_path / "reviews"
    lines: list[str] = []
    code = run_link_suggest(
        vault, out_dir=out_dir, backend_factory=lambda: BrokenBackend(fail_on=2),
        kinds=["journal"], out=lines.append,
    )
    assert code == 1
    assert any("Cannot reach Ollama" in s for s in lines)
    data = json.loads(next(out_dir.glob("*.json")).read_text())
    # 11-08 finished (model said no links), 11-07 had no candidates, then 11-06 failed.
    assert [n["note_path"] for n in data["notes"]] == [
        "journal/2026-11-08.org",
        "journal/2026-11-07.org",
    ]


def test_accepted_groups_ticked_links(vault, tmp_path):
    out_dir = tmp_path / "reviews"
    run_link_suggest(
        vault, out_dir=out_dir, backend_factory=None, kinds=["journal"], use_model=False,
        out=lambda s: None,
    )
    review = next(out_dir.glob("*.org"))
    lines: list[str] = []
    assert run_links_accepted(vault, review, out=lines.append) == 0
    assert "No links ticked yet" in lines[0]

    text = review.read_text().replace("- [ ] ", "- [X] ")
    review.write_text(text, encoding="utf-8")
    ticked = read_accepted(review)
    assert {(a.note_path, a.target_id) for a in ticked} >= {
        ("journal/2026-11-06.org", LVT_ID),
        ("journal/2026-11-08.org", GARDEN_ID),
    }

    # Paste one link by hand, as the user would, then check again.
    j = vault / "journal/2026-11-06.org"
    j.write_text(j.read_text() + f"\nSee [[id:{LVT_ID}][LVT]].\n", encoding="utf-8")
    lines = []
    assert run_links_accepted(vault, review, out=lines.append) == 0
    joined = "\n".join(lines)
    assert "journal/2026-11-08.org" in joined
    assert f"  [[id:{GARDEN_ID}][Robot Zen Garden]]" in joined
    assert "(already linked: LVT alert system consulting)" in joined
    assert "1 already in place" in lines[-1]
    assert run_links_accepted(vault, tmp_path / "nope.org", out=lines.append) == 1


def test_repo_prompt_file_matches_default():
    repo_prompt = Path(__file__).resolve().parents[2] / "prompts" / "link-suggester.txt"
    assert repo_prompt.read_text(encoding="utf-8").strip() == DEFAULT_SYSTEM_PROMPT.strip()
