"""Tests for the on-demand note review (context building, parsing, output)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from engineering_hub.vault.commands import run_health, run_note_review
from engineering_hub.vault.index import VaultIndex
from engineering_hub.vault.review import (
    DEFAULT_SYSTEM_PROMPT,
    build_review_context,
    link_labels,
    load_system_prompt,
    parse_review_response,
    render_user_message,
    run_review,
    write_review,
)
from tests.unit.vault_fixtures import ACOUSTICS_ID, DLA_ID, make_vault


class FakeBackend:
    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.calls: list[tuple[str, str, int]] = []

    def complete(self, system: str, user_message: str, max_tokens: int) -> str:
        self.calls.append((system, user_message, max_tokens))
        return self.reply


@pytest.fixture
def vault(tmp_path):
    return make_vault(tmp_path / "roam")


@pytest.fixture
def index(vault):
    return VaultIndex.build(vault)


def _snapshot(root: Path) -> dict[str, str]:
    return {str(p): p.read_text() for p in sorted(root.rglob("*")) if p.is_file()}


def test_context_has_body_neighbours_catalogue_and_mentions(index):
    note = index.find("Spec Draft")
    ctx = build_review_context(index, note)
    msg = render_user_message(ctx)
    label = link_labels(ctx)[ACOUSTICS_ID]
    assert ctx.parts == 1
    assert "Mentions Acoustics Lab without linking" in msg
    assert f"- [{label}] Acoustics Lab | ALAB" in msg  # catalogue row
    assert any(m.target == "projects/acoustics_lab.org" for m in ctx.mentions)
    assert f"-> [{label}] Acoustics Lab" in msg  # mention
    assert "2026-11-02" not in [c["title"] for c in ctx.catalogue]  # journals excluded


def test_context_neighbours(index):
    ctx = build_review_context(index, index.find("Acoustics Lab"))
    by_dir = {(n.title, n.direction) for n in ctx.neighbours}
    assert ("Drawings to Acoustics", "out") in by_dir
    assert ("2026-11-02", "in") in by_dir
    assert "Turns drawings into acoustic models." in ctx.neighbours[0].excerpt or any(
        "Turns drawings" in n.excerpt for n in ctx.neighbours
    )


def test_heading_scope(index):
    ctx = build_review_context(index, index.find("Spec Draft"), heading="Details")
    assert ctx.scope == "heading: Details"
    assert "Mentions Acoustics Lab" not in ctx.body
    assert "[[roam:Missing Note]]" in ctx.body
    with pytest.raises(LookupError):
        build_review_context(index, index.find("Spec Draft"), heading="No such heading")


def test_large_note_split_into_parts(tmp_path):
    vault = tmp_path / "roam"
    (vault / "projects").mkdir(parents=True)
    sections = "\n".join(f"* Section {i}\n" + ("word " * 400 + "\n") * 3 for i in range(30))
    (vault / "projects/big.org").write_text(
        ":PROPERTIES:\n:ID: big-1\n:END:\n#+title: Big\n" + sections, encoding="utf-8"
    )
    index = VaultIndex.build(vault)
    note = index.find("Big")
    first = build_review_context(index, note, max_tokens=4000)
    assert first.parts > 1
    seen = []
    for p in range(1, first.parts + 1):
        ctx = build_review_context(index, note, part=p, max_tokens=4000)
        assert ctx.approx_tokens <= 4000
        seen.append((ctx.start_line, ctx.end_line))
    # Parts tile the note without gaps
    assert seen[0][0] == 0 and seen[-1][1] == len(note.lines)
    assert all(a[1] == b[0] for a, b in zip(seen, seen[1:]))
    # Breaks land on headings where possible
    assert all(note.lines[s].startswith("* ") for s, _ in seen[1:])
    with pytest.raises(ValueError):
        build_review_context(index, note, part=first.parts + 1, max_tokens=4000)


def test_parse_validates_and_drops(index):
    note = index.find("Spec Draft")
    raw = (
        "<think>reasoning here {not json}</think>\n```json\n"
        + json.dumps(
            {
                "summary": "A draft spec.",
                "suggestions": [
                    {"type": "add_link", "target_id": ACOUSTICS_ID, "where": "Mentions",
                     "rationale": "names the lab", "confidence": 0.9},
                    {"type": "add_link", "target_id": "id:made-up", "rationale": "x"},
                    {"type": "add_link", "target_id": ACOUSTICS_ID, "rationale": "dup"},
                    {"type": "add_tag", "tag": ":spec:", "confidence": "high", "rationale": "t"},
                    {"type": "add_tag", "tag": "project", "rationale": "already there"},
                    {"type": "add_tag", "tag": "has space", "rationale": "bad"},
                    {"type": "add_alias", "alias": "Spec Draft", "rationale": "same as title"},
                    {"type": "fix", "where": "# This is", "text": "Use an org heading",
                     "rationale": "md heading", "confidence": 0.7},
                    {"type": "rewrite_everything"},
                    "not a dict",
                ],
            }
        )
        + "\n```"
    )
    res = parse_review_response(raw, index, note)
    assert res.parsed and res.summary == "A draft spec."
    kinds = [(s.suggestion_id, s.type) for s in res.suggestions]
    assert kinds == [("S1", "add_link"), ("S2", "add_tag"), ("S3", "fix")]
    assert res.suggestions[0].target_path == "projects/acoustics_lab.org"
    assert res.suggestions[1].tag == "spec" and res.suggestions[1].confidence == 0.8
    reasons = sorted(d["reason"] for d in res.dropped)
    assert "unknown link target" in reasons
    assert "duplicate" in reasons
    assert "tag already present" in reasons
    assert "invalid tag" in reasons
    assert "alias already present" in reasons
    assert "not an object" in reasons


def test_parse_rejects_existing_link_and_self_link(index):
    note = index.find("Acoustics Lab")
    raw = json.dumps({"summary": "", "suggestions": [
        {"type": "add_link", "target_id": DLA_ID, "rationale": "already linked"},
        {"type": "add_link", "target_id": ACOUSTICS_ID, "rationale": "self"},
    ]})
    res = parse_review_response(raw, index, note)
    assert res.suggestions == []
    reasons = sorted(d["reason"] for d in res.dropped)
    assert reasons == ["already linked", "links the note to itself"]


def test_unparseable_output_kept_raw(index, tmp_path):
    note = index.find("Spec Draft")
    ctx, res = run_review(index, note, FakeBackend("Sorry, I cannot do JSON today."))
    assert not res.parsed and res.suggestions == []
    org_path, _ = write_review(ctx, res, tmp_path / "out")
    text = org_path.read_text()
    assert "* Raw output" in text and "cannot do JSON" in text


def test_write_review_files_and_note_untouched(vault, index, tmp_path):
    before = _snapshot(vault)
    note = index.find("Spec Draft")
    backend = FakeBackend(json.dumps({"summary": "* starts like a heading", "suggestions": [
        {"type": "add_link", "target_id": ACOUSTICS_ID, "where": "Mentions",
         "rationale": "#+title: injected", "confidence": 0.9}]}))
    ctx, res = run_review(index, note, backend, max_tokens=6000, response_tokens=500)
    assert backend.calls[0][0] == DEFAULT_SYSTEM_PROMPT and backend.calls[0][2] == 500
    org_path, json_path = write_review(ctx, res, tmp_path / "out", model_label="fake")
    text = org_path.read_text()
    assert ":ID:" not in text  # never becomes an org-roam node
    assert f"[[id:{ACOUSTICS_ID}][Acoustics Lab]]" in text
    assert "** PROPOSED Link to Acoustics Lab" in text
    # Model text cannot create headings or keywords
    assert "\n* starts like a heading" not in text
    assert "\n#+title: injected" not in text
    sidecar = json.loads(json_path.read_text())
    assert sidecar["note_path"] == "projects/spec.org"
    assert sidecar["suggestions"][0]["target_id"] == ACOUSTICS_ID
    assert _snapshot(vault) == before


def test_load_system_prompt(tmp_path):
    assert load_system_prompt(None) == DEFAULT_SYSTEM_PROMPT
    assert load_system_prompt(tmp_path) == DEFAULT_SYSTEM_PROMPT
    (tmp_path / "note-reviewer.txt").write_text("custom prompt", encoding="utf-8")
    assert load_system_prompt(tmp_path) == "custom prompt"


def test_repo_prompt_file_matches_default():
    repo_prompt = Path(__file__).resolve().parents[2] / "prompts" / "note-reviewer.txt"
    assert repo_prompt.read_text(encoding="utf-8").strip() == DEFAULT_SYSTEM_PROMPT.strip()


def test_command_dry_run_calls_no_model(vault, tmp_path):
    lines: list[str] = []
    prompt_out = tmp_path / "prompt.txt"
    code = run_note_review(
        vault, "Spec Draft", out_dir=tmp_path / "out", backend_factory=None,
        dry_run=True, prompt_out=prompt_out, out=lines.append,
    )
    assert code == 0
    assert "USER:" in prompt_out.read_text()
    assert not (tmp_path / "out").exists()
    assert any("Dry run" in line for line in lines)


def test_command_review_writes_file(vault, tmp_path):
    before = _snapshot(vault)
    backend = FakeBackend(json.dumps({"summary": "ok", "suggestions": []}))
    lines: list[str] = []
    code = run_note_review(
        vault, "projects/spec.org", out_dir=tmp_path / "out",
        backend_factory=lambda: backend, out=lines.append, model_label="fake",
    )
    assert code == 0 and len(backend.calls) == 1
    assert len(list((tmp_path / "out").glob("*.org"))) == 1
    assert _snapshot(vault) == before


def test_command_errors(vault, tmp_path):
    lines: list[str] = []
    assert run_note_review(vault, "nope", out_dir=tmp_path, backend_factory=None,
                           out=lines.append) == 1
    assert run_note_review(vault, "Spec Draft", out_dir=tmp_path, backend_factory=None,
                           out=lines.append) == 1  # not a dry run, no backend
    assert run_note_review(tmp_path / "missing", "x", out_dir=tmp_path, backend_factory=None,
                           out=lines.append) == 1


def test_health_command(vault, tmp_path):
    lines: list[str] = []
    code = run_health(vault, json_path=tmp_path / "h.json", snapshot_dir=tmp_path / "snap",
                      out=lines.append)
    assert code == 0
    assert json.loads((tmp_path / "h.json").read_text())["notes"] == 5
    assert list((tmp_path / "snap").glob("*.json"))


def test_links_use_short_labels_not_ids(index):
    note = index.find("Spec Draft")
    ctx = build_review_context(index, note)
    labels = link_labels(ctx)
    text = render_user_message(ctx)
    label = labels[ACOUSTICS_ID]
    assert f"[{label}] Acoustics Lab" in text
    shown = text.replace(ctx.body, "")  # the note's own links stay as they are
    assert not any(node_id in shown for node_id in labels)
    for said in (label, f"[{label}]", label.lower(), ACOUSTICS_ID):
        raw = json.dumps({"suggestions": [{"type": "add_link", "target": said}]})
        res = parse_review_response(raw, index, note, ctx)
        assert [s.target_id for s in res.suggestions] == [ACOUSTICS_ID], said
    raw = json.dumps({"suggestions": [{"type": "add_link", "target": "N999"}]})
    dropped = parse_review_response(raw, index, note, ctx).dropped
    assert dropped[0]["reason"] == "unknown link target"


def test_linked_notes_get_no_label(index):
    ctx = build_review_context(index, index.find("Acoustics Lab"))
    assert DLA_ID not in link_labels(ctx)
    assert "- Drawings to Acoustics (" in render_user_message(ctx)


def test_unreadable_review_is_asked_for_again(index):
    class Twice:
        calls = 0

        def complete(self, system, user, max_tokens):
            self.calls += 1
            return "no" if self.calls == 1 else '{"summary": "ok", "suggestions": []}'

    backend = Twice()
    _, res = run_review(index, index.find("Spec Draft"), backend)
    assert res.parsed and res.summary == "ok" and backend.calls == 2
