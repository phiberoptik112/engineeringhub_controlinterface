"""Tests for the read-only org-roam vault index."""

from __future__ import annotations

import pytest

from engineering_hub.vault.index import VaultIndex, parse_org_file
from tests.unit.vault_fixtures import (
    ACOUSTICS_ID,
    DLA_ID,
    SPEC_HEADING_ID,
    make_vault,
)


@pytest.fixture
def index(tmp_path):
    return VaultIndex.build(make_vault(tmp_path))


def test_parses_file_node(index):
    note = index.notes["projects/acoustics_lab.org"]
    assert note.node_id == ACOUSTICS_ID
    assert note.title == "Acoustics Lab"
    assert note.aliases == ["ALAB"]
    assert note.tags == ["project", "acoustics"]
    assert note.kind == "project"
    assert [h.title for h in note.headings] == ["Overview", "Equipment"]


def test_heading_ids_todo_and_tags_stripped(index):
    note = index.notes["projects/spec.org"]
    assert note.headings[0].title == "Intro"
    details = note.heading_by_title("Details")
    assert details is not None and details.node_id == SPEC_HEADING_ID
    assert index.ids[SPEC_HEADING_ID][0] == "projects/spec.org"


def test_review_output_dir_excluded(index):
    assert not any("note-reviews" in p for p in index.notes)


def test_link_resolution_statuses(index):
    spec = index.notes["projects/spec.org"]
    statuses = {link.target: link.status for link in spec.links}
    assert statuses["dead-0000"] == "dead_id"
    assert statuses["Missing Note"] == "unresolved_roam"
    assert statuses["/Users/someone/elsewhere.org"] == "absolute_file"
    # The link inside the src block is not parsed
    assert all("code block" not in (link.description or "") for link in spec.links)


def test_edges_and_neighbours(index):
    assert ("projects/acoustics_lab.org", "projects/dla_tool.org") in index.edges
    assert ("journal/2026-11-02.org", "projects/acoustics_lab.org") in index.edges
    outs, ins = index.neighbours("projects/acoustics_lab.org")
    assert outs == ["projects/dla_tool.org"]
    assert ins == ["journal/2026-11-02.org"]
    assert index.degree("journal/2026-11-03.org") == 0


def test_duplicate_ids_recorded(tmp_path):
    vault = make_vault(tmp_path)
    (vault / "projects/copy.org").write_text(
        f":PROPERTIES:\n:ID:       {DLA_ID}\n:END:\n#+title: Copy\n", encoding="utf-8"
    )
    index = VaultIndex.build(vault)
    dups = [(i, a, b) for i, a, b in index.duplicate_ids if i == DLA_ID]
    assert dups and {dups[0][1], dups[0][2]} == {"projects/dla_tool.org", "projects/copy.org"}


def test_find_by_path_id_title_alias_stem(index, tmp_path):
    assert index.find("projects/spec.org").path == "projects/spec.org"
    assert index.find(f"id:{ACOUSTICS_ID}").path == "projects/acoustics_lab.org"
    assert index.find("acoustics lab").path == "projects/acoustics_lab.org"
    assert index.find("ALAB").path == "projects/acoustics_lab.org"
    assert index.find("dla_tool").path == "projects/dla_tool.org"
    assert index.find(str(tmp_path / "projects" / "spec.org")).path == "projects/spec.org"
    assert index.find("nothing like this") is None


def test_components(index):
    comps = index.components()
    biggest = set(comps[0])
    linked = {"projects/acoustics_lab.org", "projects/dla_tool.org", "journal/2026-11-02.org"}
    assert linked <= biggest


def test_unlinked_mentions(index):
    mentions = index.unlinked_mentions()
    pairs = {(m.src, m.target) for m in mentions}
    # Plain-text mention with no link
    assert ("projects/spec.org", "projects/acoustics_lab.org") in pairs
    assert ("journal/2026-11-03.org", "projects/spec.org") in pairs
    # Already linked: not reported
    assert ("journal/2026-11-02.org", "projects/acoustics_lab.org") not in pairs
    # Mention inside a src block is ignored, so only one spec->acoustics mention exists
    spec_hits = [
        m
        for m in mentions
        if m.src == "projects/spec.org" and m.target == "projects/acoustics_lab.org"
    ]
    assert len(spec_hits) == 1 and "code block" not in spec_hits[0].context


def test_markdown_heading_and_filetags_checks(tmp_path):
    vault = make_vault(tmp_path)
    note = parse_org_file(vault / "projects/spec.org", "projects/spec.org")
    assert note.markdown_heading_lines == 1
    assert note.filetags_malformed is True
    ok = parse_org_file(vault / "projects/dla_tool.org", "projects/dla_tool.org")
    assert ok.filetags_malformed is False


def test_journal_date(index):
    assert str(index.notes["journal/2026-11-02.org"].journal_date) == "2026-11-02"
    assert index.notes["projects/spec.org"].journal_date is None
