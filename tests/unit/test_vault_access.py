"""Tests for VaultAccess, the read API behind the vault MCP tools."""

from __future__ import annotations

import asyncio
import json
import os
import time
from datetime import date

import pytest

from engineering_hub.llm.profiles import PrivacyRules
from engineering_hub.vault.access import VaultAccess
from tests.unit.vault_fixtures import (
    ACOUSTICS_ID,
    SPEC_HEADING_ID,
    make_vault,
)

EXTRA = {
    # A topic heading that names a node by alias, with no link.
    "journal/2026-11-04.org": """#+title: 2026-11-04

* Today's Notes
** ALAB
measured the dodecahedron today.
** Empty topic

* Tasks

* Morning Briefing
Agent wrote: ALAB is trending this week.
""",
    # An empty topic section should not appear in the timeline.
    "journal/2026-11-05.org": """#+title: 2026-11-05

* Today's Notes
** ALAB

* Tasks
""",
    "projects/secret.org": """:PROPERTIES:
:ID:       eeee-6666
:END:
#+title: Secret Project
#+filetags: :private:

Acoustics Lab budget numbers.
""",
}


@pytest.fixture
def vault(tmp_path):
    root = make_vault(tmp_path)
    for rel, text in EXTRA.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    return root


@pytest.fixture
def access(vault):
    return VaultAccess(vault, refresh_interval=0)


# ------------------------------------------------------------------ resolve


@pytest.mark.parametrize(
    "ref",
    [ACOUSTICS_ID, f"id:{ACOUSTICS_ID}", "Acoustics Lab", "alab", "projects/acoustics_lab.org"],
)
def test_resolve_file_node(access, ref):
    note, heading = access.resolve(ref)
    assert note.path == "projects/acoustics_lab.org"
    assert heading is None


def test_resolve_heading_node_by_id_and_title(access):
    for ref in (SPEC_HEADING_ID, "Details"):
        note, heading = access.resolve(ref)
        assert note.path == "projects/spec.org"
        assert heading is not None and heading.node_id == SPEC_HEADING_ID


def test_resolve_unknown(access):
    assert access.resolve("no such thing") is None


# ---------------------------------------------------------------------- get


def test_get_file_node_has_text_links_and_backlinks(access):
    node = access.get("Acoustics Lab")
    assert node["id"] == ACOUSTICS_ID
    assert node["link"] == f"[[id:{ACOUSTICS_ID}][Acoustics Lab]]"
    assert "the DLA tool" in node["text"]  # link reduced to its description
    assert "[[id:" not in node["text"]
    assert ":PROPERTIES:" not in node["text"]
    assert [n["path"] for n in node["links_out"]] == ["projects/dla_tool.org"]
    assert "journal/2026-11-02.org" in [n["path"] for n in node["backlinks"]]


def test_get_heading_node_returns_only_its_section(access):
    node = access.get(SPEC_HEADING_ID)
    assert node["heading"] == "Details"
    assert "Missing Note" in node["text"]
    assert "Mentions Acoustics Lab" not in node["text"]


def test_get_truncates(access):
    node = access.get("Acoustics Lab", max_chars=20)
    assert node["truncated"] is True
    assert node["text"].endswith("(truncated)")


# ------------------------------------------------------------------- search


def test_search_title_beats_body(access):
    hits = access.search("Acoustics Lab")
    assert hits[0].node.path == "projects/acoustics_lab.org"
    assert {h.node.path for h in hits} >= {"projects/spec.org", "journal/2026-11-02.org"}


def test_search_filters(access):
    assert all(h.node.kind == "journal" for h in access.search("acoustics", kind="journal"))
    since = access.search("acoustics", since=date(2026, 11, 3))
    assert all(h.node.date and h.node.date >= "2026-11-03" for h in since)
    tagged = access.search("lab", tags=["acoustics"])
    assert [h.node.path for h in tagged] == ["projects/acoustics_lab.org"]


def test_search_returns_heading_node_when_match_is_inside_one(access):
    hits = access.search("Missing Note")
    assert hits[0].node.id == SPEC_HEADING_ID
    assert hits[0].node.heading == "Details"


def test_search_empty_query(access):
    assert access.search("   ") == []


# ----------------------------------------------------------------- timeline


def test_timeline_newest_first_linked_and_named(access):
    entries = access.timeline("Acoustics Lab")
    dates = [e.date for e in entries]
    assert dates == sorted(dates, reverse=True)
    by_date = {e.date: e for e in entries}
    # "** ALAB" heading names the node by alias; its section is the excerpt.
    assert by_date["2026-11-04"].heading == "ALAB"
    assert by_date["2026-11-04"].linked is False
    assert "dodecahedron" in by_date["2026-11-04"].excerpt
    # roam: link counts as linked.
    assert by_date["2026-11-02"].linked is True
    # Empty topic section is skipped.
    assert "2026-11-05" not in by_date


def test_timeline_skips_agent_sections(access):
    excerpts = [e.excerpt for e in access.timeline("ALAB")]
    assert not any("trending" in x for x in excerpts)
    keep_all = VaultAccess(access.root, refresh_interval=0, skip_sections=set())
    assert any("trending" in e.excerpt for e in keep_all.timeline("ALAB"))


def test_timeline_since(access):
    entries = access.timeline("Acoustics Lab", since=date(2026, 11, 3))
    assert [e.date for e in entries] == ["2026-11-04"]


# ------------------------------------------------------------- context pack


def test_context_pack_for_node(access):
    pack = access.context_pack("ALAB")
    assert pack.startswith("# Vault context: Acoustics Lab")
    assert f"[[id:{ACOUSTICS_ID}][Acoustics Lab]]" in pack
    assert "## Recent journal mentions" in pack
    assert "2026-11-04 › ALAB" in pack
    assert "## Links out" in pack and "Drawings to Acoustics" in pack


def test_context_pack_respects_budget(access):
    pack = access.context_pack("Acoustics Lab", budget_chars=300)
    assert len(pack) <= 300 + 100  # budget plus the trailing notice


def test_context_pack_falls_back_to_search(access):
    pack = access.context_pack("dodecahedron source")
    assert "No single node matched" in pack
    assert "Acoustics Lab" in pack


def test_context_pack_no_match(access):
    assert "No vault notes match" in access.context_pack("zzzz-qqqq")


# ------------------------------------------------------------------ privacy


def test_privacy_rules_drop_private_notes(vault):
    access = VaultAccess(vault, privacy=PrivacyRules(tags=["private"]), refresh_interval=0)
    assert access.resolve("Secret Project") is None
    assert all(h.node.path != "projects/secret.org" for h in access.search("budget numbers"))
    assert access.private_count == 1
    assert "Secret Project" not in access.export_index()


def test_privacy_rules_by_folder(vault):
    access = VaultAccess(vault, privacy=PrivacyRules(tags=[], dirs=["journal"]), refresh_interval=0)
    assert access.timeline("Acoustics Lab") == []


# ------------------------------------------------------------------ refresh


def test_refresh_picks_up_new_and_changed_files(vault, access):
    assert access.resolve("Brand New") is None
    p = vault / "projects/new_note.org"
    p.write_text(":PROPERTIES:\n:ID: ffff-7777\n:END:\n#+title: Brand New\n", encoding="utf-8")
    future = time.time() + 5
    os.utime(p, (future, future))
    assert access.resolve("Brand New") is not None


def test_refresh_interval_caches(vault):
    access = VaultAccess(vault, refresh_interval=3600)
    first = access.index
    (vault / "projects/later.org").write_text("#+title: Later\n", encoding="utf-8")
    assert access.index is first


# ------------------------------------------------------------- export index


def test_export_index(access):
    text = access.export_index()
    assert text == access.export_index()  # deterministic
    assert f"| {ACOUSTICS_ID} | Acoustics Lab | projects/acoustics_lab.org |" in text
    assert f"| {SPEC_HEADING_ID} | Details (heading) | projects/spec.org |" in text
    assert "| ALAB |" in text  # aliases column
    assert text.index("## projects") < text.index("## journal")
    assert "old-review.org" not in text  # excluded output dir


# --------------------------------------------------------------- MCP tools


def test_mcp_tools_round_trip(access):
    from fastmcp import Client

    from engineering_hub.mcp import vault as vault_mcp

    vault_mcp.set_access(access)

    async def run():
        async with Client(vault_mcp.mcp) as client:
            names = {t.name for t in await client.list_tools()}
            assert names == {
                "search", "passages", "get", "neighbors", "timeline", "context",
                "unlinked_mentions", "status",
            }
            hits = json.loads((await client.call_tool("search", {"query": "Acoustics Lab"})).data)
            assert hits[0]["id"] == ACOUSTICS_ID
            node = json.loads((await client.call_tool("get", {"ref": "ALAB"})).data)
            assert node["title"] == "Acoustics Lab"
            ctx = (await client.call_tool("context", {"topic": "ALAB"})).data
            assert "Recent journal mentions" in ctx
            tl = json.loads((await client.call_tool("timeline", {"ref": "ALAB"})).data)
            assert tl[0]["date"] == "2026-11-04"
            um = json.loads(
                (await client.call_tool("unlinked_mentions", {"ref": "projects/spec.org"})).data
            )
            assert um[0]["target"]["title"] == "Acoustics Lab"
            missing = (await client.call_tool("get", {"ref": "nope"})).data
            assert "No vault node matches" in missing

    try:
        asyncio.run(run())
    finally:
        vault_mcp.set_access(None)
