"""Tests for vault health metrics."""

from __future__ import annotations

import json

import pytest

from engineering_hub.vault.health import compute_health, render_health_markdown, save_snapshot
from engineering_hub.vault.index import VaultIndex
from tests.unit.vault_fixtures import make_vault


@pytest.fixture
def health(tmp_path):
    return compute_health(VaultIndex.build(make_vault(tmp_path)), large_note_tokens=50)


def test_counts(health):
    assert health.notes == 5
    assert health.notes_by_kind == {"project": 3, "journal": 2}
    assert health.edges == 2
    # journal/2026-11-03.org and projects/spec.org (its only links are broken)
    assert health.orphans == 2
    assert health.orphans_by_kind == {"journal": 1, "project": 1}
    assert health.largest_component == 3


def test_link_problems(health):
    assert [d["target"] for d in health.dead_id_links] == ["dead-0000"]
    assert health.unresolved_roam_links == {"Missing Note": 1}
    assert health.absolute_file_links == 1
    assert health.malformed_filetags == ["projects/spec.org"]
    assert health.markdown_heading_lines == 1
    assert health.notes_without_id == ["journal/2026-11-03.org"]


def test_hubs_and_mentions(health):
    assert health.hubs[0]["path"] == "projects/acoustics_lab.org"
    assert health.hubs[0]["in_links"] == 1
    targets = {r["target"] for r in health.unlinked_mentions_by_target}
    assert "projects/acoustics_lab.org" in targets
    assert health.journal_link_rate_by_month == {"2026-11": {"journals": 2, "linking": 1}}


def test_large_notes_threshold(health):
    assert all(r["approx_tokens"] >= 50 for r in health.large_notes)
    assert health.large_notes


def test_render_and_json_roundtrip(health, tmp_path):
    text = render_health_markdown(health)
    assert "5 notes, 2 note-to-note links" in text
    assert "Dead id links (1)" in text
    assert "Markdown-style heading lines" in text
    data = json.loads(health.to_json())
    assert data["notes"] == 5

    path = save_snapshot(health, tmp_path / "snaps")
    assert path.name == f"{health.generated_at[:10]}.json"
    assert json.loads(path.read_text())["edges"] == 2
    assert not list((tmp_path / "snaps").glob("*.tmp"))


def test_empty_vault(tmp_path):
    h = compute_health(VaultIndex.build(tmp_path))
    assert h.notes == 0 and h.edges == 0 and h.largest_component == 0
    assert render_health_markdown(h).startswith("# Vault health")
