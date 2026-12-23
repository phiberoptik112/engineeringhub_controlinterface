"""Tests for VaultStore (vault.db): chunking, incremental sync, FTS search."""

from __future__ import annotations

import os
import sqlite3
import time
from datetime import date

import pytest

from engineering_hub.llm.profiles import PrivacyRules
from engineering_hub.vault import store as store_mod
from engineering_hub.vault.access import VaultAccess
from engineering_hub.vault.index import VaultIndex, parse_org_file
from engineering_hub.vault.store import VaultStore, chunk_note, fts_query, fts_terms
from tests.unit.vault_fixtures import ACOUSTICS_ID, SPEC_HEADING_ID, make_vault

JOURNAL = """#+title: 2026-11-04

* Today's Notes
** Resonance
measured the dodecahedron today.
:PROPERTIES:
:NOT_TEXT: x
:END:
** Empty topic

* Morning Briefing
Agent wrote: Resonance is trending this week.
** Nested under briefing
also agent text
"""

SECRET = """:PROPERTIES:
:ID:       eeee-6666
:END:
#+title: Secret Project
#+filetags: :private:

Acoustics Lab budget numbers.
"""


def _touch(path, text):
    path.write_text(text, encoding="utf-8")
    future = time.time() + 5
    os.utime(path, (future, future))


@pytest.fixture
def vault(tmp_path):
    root = make_vault(tmp_path / "vault")
    (root / "journal/2026-11-04.org").write_text(JOURNAL, encoding="utf-8")
    (root / "projects/secret.org").write_text(SECRET, encoding="utf-8")
    return root


def _index(root):
    return VaultIndex.build(root)


# ----------------------------------------------------------------- chunking


def test_chunk_note_skips_agent_sections_and_drawers(vault):
    note = parse_org_file(vault / "journal/2026-11-04.org", "journal/2026-11-04.org")
    chunks = chunk_note(note)
    assert [c.heading for c in chunks] == ["Today's Notes › Resonance"]
    assert chunks[0].text == "measured the dodecahedron today."
    assert chunks[0].lines == [4]


def test_chunk_note_attributes_heading_ids(vault):
    note = parse_org_file(vault / "projects/spec.org", "projects/spec.org")
    by_heading = {c.heading: c for c in chunk_note(note)}
    assert by_heading["Details"].node_id == SPEC_HEADING_ID
    assert by_heading["Intro"].node_id == "cccc-3333"  # falls back to the file ID
    # src block text is kept, the #+begin/#+end lines are not
    assert "print(" in by_heading["Details"].text
    assert "#+begin_src" not in by_heading["Details"].text


def test_chunk_note_splits_long_sections(vault, tmp_path):
    long = "#+title: Long\n* Big\n" + "\n".join(f"word{i} " * 30 for i in range(30))
    p = tmp_path / "long.org"
    p.write_text(long, encoding="utf-8")
    chunks = chunk_note(parse_org_file(p, "long.org"))
    assert len(chunks) > 2
    assert all(c.heading == "Big" for c in chunks)


def test_fts_query_quotes_terms():
    assert fts_terms('The "T-S" params of a driver') == ["t", "s", "params", "driver"]
    assert fts_query(["a\"b", "c"]) == '"a""b" OR "c"'


# --------------------------------------------------------------------- sync


def test_sync_is_incremental(vault):
    store = VaultStore()
    first = store.sync(_index(vault))
    assert first.rebuilt and first.added == first.files == 7
    again = store.sync(_index(vault))
    assert not again.changed

    _touch(vault / "projects/dla_tool.org", "#+title: Drawings to Acoustics\n* Purpose\nNew text.")
    (vault / "journal/2026-11-03.org").unlink()
    _touch(vault / "projects/added.org", "#+title: Added\nhello there\n")
    st = store.sync(_index(vault))
    assert (st.added, st.updated, st.removed, st.rebuilt) == (1, 1, 1, False)
    assert [h.path for h in store.search("new text")][:1] == ["projects/dla_tool.org"]
    assert all(h.path != "journal/2026-11-03.org" for h in store.search("Spec Draft came up"))
    rows = store.conn.execute("SELECT COUNT(*) FROM chunks_fts").fetchone()[0]
    assert rows == store.conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]


def test_sync_persists_to_disk(vault, tmp_path):
    db = tmp_path / "state" / "vault.db"
    VaultStore(db).sync(_index(vault))
    reopened = VaultStore(db)
    st = reopened.sync(_index(vault))
    assert not st.changed
    assert reopened.stats()["files"] == 7
    assert sqlite3.connect(db).execute("SELECT COUNT(*) FROM nodes").fetchone()[0] >= 5


def test_sync_rebuilds_on_schema_or_root_change(vault, tmp_path, monkeypatch):
    db = tmp_path / "vault.db"
    VaultStore(db).sync(_index(vault))
    monkeypatch.setattr(store_mod, "SCHEMA_VERSION", "999")
    assert VaultStore(db).sync(_index(vault)).rebuilt

    other = make_vault(tmp_path / "other")
    st = VaultStore(db).sync(_index(other))
    assert st.rebuilt
    assert VaultStore(db).stats()["files"] == 5


def test_privacy_flag_changes_without_rebuild(vault):
    store = VaultStore()
    store.sync(_index(vault))
    assert any(h.path == "projects/secret.org" for h in store.search("budget"))
    st = store.sync(_index(vault), private={"projects/secret.org"})
    assert not st.rebuilt
    assert not any(h.path == "projects/secret.org" for h in store.search("budget"))
    assert any(
        h.path == "projects/secret.org" for h in store.search("budget", include_private=True)
    )


# ------------------------------------------------------------------- search


def test_search_stems_and_ranks_names_first(vault):
    store = VaultStore()
    store.sync(_index(vault))
    assert store.search("measuring dodecahedrons")[0].path == "journal/2026-11-04.org"
    top = store.search("Acoustics Lab")[0]
    assert top.path == "projects/acoustics_lab.org"


def test_search_filters(vault):
    store = VaultStore()
    store.sync(_index(vault))
    assert all(h.kind == "journal" for h in store.search("acoustics", kind="journal"))
    assert all(h.jday >= "2026-11-03" for h in store.search("acoustics", since=date(2026, 11, 3)))
    assert store.search("the of and") == []
    excluded = store.search("acoustics", exclude_paths=["projects/acoustics_lab.org"])
    assert excluded and all(h.path != "projects/acoustics_lab.org" for h in excluded)


def test_agent_sections_not_searchable(vault):
    store = VaultStore()
    store.sync(_index(vault))
    assert store.search("trending") == []


# ------------------------------------------------------------- with access


def test_access_uses_db_file_and_syncs_incrementally(vault, tmp_path):
    db = tmp_path / "vault.db"
    access = VaultAccess(vault, refresh_interval=0, db_path=db)
    assert access.search("Acoustics Lab")[0].node.id == ACOUSTICS_ID
    assert access.last_sync.rebuilt

    later = VaultAccess(vault, refresh_interval=0, db_path=db)
    later.index  # noqa: B018 - triggers the sync
    assert not later.last_sync.changed

    _touch(vault / "projects/new.org", "#+title: Brand New\nresonator tuning\n")
    hits = later.search("resonator")
    assert hits and hits[0].node.path == "projects/new.org"
    assert later.last_sync.added == 1


def test_access_passages_and_context_mentions(vault):
    access = VaultAccess(vault, refresh_interval=0)
    found = access.passages("dodecahedron")
    assert {n.path for n, _ in found} >= {"projects/acoustics_lab.org", "journal/2026-11-04.org"}
    pack = access.context_pack("Acoustics Lab")
    elsewhere = pack.split("## Mentioned elsewhere", 1)[1].split("\n## ", 1)[0]
    # spec.org names "Acoustics Lab"; dla_tool.org only shares the stem "acoustic".
    assert "projects/spec.org" in elsewhere
    assert "projects/dla_tool.org" not in elsewhere
    assert "> Mentions Acoustics Lab without linking." in elsewhere


def test_access_privacy_applies_to_store(vault):
    access = VaultAccess(vault, privacy=PrivacyRules(tags=["private"]), refresh_interval=0)
    assert all(n.path != "projects/secret.org" for n, _ in access.passages("budget numbers"))
    assert access.store.stats()["private_files"] == 1


def test_explicit_sync_rebuild(vault):
    access = VaultAccess(vault, refresh_interval=3600)
    access.index  # noqa: B018
    assert access.sync(rebuild=True).rebuilt
    assert not access.sync().changed


def test_include_private_keeps_flags_in_shared_db(vault, tmp_path):
    db = tmp_path / "vault.db"
    rules = PrivacyRules(tags=["private"])
    VaultAccess(vault, privacy=rules, refresh_interval=0, db_path=db).index  # noqa: B018
    sees_all = VaultAccess(
        vault, privacy=rules, refresh_interval=0, db_path=db, include_private=True
    )
    assert any(n.path == "projects/secret.org" for n, _ in sees_all.passages("budget numbers"))
    assert sees_all.resolve("Secret Project") is not None
    # The shared cache still marks the note private for other callers.
    assert VaultStore(db).stats()["private_files"] == 1
    hidden = VaultAccess(vault, privacy=rules, refresh_interval=0, db_path=db)
    assert all(n.path != "projects/secret.org" for n, _ in hidden.passages("budget numbers"))
