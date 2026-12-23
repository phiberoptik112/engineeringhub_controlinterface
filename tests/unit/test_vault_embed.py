"""Tests for vault embeddings: vectors in vault.db, hybrid search, embedder, agent tool."""

from __future__ import annotations

import asyncio
import json
import math
import os
import re
import time

import pytest

from engineering_hub.llm.profiles import PrivacyRules
from engineering_hub.vault import store as store_mod
from engineering_hub.vault.access import VaultAccess
from engineering_hub.vault.embed import (
    EmbedderUnavailable,
    OllamaVaultEmbedder,
    embedder_from_settings,
)
from engineering_hub.vault.index import VaultIndex
from engineering_hub.vault.store import VaultStore
from tests.unit.vault_fixtures import make_vault

# Words that mean the same thing share a dimension; everything else is hashed.
CONCEPTS = [
    {"loudspeaker", "speaker", "speakers", "driver", "drivers", "transducer"},
    {"dodecahedron", "omnidirectional"},
    {"budget", "money", "cost", "numbers"},
    {"drawings", "blueprints", "plans"},
]
DIM = 64


class FakeEmbedder:
    """Deterministic bag-of-concepts embedder; counts calls."""

    model = "fake-embed"

    def __init__(self, fail: bool = False) -> None:
        self.fail = fail
        self.doc_calls = 0
        self.query_calls = 0
        self.embedded: list[str] = []

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * DIM
        for w in re.findall(r"[a-z]+", text.lower()):
            slot = next((i for i, c in enumerate(CONCEPTS) if w in c), None)
            if slot is None:
                slot = len(CONCEPTS) + sum(map(ord, w)) % (DIM - len(CONCEPTS))
            v[slot] += 1.0
        return v

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if self.fail:
            raise EmbedderUnavailable("ollama down")
        self.doc_calls += 1
        self.embedded.extend(texts)
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        if self.fail:
            raise EmbedderUnavailable("ollama down")
        self.query_calls += 1
        return self._vec(text)


EXTRA = {
    "projects/horn.org": """:PROPERTIES:
:ID:       hhhh-0001
:END:
#+title: Horn Study

* Notes
The compression driver needs a smaller throat.
""",
    "projects/secret.org": """:PROPERTIES:
:ID:       eeee-6666
:END:
#+title: Secret Project
#+filetags: :private:

The loudspeaker budget is private.
""",
}


@pytest.fixture
def vault(tmp_path):
    root = make_vault(tmp_path / "vault")
    for rel, text in EXTRA.items():
        (root / rel).write_text(text, encoding="utf-8")
    return root


def _touch(path, text):
    path.write_text(text, encoding="utf-8")
    future = time.time() + 5
    os.utime(path, (future, future))


def _access(vault, **kw):
    kw.setdefault("embedder", FakeEmbedder())
    kw.setdefault("refresh_interval", 0)
    # The fake embedder's cosines are lower than nomic's; scale the threshold.
    kw.setdefault("min_similarity", 0.3)
    return VaultAccess(vault, **kw)


# ------------------------------------------------------------------ store


def test_embed_pending_embeds_each_text_once(vault):
    store = VaultStore()
    store.sync(VaultIndex.build(vault))
    emb = FakeEmbedder()
    n = store.embed_pending(emb, batch_size=3)
    total = store.stats()["chunks"]
    assert n > 0 and store.embedded_count(emb.model) == total
    assert store.embed_pending(emb) == 0
    # Title and heading path go in with the text.
    assert any(t.startswith("Horn Study › Notes\n") for t in emb.embedded)


def test_vectors_survive_rebuild_and_only_changed_text_is_embedded(vault, tmp_path, monkeypatch):
    db = tmp_path / "vault.db"
    emb = FakeEmbedder()
    store = VaultStore(db)
    store.sync(VaultIndex.build(vault))
    store.embed_pending(emb)

    monkeypatch.setattr(store_mod, "SCHEMA_VERSION", "999")
    again = VaultStore(db)
    assert again.sync(VaultIndex.build(vault)).rebuilt
    assert again.pending_embeddings(emb.model) == []

    _touch(vault / "projects/horn.org", EXTRA["projects/horn.org"] + "* More\nA new section.\n")
    again.sync(VaultIndex.build(vault))
    pending = again.pending_embeddings(emb.model)
    assert [t.split("\n", 1)[0] for _, t in pending] == ["Horn Study › More"]


def test_orphan_vectors_are_pruned(vault):
    store = VaultStore()
    store.sync(VaultIndex.build(vault))
    store.embed_pending(FakeEmbedder())
    before = store.stats()["vectors"]
    (vault / "projects/horn.org").unlink()
    store.sync(VaultIndex.build(vault))
    assert store.stats()["vectors"] == before - 1


def test_vector_search_filters_private(vault):
    store = VaultStore()
    store.sync(VaultIndex.build(vault), private={"projects/secret.org"})
    emb = FakeEmbedder()
    store.embed_pending(emb)
    q = emb.embed_query("loudspeaker money")
    assert all(h.path != "projects/secret.org" for h in store.vector_search(q, emb.model))
    assert any(
        h.path == "projects/secret.org"
        for h in store.vector_search(q, emb.model, include_private=True)
    )
    assert store.vector_search(q, "other-model") == []
    assert store.vector_search([1.0, 0.0], emb.model) == []  # wrong dimension


# ----------------------------------------------------------------- access


def test_semantic_mode_finds_synonyms_lexical_misses(vault):
    # secret.org says "loudspeaker" (a synonym too); hide it to keep one answer.
    access = _access(vault, privacy=PrivacyRules(tags=["private"]))
    access.embed()
    assert access.search("transducer", mode="lexical") == []
    hits = access.search("transducer", mode="semantic")
    assert hits and hits[0].node.path == "projects/horn.org"


def test_hybrid_labels_and_auto_mode(vault):
    access = _access(vault)
    access.embed()
    hits = access.search("compression driver", mode="hybrid")
    top = hits[0]
    assert top.node.path == "projects/horn.org" and top.via == "both"
    assert {h.via for h in hits} <= {"words", "meaning", "both"}
    assert access.search("compression driver")[0].via == "both"  # auto == hybrid now
    assert "via" in top.to_dict()


def test_auto_is_lexical_until_embedded(vault):
    emb = FakeEmbedder()
    access = _access(vault, embedder=emb)
    hits = access.search("compression driver")
    assert hits and hits[0].via is None
    assert emb.query_calls == 0  # nothing embedded yet: no query embedding


def test_unrelated_query_has_no_semantic_hits(vault):
    access = _access(vault, min_similarity=0.5)
    access.embed()
    assert access.search("zebra quantum", mode="semantic") == []


def test_passages_hybrid_and_privacy(vault):
    access = _access(vault, privacy=PrivacyRules(tags=["private"]))
    access.embed()
    found = access.passages("transducer", mode="semantic")
    assert found and found[0][0].path == "projects/horn.org"
    assert all(n.path != "projects/secret.org" for n, _ in access.passages("loudspeaker"))
    fused = access.passages("compression driver", mode="hybrid")
    assert fused[0][0].path == "projects/horn.org"
    assert all(c.score <= 2.0 for _, c in fused)  # fused scores, not BM25


def test_bad_mode_rejected(vault):
    with pytest.raises(ValueError):
        _access(vault).search("x", mode="fuzzy")


def test_background_embedding(vault):
    access = _access(vault, embed_in_background=True)
    access.index  # noqa: B018 - sync starts the thread
    access.wait_for_embeddings(10)
    status = access.semantic_status()
    assert status["embedded"] == status["chunks"] and status["error"] is None

    _touch(vault / "projects/new.org", "#+title: New\nloudspeaker cabinet\n")
    access.index  # noqa: B018
    access.wait_for_embeddings(10)
    assert access.semantic_status()["embedded"] == access.semantic_status()["chunks"]


def test_embedder_failure_falls_back_to_lexical(vault):
    good = FakeEmbedder()
    access = _access(vault, embedder=good)
    access.embed()
    good.fail = True
    hits = access.search("compression driver")
    assert hits and hits[0].via is None  # lexical result, no exception
    assert access.embed_error

    down = _access(vault, embedder=FakeEmbedder(fail=True), embed_in_background=True)
    down.index  # noqa: B018
    down.wait_for_embeddings(10)
    assert "ollama down" in down.semantic_status()["error"]


def test_no_embedder_status(vault):
    access = VaultAccess(vault, refresh_interval=0)
    assert access.semantic_status()["enabled"] is False
    with pytest.raises(RuntimeError):
        access.embed()


# --------------------------------------------------------------- embedder


class _Resp:
    def __init__(self, status, payload=None, text=""):
        self.status_code = status
        self._payload = payload or {}
        self.text = text or json.dumps(self._payload)

    def json(self):
        return self._payload


def test_ollama_embedder_batches_with_nomic_prefixes(monkeypatch):
    calls = []

    def post(url, json, timeout):  # noqa: A002 - mirrors requests.post
        calls.append((url, json))
        return _Resp(200, {"embeddings": [[0.1, 0.2]] * len(json["input"])})

    monkeypatch.setattr("engineering_hub.vault.embed.requests.post", post)
    emb = OllamaVaultEmbedder(model="nomic-embed-text")
    assert emb.embed_documents(["a", "b"]) == [[0.1, 0.2], [0.1, 0.2]]
    assert calls[0][0].endswith("/api/embed")
    assert calls[0][1]["input"] == ["search_document: a", "search_document: b"]
    emb.embed_query("q")
    assert calls[1][1]["input"] == ["search_query: q"]
    assert OllamaVaultEmbedder(model="all-minilm").doc_prefix == ""


def test_ollama_embedder_falls_back_to_old_api(monkeypatch):
    def post(url, json, timeout):  # noqa: A002
        if url.endswith("/api/embed"):
            return _Resp(404, text="404 page not found")
        return _Resp(200, {"embedding": [1.0, 0.0]})

    monkeypatch.setattr("engineering_hub.vault.embed.requests.post", post)
    emb = OllamaVaultEmbedder()
    assert emb.embed_documents(["a", "b"]) == [[1.0, 0.0], [1.0, 0.0]]
    assert emb._batch_api is False


def test_ollama_embedder_missing_model(monkeypatch):
    monkeypatch.setattr(
        "engineering_hub.vault.embed.requests.post",
        lambda url, json, timeout: _Resp(404, text='{"error":"model not found"}'),
    )
    with pytest.raises(EmbedderUnavailable, match="ollama pull"):
        OllamaVaultEmbedder().embed_query("x")


def test_embedder_from_settings_env_switch(monkeypatch):
    class S:
        ollama_embed_model = "mxbai-embed-large"
        ollama_host = "http://h:1"

    emb = embedder_from_settings(S())
    assert emb.model == "mxbai-embed-large" and emb.host == "http://h:1"
    monkeypatch.setenv("ENGINEERING_HUB_VAULT_EMBED", "0")
    assert embedder_from_settings(S()) is None


# ----------------------------------------------------------- integrations


def test_mcp_status_and_mode(vault):
    from fastmcp import Client

    from engineering_hub.mcp import vault as vault_mcp

    access = _access(vault, privacy=PrivacyRules(tags=["private"]))
    access.embed()
    vault_mcp.set_access(access)

    async def run():
        async with Client(vault_mcp.mcp) as client:
            st = json.loads((await client.call_tool("status", {})).data)
            assert st["semantic"]["embedded"] == st["passages"]
            hits = json.loads(
                (await client.call_tool("search", {"query": "transducer", "mode": "semantic"})).data
            )
            assert hits[0]["path"] == "projects/horn.org"

    try:
        asyncio.run(run())
    finally:
        vault_mcp.set_access(None)


def test_search_vault_agent_tool(vault, tmp_path):
    from engineering_hub.agents.tools import TOOL_REGISTRY, ToolContext
    from engineering_hub.mcp import vault as vault_mcp

    vault_mcp.set_access(_access(vault))
    try:
        tool = TOOL_REGISTRY["search_vault"]
        ctx = ToolContext(corpus_service=None, memory_service=None, output_dir=tmp_path)
        out = tool.handler({"query": "compression driver"}, ctx)
        assert "Horn Study" in out and "[[id:hhhh-0001]" in out
        assert "> The compression driver needs a smaller throat." in out
        assert tool.handler({"query": "x", "since": "nope"}, ctx).startswith("since must")
    finally:
        vault_mcp.set_access(None)


def test_agents_with_memory_also_get_vault():
    from engineering_hub.agents.registry import DEFAULT_AGENT_CONFIGS

    for cfg in DEFAULT_AGENT_CONFIGS.values():
        if "search_memory" in cfg.tools:
            assert "search_vault" in cfg.tools, cfg.agent_type


def test_journal_capture_into_memory_is_off_by_default():
    from engineering_hub.config.settings import Settings
    from engineering_hub.orchestration.orchestrator import Orchestrator

    assert Settings().memory_capture_journal is False

    class Memory:
        def __getattr__(self, name):
            raise AssertionError(f"memory touched: {name}")

    orch = Orchestrator.__new__(Orchestrator)
    orch.memory_service = Memory()
    orch.settings = Settings(use_org_mode=True)
    orch._capture_journal_entries()  # returns before reading journals or memory


def test_cosine_sanity():
    e = FakeEmbedder()
    a, b = e.embed_query("speaker"), e.embed_query("transducer")
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    assert math.isclose(dot / (math.sqrt(sum(x * x for x in a)) ** 2), 1.0)


def test_vector_cache_sees_other_processes(vault, tmp_path):
    """A long-running server must see vectors another process wrote to vault.db."""
    db = tmp_path / "vault.db"
    server = _access(vault, db_path=db, privacy=PrivacyRules(tags=["private"]))
    server.embed(limit=1)  # newest passage only: horn.org is not embedded yet
    assert server.search("transducer", mode="semantic") == []

    cli = _access(vault, db_path=db)
    cli.embed()  # e.g. `engineering-hub vault embed` in a terminal
    hits = server.search("transducer", mode="semantic")
    assert hits and hits[0].node.path == "projects/horn.org"

