"""FastMCP sub-server exposing read-only org-roam vault tools.

Thin MCP layer over :class:`engineering_hub.vault.access.VaultAccess`.  Mounted
into the engineering-brain server under the ``vault`` namespace, so clients
(Claude Code, Claude Desktop, Cursor) see ``vault_search``, ``vault_get``,
``vault_passages``, ``vault_neighbors``, ``vault_timeline``, ``vault_context``
and ``vault_unlinked_mentions``.

Privacy: MCP callers are usually cloud models, so notes matching
``llm_privacy`` (``llm_private_tags`` / ``llm_private_dirs``) are always left
out, exactly as for cloud model profiles.

The vault root is the parent of ``org_journal_dir`` (the same default the
``engineering-hub vault`` commands use), overridable with the
``ENGINEERING_HUB_VAULT_ROOT`` environment variable.  The search cache lives in
``<workspace>/.journaler/vault.db`` (``ENGINEERING_HUB_VAULT_DB`` overrides it);
deleting it is safe, it is rebuilt on the next call.

With ``llm_privacy.local_labels: true`` only passages a local model has cleared
(``engineering-hub vault label``) are returned.

Semantic search: passages are embedded locally with Ollama (``ollama.embed_model``,
default ``nomic-embed-text``) on a background thread after each sync, and
search becomes hybrid once they are.  ``ENGINEERING_HUB_VAULT_EMBED=0`` turns
it off.  If Ollama isn't running, search stays full-text.

Nothing here edits notes.
"""

from __future__ import annotations

import json
import os
from datetime import date
from pathlib import Path
from typing import Any

from fastmcp import FastMCP

from engineering_hub.vault.access import VaultAccess

mcp = FastMCP(
    name="vault",
    instructions=(
        "Read-only tools over the user's org-roam engineering vault (daily journals, "
        "project notes, references). Start with vault_context for a topic, or "
        "vault_search to find nodes, vault_passages for text to answer from. "
        "Results carry org-roam IDs: link to a node with [[id:<id>][<title>]]. "
        "Journal text is personal; quote it only to the user."
    ),
)

_access: VaultAccess | None = None


def _vault_root(settings: Any) -> Path:
    env = os.environ.get("ENGINEERING_HUB_VAULT_ROOT")
    if env:
        return Path(env).expanduser()
    return Path(settings.org_journal_dir).expanduser().parent


def vault_db_path(settings: Any) -> Path:
    """Where the ``vault.db`` cache lives: ``<workspace>/.journaler/vault.db``."""
    env = os.environ.get("ENGINEERING_HUB_VAULT_DB")
    if env:
        return Path(env).expanduser()
    return Path(settings.journaler_state_dir).expanduser() / "vault.db"


def get_access() -> VaultAccess:
    """The process-wide :class:`VaultAccess`, created from config on first use."""
    global _access
    if _access is None:
        from engineering_hub.config.loader import find_config_file
        from engineering_hub.config.settings import Settings
        from engineering_hub.llm.profiles import PrivacyRules

        config_path = find_config_file()
        settings = Settings.from_yaml(config_path) if config_path else Settings()
        privacy = PrivacyRules(
            tags=list(settings.llm_private_tags or []),
            dirs=list(settings.llm_private_dirs or []),
        )
        from engineering_hub.vault.cloud_view import label_key, labels_on
        from engineering_hub.vault.embed import embedder_from_settings

        _access = VaultAccess(
            _vault_root(settings),
            privacy=privacy,
            db_path=vault_db_path(settings),
            embedder=embedder_from_settings(settings),
            embed_in_background=True,
            cleared_by=label_key(settings) if labels_on(settings) else None,
        )
    return _access


def set_access(access: VaultAccess | None) -> None:
    """Swap the shared instance (tests, or a host that builds its own)."""
    global _access
    _access = access


def _since(value: str | None) -> date | None:
    if not value:
        return None
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"since must be YYYY-MM-DD, got {value!r}") from exc


def _dump(obj: Any) -> str:
    return json.dumps(obj, indent=2, ensure_ascii=False)


@mcp.tool
def search(
    query: str,
    kind: str | None = None,
    since: str | None = None,
    tags: list[str] | None = None,
    limit: int = 10,
    mode: str = "auto",
) -> str:
    """Find vault nodes by title, alias, tag, body text and meaning.

    mode: auto (hybrid once passages are embedded, else full-text) | hybrid |
    lexical (exact words, names, acronyms) | semantic (same idea, other words).
    kind: journal | project | reference | root | agent | other.
    since: YYYY-MM-DD, journals on or after that date only.
    Returns JSON hits with id, title, path, org link, score, a snippet and, in
    hybrid mode, via: words | meaning | both."""
    hits = get_access().search(
        query, kind=kind, since=_since(since), tags=tags, limit=limit, mode=mode
    )
    if not hits:
        return f"No vault nodes match {query!r}."
    return _dump([h.to_dict() for h in hits])


@mcp.tool
def passages(
    query: str,
    kind: str | None = None,
    since: str | None = None,
    limit: int = 8,
    mode: str = "auto",
) -> str:
    """The best-matching passages (heading-sized chunks of text) for a query.

    Use this when you need the actual text to answer from, rather than which
    nodes exist. At most two passages per note. Each carries the node's ID and
    org link, the heading path and the 1-based line it starts on.
    mode: auto | hybrid | lexical | semantic, as for vault_search."""
    found = get_access().passages(
        query, kind=kind, since=_since(since), limit=limit, mode=mode
    )
    if not found:
        return f"No vault passages match {query!r}."
    return _dump(
        [
            {**node.to_dict(), "section": c.heading, "line": c.line + 1, "text": c.text}
            for node, c in found
        ]
    )


@mcp.tool
def get(ref: str, max_chars: int = 12000) -> str:
    """Read one node by org-roam ID, path, title or alias (heading nodes too).

    Returns JSON with the node's text (links shown as their visible text),
    top-level headings, outgoing links and backlinks."""
    node = get_access().get(ref, max_chars=max_chars)
    if node is None:
        return f"No vault node matches {ref!r}. Try vault_search."
    return _dump(node)


@mcp.tool
def neighbors(ref: str) -> str:
    """Outgoing links and backlinks of a node, as JSON lists of nodes."""
    nb = get_access().neighbors(ref)
    if nb is None:
        return f"No vault node matches {ref!r}. Try vault_search."
    out, inc = nb
    return _dump({"links_out": out, "backlinks": inc})


@mcp.tool
def timeline(ref: str, since: str | None = None, limit: int = 20) -> str:
    """Journal sections that link to or name a node, newest first.

    A journal heading such as "** Resonance" counts when "Resonance" is the
    node's title or alias, so this works before any links are added.
    since: YYYY-MM-DD."""
    entries = get_access().timeline(ref, since=_since(since), limit=limit)
    if not entries:
        return f"No journal sections mention {ref!r}."
    return _dump([e.to_dict() for e in entries])


@mcp.tool
def context(topic: str, budget_chars: int = 24000, since: str | None = None) -> str:
    """Markdown context pack on a topic: the node, its recent journal mentions,
    passages elsewhere that name it, and summaries of linked notes, within
    budget_chars. When topic is not a node name, the best-matching passages.
    Use this first when you need background on a project or person the user
    mentions."""
    return get_access().context_pack(topic, budget_chars=budget_chars, since=_since(since))


@mcp.tool
def unlinked_mentions(ref: str, limit: int = 30) -> str:
    """Places in one note that name another node's title or alias without
    linking it: candidate links for a linking pass. Returns JSON."""
    access = get_access()
    found = access.resolve(ref)
    if not found:
        return f"No vault node matches {ref!r}. Try vault_search."
    note = found[0]
    idx = access.index
    out = []
    for m in idx.unlinked_mentions(src=note.path)[:limit]:
        target = idx.notes.get(m.target)
        out.append(
            {
                "line": m.line + 1,
                "term": m.term,
                "context": m.context,
                "target": access.ref(target).to_dict() if target else {"path": m.target},
            }
        )
    return _dump(out) if out else f"No unlinked mentions in {note.path}."


@mcp.tool
def status() -> str:
    """Index status: notes, passages, how many are embedded for semantic search,
    and the last embedding error (for example Ollama not running). JSON."""
    access = get_access()
    stats = access.store.stats()
    return _dump(
        {
            "root": str(access.root),
            "files": stats["files"],
            "private_files_hidden": stats["private_files"],
            "passages": stats["chunks"],
            "synced_at": stats["synced_at"],
            "semantic": access.semantic_status(),
        }
    )
