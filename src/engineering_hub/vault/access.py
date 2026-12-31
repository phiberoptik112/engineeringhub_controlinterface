"""One read API over the org-roam vault for agents, MCP tools and the CLI.

:class:`VaultAccess` wraps a :class:`~engineering_hub.vault.index.VaultIndex` and
answers the questions agents ask of a knowledge base:

- ``get``          one node (file or heading) with its text and links
- ``search``       titles, aliases, tags and body text, ranked
- ``neighbors``    outgoing links and backlinks, with titles
- ``timeline``     journal sections that link to or name a node, newest first
- ``context_pack`` a bounded markdown bundle on a topic, built from the above
- ``export_index`` the flat ``INDEX.md`` table agents can grep without tools

Every result carries node IDs so callers can cite and link back with
``[[id:...][title]]``.

The in-memory graph is rebuilt automatically when any ``.org`` file changes
(checked at most every ``refresh_interval`` seconds), and the
:class:`~engineering_hub.vault.store.VaultStore` (``vault.db``: chunks with an
FTS5 index) is synced incrementally at the same moment.  Search and the
passage sections of context packs come from the store.  Without a *db_path*
the store lives in memory and is built on first use.

When *privacy* rules are given, private notes are dropped before anything is
returned, which is what the MCP layer does because its callers are cloud models.
``include_private=True`` keeps them visible to this caller while still flagging
them in ``vault.db``.

Never edits notes.  Pure standard library apart from the package's own modules.
"""

from __future__ import annotations

import logging
import os
import re
import threading
import time
from dataclasses import dataclass, field, replace
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

from engineering_hub.vault.index import (
    DEFAULT_EXCLUDE_DIRS,
    Heading,
    OrgNote,
    VaultIndex,
)
from engineering_hub.vault.librarian import AGENT_HEADINGS, _fold
from engineering_hub.vault.store import ChunkHit, SyncStats, VaultStore, fts_terms

if TYPE_CHECKING:
    from engineering_hub.vault.embed import VaultEmbedder

logger = logging.getLogger(__name__)

# Reciprocal rank fusion constant (the usual 60): how fast lower ranks fade.
RRF_K = 60
# Passages less similar than this to a query are not semantic matches.  nomic
# embeddings of unrelated text reach about 0.6 on a real vault (measured).
DEFAULT_MIN_SIMILARITY = 0.62
SEARCH_MODES = ("auto", "hybrid", "lexical", "semantic")

_WORD_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_+./-]*")
_LINK_RE = re.compile(r"\[\[([^\[\]]+)\](?:\[([^\[\]]*)\])?\]")
_DRAWER_LINE_RE = re.compile(r"^\s*:[A-Za-z_][\w-]*:")
_KEYWORD_LINE_RE = re.compile(r"^\s*#\+")
# Journal sections written by agents (briefings, topic finder, summaries): the
# same list the librarian uses.  Timelines and context packs skip them so
# context comes from the human's own notes, not earlier agent output about them.
AGENT_SECTIONS: frozenset[str] = AGENT_HEADINGS

_STOPWORDS = frozenset(
    "a an and are as at be by for from has have how i in is it its of on or "
    "that the this to was what when where which who why will with".split()
)


class _Privacy(Protocol):
    def is_private(self, note: Any) -> bool: ...


# --------------------------------------------------------------------- models


@dataclass
class NodeRef:
    """A citable pointer to a file node or a heading node."""

    id: str | None
    title: str
    path: str
    kind: str
    heading: str | None = None
    date: str | None = None
    tags: list[str] = field(default_factory=list)
    aliases: list[str] = field(default_factory=list)

    @property
    def link(self) -> str:
        """Org link to this node, or a ``file:`` link when it has no ID."""
        if self.id:
            return f"[[id:{self.id}][{self.title}]]"
        return f"[[file:{self.path}][{self.title}]]"

    def to_dict(self) -> dict[str, Any]:
        d = {
            "id": self.id,
            "title": self.title,
            "path": self.path,
            "kind": self.kind,
            "link": self.link,
        }
        if self.heading:
            d["heading"] = self.heading
        if self.date:
            d["date"] = self.date
        if self.tags:
            d["tags"] = self.tags
        if self.aliases:
            d["aliases"] = self.aliases
        return d


@dataclass
class SearchHit:
    node: NodeRef
    score: float
    snippet: str
    line: int | None = None
    via: str | None = None  # hybrid search: "words", "meaning" or "both"

    def to_dict(self) -> dict[str, Any]:
        d = self.node.to_dict()
        d.update({"score": round(self.score, 3), "snippet": self.snippet})
        if self.line is not None:
            d["line"] = self.line + 1
        if self.via:
            d["via"] = self.via
        return d


@dataclass
class TimelineEntry:
    date: str
    journal: NodeRef
    heading: str | None
    excerpt: str
    linked: bool  # True: explicit link; False: names the node in text or a heading

    def to_dict(self) -> dict[str, Any]:
        return {
            "date": self.date,
            "journal": self.journal.to_dict(),
            "heading": self.heading,
            "linked": self.linked,
            "excerpt": self.excerpt,
        }


# ----------------------------------------------------------------- helpers


def _tokens(text: str) -> list[str]:
    return [t.lower() for t in _WORD_RE.findall(text) if t.lower() not in _STOPWORDS]


def _plain(line: str) -> str:
    """A line with org links reduced to their visible text."""
    return _LINK_RE.sub(lambda m: m.group(2) or m.group(1), line)


def _is_content(line: str) -> bool:
    s = line.strip()
    return bool(s) and not _DRAWER_LINE_RE.match(s) and not _KEYWORD_LINE_RE.match(s)


def _clip(text: str, limit: int) -> str:
    text = text.strip()
    if len(text) <= limit:
        return text
    cut = text[:limit].rsplit(" ", 1)[0]
    return cut + " …"


def _section_bounds(note: OrgNote, line: int) -> tuple[Heading | None, int, int]:
    """Innermost heading containing *line* and its (start, end) line span."""
    owner: Heading | None = None
    for h in note.headings:
        if h.line <= line < h.end_line and (owner is None or h.level > owner.level):
            owner = h
    if owner is None:
        first = note.headings[0].line if note.headings else len(note.lines)
        return None, 0, first
    return owner, owner.line, owner.end_line


def _section_text(note: OrgNote, start: int, end: int, skip_heading: bool = True) -> str:
    lines = note.lines[start + (1 if skip_heading else 0) : end]
    return "\n".join(_plain(ln) for ln in lines if _is_content(ln))


def _hit_key(h: SearchHit) -> tuple[str, str | None]:
    return (h.node.path, h.node.id if h.node.heading else None)


def _fuse(lexical: list[SearchHit], semantic: list[SearchHit], *, key) -> list[SearchHit]:
    """Reciprocal rank fusion of two node rankings.

    Score is ``RRF_K * sum(1 / (RRF_K + rank))`` over the lists a node is in:
    about 2 for first place in both, about 1 for first place in one.
    """
    fused: dict[Any, SearchHit] = {}
    scores: dict[Any, float] = {}
    seen_in: dict[Any, set[str]] = {}
    for label, hits in (("words", lexical), ("meaning", semantic)):
        for rank, h in enumerate(hits, 1):
            k = key(h)
            scores[k] = scores.get(k, 0.0) + RRF_K / (RRF_K + rank)
            seen_in.setdefault(k, set()).add(label)
            fused.setdefault(k, h)  # keep the lexical hit's snippet when in both
    out = []
    for k, h in fused.items():
        via = "both" if len(seen_in[k]) == 2 else next(iter(seen_in[k]))
        out.append(SearchHit(h.node, scores[k], h.snippet, h.line, via))
    out.sort(key=lambda h: (-h.score, h.node.path))
    return out


def _fuse_chunks(lexical: list[ChunkHit], semantic: list[ChunkHit]) -> list[ChunkHit]:
    """Reciprocal rank fusion of two chunk rankings (scores become fused scores)."""
    by_id: dict[int, ChunkHit] = {}
    scores: dict[int, float] = {}
    for hits in (lexical, semantic):
        for rank, c in enumerate(hits, 1):
            scores[c.id] = scores.get(c.id, 0.0) + RRF_K / (RRF_K + rank)
            by_id.setdefault(c.id, c)
    out = [replace(c, score=scores[i]) for i, c in by_id.items()]
    out.sort(key=lambda c: -c.score)
    return out


# ------------------------------------------------------------------- access


class VaultAccess:
    """Read-only, auto-refreshing access to an org-roam vault."""

    def __init__(
        self,
        root: Path,
        *,
        privacy: _Privacy | None = None,
        exclude_dirs: frozenset[str] | set[str] = DEFAULT_EXCLUDE_DIRS,
        refresh_interval: float = 5.0,
        skip_sections: frozenset[str] | set[str] = AGENT_SECTIONS,
        db_path: Path | str | None = None,
        include_private: bool = False,
        embedder: VaultEmbedder | None = None,
        embed_in_background: bool = False,
        min_similarity: float = DEFAULT_MIN_SIMILARITY,
        cleared_by: str | None = None,
    ) -> None:
        self.root = Path(root).expanduser().resolve()
        self.privacy = privacy
        self.exclude_dirs = frozenset(exclude_dirs)
        self.refresh_interval = refresh_interval
        self.skip_sections = frozenset(_fold(s) for s in skip_sections)
        self._lock = threading.Lock()
        self._index: VaultIndex | None = None
        self._stamp: tuple[int, float, int, int] | None = None
        self._checked_at = 0.0
        self.private_count = 0
        # Privacy rules always set the private flags in vault.db (it may be shared
        # with other callers); include_private only decides what *this* caller sees.
        self.include_private = include_private
        # A label set (cloud_view.label_key): only passages it cleared are visible.
        self.cleared_by = None if include_private else cleared_by
        self.store = VaultStore(db_path)
        self.last_sync: SyncStats | None = None
        # Semantic search: an embedder, and optionally a thread that embeds new
        # passages after each sync (the MCP server turns this on).
        self.embedder = embedder
        self.embed_in_background = embed_in_background
        self.min_similarity = min_similarity
        self.embed_error: str | None = None
        self._embed_lock = threading.Lock()
        self._embed_thread: threading.Thread | None = None
        self._embed_again = False
        self._embed_failed_at: float | None = None
        self._qvec_cache: dict[str, list[float]] = {}

    # ------------------------------------------------------------ indexing

    def _fingerprint(self) -> tuple[int, float, int, int]:
        count, newest = 0, 0.0
        for dirpath, dirnames, filenames in os.walk(self.root):
            dirnames[:] = [
                d for d in dirnames if d not in self.exclude_dirs and not d.startswith(".")
            ]
            for name in filenames:
                if name.endswith(".org") and not name.startswith((".#", "#")):
                    count += 1
                    try:
                        newest = max(newest, os.stat(os.path.join(dirpath, name)).st_mtime)
                    except OSError:
                        pass
        labels = self.store.label_stamp() if self.cleared_by else (0, 0)
        return count, newest, *labels

    @property
    def index(self) -> VaultIndex:
        """The current index, rebuilt if the vault changed since the last check."""
        with self._lock:
            now = time.monotonic()
            if self._index is not None and now - self._checked_at < self.refresh_interval:
                return self._index
            stamp = self._fingerprint()
            self._checked_at = now
            if self._index is None or stamp != self._stamp:
                self._rebuild()
                self._stamp = stamp
            return self._index

    def _rebuild(self, *, full_rebuild: bool = False) -> None:
        full = VaultIndex.build(self.root, exclude_dirs=self.exclude_dirs)
        private: set[str] = set()
        if self.privacy is not None:
            private = {p for p, n in full.notes.items() if self.privacy.is_private(n)}
        self.private_count = len(private)
        self.last_sync = self.store.sync(
            full, private=private, skip_sections=self.skip_sections, rebuild=full_rebuild
        )
        if private and not self.include_private:
            full = VaultIndex(full.root, {p: n for p, n in full.notes.items() if p not in private})
        if self.cleared_by:
            from engineering_hub.vault.cloud_view import CloudView

            full = CloudView(self.store.cleared_hashes(self.cleared_by)).index(full)
        self._index = full
        self._kick_embedding()

    # ---------------------------------------------------------- embeddings

    def _kick_embedding(self) -> None:
        """Start (or re-arm) the background embedding thread, if enabled."""
        if not (self.embed_in_background and self.embedder is not None):
            return
        with self._embed_lock:
            # The worker clears _embed_thread under this lock when it decides to
            # stop, so a sync can never slip in between "nothing left" and exit.
            if self._embed_thread is not None:
                self._embed_again = True
                return
            # After a failure (Ollama not running), wait before trying again.
            if self._embed_failed_at and time.monotonic() - self._embed_failed_at < 300:
                return
            self._embed_thread = threading.Thread(
                target=self._embed_worker, name="vault-embed", daemon=True
            )
            self._embed_thread.start()

    def _embed_worker(self) -> None:
        assert self.embedder is not None
        while True:
            with self._embed_lock:
                self._embed_again = False
            try:
                n = self.store.embed_pending(self.embedder)
            except Exception as exc:  # noqa: BLE001 - background thread must not die loudly
                self.embed_error = str(exc)
                self._embed_failed_at = time.monotonic()
                logger.warning("Vault embedding paused: %s", exc)
                with self._embed_lock:
                    self._embed_thread = None
                return
            self.embed_error = None
            self._embed_failed_at = None
            if n:
                logger.info("Embedded %d vault passages", n)
            with self._embed_lock:
                if not self._embed_again:
                    self._embed_thread = None
                    return

    def wait_for_embeddings(self, timeout: float | None = None) -> None:
        """Block until the background embedding thread is idle (tests, CLI)."""
        t = self._embed_thread
        if t is not None:
            t.join(timeout)

    def embed(self, *, progress=None, limit: int | None = None) -> int:
        """Embed every passage that has no vector yet, now; returns how many."""
        if self.embedder is None:
            raise RuntimeError("No embedder configured")
        self.index  # noqa: B018 - make sure vault.db is synced first
        return self.store.embed_pending(self.embedder, progress=progress, limit=limit)

    def semantic_status(self) -> dict[str, Any]:
        """How far semantic search is: model, passages embedded, last error."""
        self.index  # noqa: B018
        total = self.store.stats()["chunks"]
        if self.embedder is None:
            return {"enabled": False, "chunks": total}
        done = self.store.embedded_count(self.embedder.model)
        return {
            "enabled": True,
            "model": self.embedder.model,
            "chunks": total,
            "embedded": done,
            "error": self.embed_error,
        }

    def _query_vector(self, query: str) -> list[float] | None:
        """The query's embedding, or None when semantic search can't run."""
        if self.embedder is None or self.store.embedded_count(self.embedder.model) == 0:
            return None
        cached = self._qvec_cache.get(query)
        if cached is not None:
            return cached
        try:
            vec = self.embedder.embed_query(query)
        except Exception as exc:  # noqa: BLE001 - fall back to full-text search
            self.embed_error = str(exc)
            logger.warning("Query embedding failed, using full-text search only: %s", exc)
            return None
        if len(self._qvec_cache) > 128:
            self._qvec_cache.clear()
        self._qvec_cache[query] = vec
        return vec

    @property
    def _sees_private(self) -> bool:
        return self.privacy is None or self.include_private

    def sync(self, *, rebuild: bool = False) -> SyncStats:
        """Re-read the vault now and sync ``vault.db`` (fully, with *rebuild*)."""
        with self._lock:
            self._rebuild(full_rebuild=rebuild)
            self._stamp = self._fingerprint()
            self._checked_at = time.monotonic()
            assert self.last_sync is not None
            return self.last_sync

    # ------------------------------------------------------------- refs

    def ref(self, note: OrgNote, heading: Heading | None = None) -> NodeRef:
        jd = note.journal_date
        if heading is not None:
            return NodeRef(
                id=heading.node_id,
                title=heading.title,
                path=note.path,
                kind=note.kind,
                heading=heading.title,
                date=jd.isoformat() if jd else None,
                tags=list(note.tags),
            )
        return NodeRef(
            id=note.node_id,
            title=note.display_title,
            path=note.path,
            kind=note.kind,
            date=jd.isoformat() if jd else None,
            tags=list(note.tags),
            aliases=list(note.aliases),
        )

    def resolve(self, ref: str) -> tuple[OrgNote, Heading | None] | None:
        """Find a node by ID (file or heading), path, title or alias."""
        idx = self.index
        q = ref.strip()
        if q.startswith("id:"):
            q = q[3:]
        hit = idx.ids.get(q)
        if hit:
            note = idx.notes[hit[0]]
            heading = None
            if hit[1] is not None:
                heading = next((h for h in note.headings if h.node_id == q), None)
            return note, heading
        note = idx.find(q)
        if note:
            return note, None
        # Heading nodes by title, when exactly one heading with an ID matches.
        want = q.lower()
        matches = [
            (n, h)
            for n in idx.notes.values()
            for h in n.headings
            if h.node_id and h.title.lower() == want
        ]
        return matches[0] if len(matches) == 1 else None

    # -------------------------------------------------------------- get

    def get(self, ref: str, *, max_chars: int = 12_000) -> dict[str, Any] | None:
        """One node with its text (clipped to *max_chars*) and its links."""
        found = self.resolve(ref)
        if not found:
            return None
        note, heading = found
        if heading is not None:
            text = _section_text(note, heading.line, heading.end_line)
        else:
            text = "\n".join(
                _plain(ln) for ln in note.lines if _is_content(ln) or ln.startswith("*")
            )
        out, inc = self.neighbors(ref) or ([], [])
        truncated = len(text) > max_chars
        return {
            **self.ref(note, heading).to_dict(),
            "headings": [h.title for h in note.headings if h.level <= 2][:40],
            "text": text[:max_chars] + ("\n… (truncated)" if truncated else ""),
            "truncated": truncated,
            "links_out": out,
            "backlinks": inc,
        }

    # ---------------------------------------------------------- neighbors

    def neighbors(self, ref: str) -> tuple[list[dict], list[dict]] | None:
        """(outgoing, incoming) neighbours as node dicts."""
        found = self.resolve(ref)
        if not found:
            return None
        idx = self.index
        note = found[0]
        out, inc = idx.neighbours(note.path)
        return (
            [self.ref(idx.notes[p]).to_dict() for p in out if p in idx.notes],
            [self.ref(idx.notes[p]).to_dict() for p in inc if p in idx.notes],
        )

    # ------------------------------------------------------------- search

    def search(
        self,
        query: str,
        *,
        kind: str | None = None,
        since: date | None = None,
        tags: list[str] | None = None,
        limit: int = 10,
        mode: str = "auto",
    ) -> list[SearchHit]:
        """Rank nodes for *query*.

        *mode*:

        - ``lexical``  full-text only (FTS5 BM25 with stemming, plus title,
          alias, tag and exact-word boosts): names, acronyms, words you wrote
        - ``semantic`` embeddings only: passages that mean the same thing in
          other words
        - ``hybrid``   both lists fused by reciprocal rank; each hit says
          whether it matched by ``words``, ``meaning`` or ``both``
        - ``auto``     hybrid when passages have been embedded, else lexical

        A node's score is its best chunk's, so a long note doesn't win just by
        being long.  Heading nodes are returned when the best chunk sits under
        a heading with its own ID.  *since* keeps journal days on or after that
        date only.
        """
        if mode not in SEARCH_MODES:
            raise ValueError(f"mode must be one of {', '.join(SEARCH_MODES)}")
        q = query.strip()
        if not q:
            return []
        pool = max(limit * 3, 30)
        lexical = [] if mode == "semantic" else self._lexical_search(q, kind, since, tags, pool)
        if mode == "lexical":
            return lexical[:limit]
        qvec = self._query_vector(q)
        if qvec is None:
            return [] if mode == "semantic" else lexical[:limit]
        semantic = self._semantic_search(q, qvec, kind, since, tags, pool)
        if mode == "semantic":
            return semantic[:limit]
        return _fuse(lexical, semantic, key=_hit_key)[:limit]

    def _semantic_search(
        self,
        q: str,
        qvec: list[float],
        kind: str | None,
        since: date | None,
        tags: list[str] | None,
        limit: int,
    ) -> list[SearchHit]:
        assert self.embedder is not None
        idx = self.index
        want_tags = {t.lower() for t in tags or []}
        terms, q_lower = fts_terms(q), q.lower()
        best: dict[tuple[str, str | None], ChunkHit] = {}
        for c in self.store.vector_search(
            qvec,
            self.embedder.model,
            kind=kind,
            since=since,
            include_private=self._sees_private,
            cleared_by=self.cleared_by,
            limit=limit * 6,
        ):
            if c.score < self.min_similarity:
                break
            note = idx.notes.get(c.path)
            if note is None:
                continue
            if want_tags and not want_tags <= {t.lower() for t in note.tags}:
                continue
            hid = c.node_id if c.node_id and c.node_id != note.node_id else None
            best.setdefault((c.path, hid), c)
        hits = []
        for (path, hid), c in best.items():
            note = idx.notes[path]
            heading = next((h for h in note.headings if h.node_id == hid), None) if hid else None
            snippet, line = self._best_line(c, terms, q_lower)
            hits.append(SearchHit(self.ref(note, heading), c.score, snippet, line))
        hits.sort(key=lambda h: (-h.score, h.node.path))
        return hits[:limit]

    def _lexical_search(
        self,
        q: str,
        kind: str | None,
        since: date | None,
        tags: list[str] | None,
        limit: int,
    ) -> list[SearchHit]:
        """Full-text node ranking: BM25 over chunks plus name/tag/word boosts."""
        idx = self.index
        q_lower = q.lower()
        terms = fts_terms(q)
        want_tags = {t.lower() for t in tags or []}
        word_res = [
            re.compile(r"(?<![^\W_])" + re.escape(t) + r"(?:s|es)?(?![^\W_])") for t in terms
        ]
        candidates = self.store.search(
            q,
            kind=kind,
            since=since,
            include_private=self._sees_private,
            cleared_by=self.cleared_by,
            limit=max(200, limit * 20),
        )

        best: dict[tuple[str, str | None], tuple[float, ChunkHit, int]] = {}
        for c in candidates:
            note = idx.notes.get(c.path)
            if note is None:
                continue
            if want_tags and not want_tags <= {t.lower() for t in note.tags}:
                continue
            hid = c.node_id if c.node_id and c.node_id != note.node_id else None
            key = (c.path, hid)
            prev = best.get(key)
            if prev is None:
                best[key] = (c.score, c, 1)
            else:
                best[key] = (prev[0], prev[1], prev[2] + 1)

        hits: list[SearchHit] = []
        for (path, hid), (score, chunk, n_chunks) in best.items():
            note = idx.notes[path]
            heading = (
                next((h for h in note.headings if h.node_id == hid), None) if hid else None
            )
            names = [n.lower() for n in [note.display_title, *note.aliases]]
            if heading is not None:
                names.append(heading.title.lower())
            if q_lower in names:
                score += 15
            elif any(q_lower in n for n in names):
                score += 5
            note_tags = {t.lower() for t in note.tags}
            score += 2 * sum(1 for t in terms if t in note_tags)
            score += 0.5 * min(n_chunks - 1, 4)  # more matching sections, a little higher
            text_lower = (chunk.heading + "\n" + chunk.text).lower()
            # Stemming matches "resonator" to "Resonance" and "excel" to
            # "Excellence": the words as typed (or their plurals) rank higher,
            # and a section containing every word higher still.
            exact = sum(1 for rx in word_res if rx.search(text_lower))
            score += 2.0 * exact
            if len(terms) > 1 and exact == len(terms):
                score += 3
            if len(terms) > 1 and q_lower in text_lower:
                score += 3
            jd = note.journal_date
            if jd is not None:
                # Recent journals win ties: up to +15%, fading out over six months.
                score *= 1 + 0.15 * max(0.0, 1 - (date.today() - jd).days / 180)
            snippet, line = self._best_line(chunk, terms, q_lower)
            hits.append(SearchHit(self.ref(note, heading), score, snippet, line))

        hits.sort(key=lambda h: (-h.score, h.node.path))
        return hits[:limit]

    @staticmethod
    def _best_line(chunk: ChunkHit, terms: list[str], q_lower: str) -> tuple[str, int | None]:
        lines = chunk.text.split("\n") if chunk.text else []
        if not lines:
            return "", None
        def hits(t: str) -> int:
            low = t.lower()
            return sum(1 for w in terms if w in low) + (len(terms) if q_lower in low else 0)
        k = max(range(len(lines)), key=lambda i: (hits(lines[i]), -i))
        line = chunk.lines[k] if k < len(chunk.lines) else chunk.line
        return _clip(lines[k], 240), line

    def passages(
        self,
        query: str,
        *,
        limit: int = 8,
        per_note: int = 2,
        kind: str | None = None,
        since: date | None = None,
        exclude_paths: list[str] | set[str] = (),
        mode: str = "auto",
    ) -> list[tuple[NodeRef, ChunkHit]]:
        """The best-matching chunks themselves (not nodes), at most *per_note* each.

        *mode* works as in :meth:`search`; in hybrid mode the two chunk lists
        are fused by reciprocal rank and each chunk's ``score`` is the fused one.
        """
        if mode not in SEARCH_MODES:
            raise ValueError(f"mode must be one of {', '.join(SEARCH_MODES)}")
        if not query.strip():
            return []
        idx = self.index
        opts = dict(
            kind=kind,
            since=since,
            include_private=self._sees_private,
            cleared_by=self.cleared_by,
            exclude_paths=exclude_paths,
            limit=limit * 10,
        )
        lexical = [] if mode == "semantic" else self.store.search(query, **opts)
        chunks = lexical
        if mode != "lexical":
            qvec = self._query_vector(query)
            if qvec is not None:
                assert self.embedder is not None
                semantic = [
                    c
                    for c in self.store.vector_search(qvec, self.embedder.model, **opts)
                    if c.score >= self.min_similarity
                ]
                chunks = semantic if mode == "semantic" else _fuse_chunks(lexical, semantic)
            elif mode == "semantic":
                chunks = []
        out: list[tuple[NodeRef, ChunkHit]] = []
        per: dict[str, int] = {}
        for c in chunks:
            note = idx.notes.get(c.path)
            if note is None or not c.text.strip() or per.get(c.path, 0) >= per_note:
                continue
            per[c.path] = per.get(c.path, 0) + 1
            heading = None
            if c.node_id and c.node_id != note.node_id:
                heading = next((h for h in note.headings if h.node_id == c.node_id), None)
            out.append((self.ref(note, heading), c))
            if len(out) >= limit:
                break
        return out

    # ----------------------------------------------------------- timeline

    def _name_pattern(self, note: OrgNote) -> re.Pattern[str] | None:
        names = {n.strip() for n in [note.title, *note.aliases] if n and len(n.strip()) >= 3}
        names |= {n.replace("_", " ") for n in names}
        if not names:
            return None
        ordered = sorted(names, key=len, reverse=True)
        body = "|".join(re.escape(n).replace(r"\ ", r"\s+") for n in ordered)
        return re.compile(r"(?<![\w/])(?:" + body + r")(?![\w/])", re.IGNORECASE)

    def timeline(
        self,
        ref: str,
        *,
        since: date | None = None,
        limit: int = 20,
        excerpt_chars: int = 600,
    ) -> list[TimelineEntry]:
        """Journal sections that link to the node or name it, newest first.

        A journal heading like ``** Resonance`` counts as naming the node when
        "Resonance" is its title or an alias, so topic sections are found even
        before anyone adds links.  Empty sections are skipped.
        """
        found = self.resolve(ref)
        if not found:
            return []
        target, target_heading = found
        idx = self.index
        target_ids = {target.node_id} if target_heading is None else {target_heading.node_id}
        target_ids.discard(None)
        pattern = self._name_pattern(target) if target_heading is None else None

        journals = sorted(
            (n for n in idx.notes.values() if n.journal_date is not None),
            key=lambda n: n.journal_date,
            reverse=True,
        )
        entries: list[TimelineEntry] = []
        for j in journals:
            if since and j.journal_date < since:
                break
            if j.path == target.path:
                continue
            seen_sections: set[int] = set()
            for i, line in enumerate(j.lines):
                linked = any(
                    m.group(1) in {f"id:{t}" for t in target_ids} for m in _LINK_RE.finditer(line)
                ) or any(
                    lk.line == i and lk.resolved == target.path and target_heading is None
                    for lk in j.links
                )
                named = bool(pattern and pattern.search(_plain(line)))
                if not (linked or named):
                    continue
                if any(
                    h.line <= i < h.end_line and _fold(h.title) in self.skip_sections
                    for h in j.headings
                ):
                    continue
                owner, start, end = _section_bounds(j, i)
                if line.startswith("*") or (owner is not None and owner.level > 1):
                    # A topic heading (``** Resonance``) or a line inside one:
                    # the whole subsection is the entry.
                    key = start
                    body = _section_text(j, start, end)
                else:
                    # Inside a broad top-level section: the line alone.
                    key = -i - 1
                    body = _plain(line).strip()
                if key in seen_sections:
                    continue
                seen_sections.add(key)
                if not body.strip():
                    continue
                entries.append(
                    TimelineEntry(
                        date=j.journal_date.isoformat(),
                        journal=self.ref(j),
                        heading=owner.title if owner else None,
                        excerpt=_clip(body, excerpt_chars),
                        linked=linked,
                    )
                )
            if len(entries) >= limit:
                break
        return entries[:limit]

    # ------------------------------------------------------- context pack

    def context_pack(
        self,
        ref_or_query: str,
        *,
        budget_chars: int = 24_000,
        timeline_limit: int = 12,
        since: date | None = None,
    ) -> str:
        """A bounded markdown bundle about a node or, failing that, a query.

        Order of inclusion: the node itself (clipped to a third of the budget),
        recent journal sections about it, passages elsewhere in the vault that
        name it (its title or an alias, found with full-text search), then a short
        summary of each linked note and backlink.  When *ref_or_query* is not a
        node, the best-matching passages are packed instead.  Every block names
        its source ID.
        """
        parts: list[str] = []
        remaining = budget_chars

        def add(block: str) -> bool:
            nonlocal remaining
            if len(block) + 2 > remaining:
                return False
            parts.append(block)
            remaining -= len(block) + 2
            return True

        def passage_block(node: NodeRef, c: ChunkHit, level: str = "###") -> str:
            label = node.title
            if c.heading and node.title not in c.heading.split(" › "):
                label = f"{node.title} › {c.heading}"
            elif c.heading:
                label = c.heading
            day = f"{c.jday} · " if c.jday else ""
            # Quoted, so Markdown headings inside notes can't break the pack's outline.
            quoted = "\n".join("> " + ln for ln in _clip(c.text, 900).splitlines())
            return f"{level} {day}{label}\n{node.link} · `{node.path}`\n\n{quoted}"

        found = self.resolve(ref_or_query)
        if not found:
            found_passages = self.passages(ref_or_query, limit=10, since=since)
            if not found_passages:
                return f"No vault notes match {ref_or_query!r}."
            add(
                f"# Vault context: {ref_or_query}\n\n"
                "No single node matched; the best-matching passages follow."
            )
            for node, c in found_passages:
                if not add(passage_block(node, c, "##")):
                    break
            return "\n\n".join(parts)

        note, heading = found
        node = self.ref(note, heading)
        header = [f"# Vault context: {node.title}", f"{node.link} · `{node.path}` · {node.kind}"]
        if node.aliases:
            header.append("Also called: " + ", ".join(node.aliases))
        add("\n".join(header))

        body = (self.get(ref_or_query, max_chars=budget_chars // 3) or {}).get("text", "")
        if body.strip():
            add(f"## Node text\n\n{body}")

        tl = self.timeline(ref_or_query, since=since, limit=timeline_limit, excerpt_chars=700)
        if tl:
            add("## Recent journal mentions (newest first)")
            for e in tl:
                tag = "linked" if e.linked else "named"
                where = f" › {e.heading}" if e.heading else ""
                if not add(f"### {e.date}{where} ({tag})\n{e.journal.link}\n\n{e.excerpt}"):
                    break

        if heading is None:
            names = " ".join(dict.fromkeys([note.display_title, *note.aliases]))
            shown = {note.path, *(e.journal.path for e in tl)}
            pattern = self._name_pattern(note)
            related = [
                (n, c)
                for n, c in self.passages(names, limit=40, per_note=1, exclude_paths=shown)
                if pattern is not None and pattern.search(c.heading + "\n" + c.text)
            ][:6]
            if related and add("## Mentioned elsewhere"):
                for node, c in related:
                    if not add(passage_block(node, c)):
                        break

        nb = self.neighbors(ref_or_query)
        if nb:
            out, inc = nb
            idx = self.index
            for label, items in (("Links out", out), ("Backlinks", inc)):
                items = [i for i in items if i["kind"] != "journal"]
                if not items:
                    continue
                if not add(f"## {label}"):
                    break
                for item in items:
                    n = idx.notes.get(item["path"])
                    first = ""
                    if n is not None:
                        first = " ".join(
                            _plain(ln).strip()
                            for ln in n.lines
                            if _is_content(ln) and not ln.startswith("*")
                        )
                    if not add(f"- {item['link']}: {_clip(first, 200)}"):
                        break

        if remaining < 200:
            parts.append("_(context budget reached; ask for a narrower node or a later date)_")
        return "\n\n".join(parts)

    # ------------------------------------------------------- export index

    def export_index(self) -> str:
        """The ``INDEX.md`` table: every file and heading node, grouped by folder."""
        idx = self.index
        rows: dict[str, list[tuple[str, NodeRef]]] = {}
        for note in idx.notes.values():
            nodes: list[NodeRef] = []
            if note.node_id:
                nodes.append(self.ref(note))
            nodes.extend(self.ref(note, h) for h in note.headings if h.node_id)
            top = note.path.split("/", 1)[0] if "/" in note.path else "(root)"
            for n in nodes:
                rows.setdefault(top, []).append((note.path, n))

        order = ["projects", "references", "(root)", "engineering-hub", "timesheets", "journal"]
        sections = [s for s in order if s in rows] + sorted(s for s in rows if s not in order)
        total = sum(len(v) for v in rows.values())

        def cell(v: str) -> str:
            return v.replace("|", "\\|").strip()

        out = [
            "# Vault node index\n\n",
            "Generated by `engineering-hub vault export-index`. "
            "Do not edit by hand; re-run it instead.\n\n",
            "Link to a node with `[[id:<ID>][<Title>]]`. Journals are listed newest first.\n\n",
            f"{total} nodes.\n",
        ]
        for s in sections:
            items = rows[s]
            items.sort(key=lambda r: r[0], reverse=(s == "journal"))  # stable within a file
            out.append(
                f"\n## {s}\n\n"
                "| ID | Title | Path | Category | Tags | Aliases |\n"
                "|---|---|---|---|---|---|\n"
            )
            for path, n in items:
                note = idx.notes[path]
                title = n.title if n.heading is None else f"{n.title} (heading)"
                out.append(
                    f"| {n.id} | {cell(title)} | {path} | {cell(note.category or '')} | "
                    f"{cell(' '.join(note.tags if n.heading is None else []))} | "
                    f"{cell('; '.join(n.aliases))} |\n"
                )
        return "".join(out)
