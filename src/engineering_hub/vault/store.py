"""SQLite cache of the vault: nodes, links and full-text-searchable chunks.

The ``.org`` files stay the only source of truth.  ``vault.db`` is a cache that
can be deleted at any time and is rebuilt on the next :meth:`VaultStore.sync`.

Tables:

- ``files``   one row per ``.org`` file: mtime/size (for incremental sync),
  kind, title, tags, dates and a ``private`` flag
- ``nodes``   every file node and heading node with an ``:ID:``
- ``aliases`` ``:ROAM_ALIASES:`` per node
- ``links``   every bracket link, resolved to a target path where possible
- ``chunks``  heading-sized passages (about ``CHUNK_WORDS`` words), the unit
  for search and, later, embeddings
- ``chunks_fts`` an FTS5 index over chunk names (note title + aliases),
  heading path and text, ranked with BM25
- ``vectors`` one embedding per distinct chunk text and model, keyed by a hash
  of the text, so unchanged passages are never embedded twice; this table
  survives schema rebuilds (see :meth:`VaultStore.embed_pending`)

:meth:`VaultStore.sync` re-chunks only files whose mtime or size changed, so
keeping the cache fresh costs a few milliseconds.  Journal sections written by
agents (briefings, topic finder, ...) are left out of the chunks, so searches
find the human's notes rather than earlier agent output about them.

Private notes are stored with ``private = 1`` and are left out of searches
unless the caller passes ``include_private=True``.  Privacy is applied by the
caller (:class:`~engineering_hub.vault.access.VaultAccess`) on each sync, so a
change to the privacy rules takes effect without a rebuild.

Standard library only.  Inspect it with ``sqlite3 vault.db``.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import threading
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from engineering_hub.vault.embed import VaultEmbedder

from engineering_hub.vault.index import OrgNote, VaultIndex
from engineering_hub.vault.librarian import AGENT_HEADINGS, _fold, note_day

# Bump when the schema or the chunking rules change: the cache is rebuilt.
SCHEMA_VERSION = "3"
CHUNK_WORDS = 220
EMBED_CHARS = 2000  # text sent to the embedder per chunk (title and heading included)

_LINK_RE = re.compile(r"\[\[([^\[\]]+)\](?:\[([^\[\]]*)\])?\]")
_DRAWER_LINE_RE = re.compile(r"^\s*:[A-Za-z_][\w-]*:")
_KEYWORD_LINE_RE = re.compile(r"^\s*#\+")
_BLOCK_RE = re.compile(r"^\s*#\+(begin|end)_\w+", re.I)
_FTS_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)

STOPWORDS = frozenset(
    "a an and are as at be by for from has have how i in is it its of on or "
    "that the this to was what when where which who why will with".split()
)

_SCHEMA = """
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE files (
    path TEXT PRIMARY KEY, mtime_ns INTEGER, size INTEGER, kind TEXT,
    node_id TEXT, title TEXT, category TEXT, tags TEXT, aliases TEXT,
    jday TEXT, day TEXT, words INTEGER, private INTEGER DEFAULT 0
);
CREATE TABLE nodes (
    id TEXT, path TEXT, heading TEXT, title TEXT, line INTEGER, kind TEXT
);
CREATE INDEX nodes_id ON nodes(id);
CREATE INDEX nodes_path ON nodes(path);
CREATE TABLE aliases (node_id TEXT, path TEXT, alias TEXT);
CREATE INDEX aliases_path ON aliases(path);
CREATE TABLE links (
    src TEXT, line INTEGER, kind TEXT, target TEXT, description TEXT,
    heading TEXT, resolved TEXT, status TEXT
);
CREATE INDEX links_src ON links(src);
CREATE INDEX links_resolved ON links(resolved);
CREATE TABLE chunks (
    id INTEGER PRIMARY KEY, path TEXT, node_id TEXT, heading TEXT,
    line INTEGER, lines TEXT, kind TEXT, jday TEXT, text TEXT, ehash TEXT,
    phash TEXT
);
CREATE INDEX chunks_path ON chunks(path);
CREATE INDEX chunks_ehash ON chunks(ehash);
CREATE INDEX chunks_phash ON chunks(phash);
CREATE VIRTUAL TABLE chunks_fts USING fts5(
    names, heading, text, tokenize = 'porter unicode61 remove_diacritics 2'
);
"""

_TABLES = ("meta", "files", "nodes", "aliases", "links", "chunks", "chunks_fts")

# Kept across rebuilds: embeddings are slow to make and depend only on the text.
_VECTORS_SCHEMA = """
CREATE TABLE IF NOT EXISTS vectors (
    hash TEXT, model TEXT, dim INTEGER, vec BLOB, PRIMARY KEY (hash, model)
);
"""

# Also kept: who may see each passage, decided by a local model (sensitivity.py).
_LABELS_SCHEMA = """
CREATE TABLE IF NOT EXISTS labels (
    hash TEXT, model TEXT, audience TEXT, kind TEXT, topics TEXT, keywords TEXT,
    reason TEXT, PRIMARY KEY (hash, model)
);
"""
_CLEARED_SQL = (
    "AND EXISTS (SELECT 1 FROM labels l WHERE l.hash = c.phash AND l.model = ? "
    "AND l.audience = 'cloud')"
)


# --------------------------------------------------------------------- models


@dataclass
class Chunk:
    path: str
    node_id: str | None  # nearest enclosing heading with an ID, else the file ID
    heading: str  # "Today's Notes › Resonance" ("" for text before any heading)
    line: int  # 0-based first line
    lines: list[int]  # 0-based line of each text line
    text: str


@dataclass
class ChunkHit:
    id: int
    path: str
    node_id: str | None
    heading: str
    line: int
    lines: list[int]
    kind: str
    jday: str | None
    text: str
    score: float


@dataclass
class SyncStats:
    files: int = 0
    added: int = 0
    updated: int = 0
    removed: int = 0
    chunks: int = 0
    rebuilt: bool = False
    seconds: float = 0.0

    @property
    def changed(self) -> bool:
        return bool(self.added or self.updated or self.removed or self.rebuilt)

    def summary(self) -> str:
        head = "rebuilt" if self.rebuilt else "synced"
        return (
            f"{head} {self.files} files in {self.seconds:.2f}s: "
            f"{self.added} added, {self.updated} updated, {self.removed} removed; "
            f"{self.chunks} chunks"
        )


# ---------------------------------------------------------------- chunking


def _plain(line: str) -> str:
    return _LINK_RE.sub(lambda m: m.group(2) or m.group(1), line)


def _is_content(line: str) -> bool:
    s = line.strip()
    return bool(s) and not _DRAWER_LINE_RE.match(s) and not _KEYWORD_LINE_RE.match(s)


def chunk_note(
    note: OrgNote,
    *,
    skip_sections: frozenset[str] = AGENT_HEADINGS,
    chunk_words: int = CHUNK_WORDS,
) -> list[Chunk]:
    """Cut a note into heading-sized chunks, leaving out agent-written sections.

    Each heading's own lines (up to the next heading of any level) form one
    chunk, split further when longer than about *chunk_words* words.  Text in
    source/example blocks is kept (it is often the useful part) but the
    ``#+begin``/``#+end`` lines are not.
    """
    skip = frozenset(_fold(s) for s in skip_sections)
    heads = note.headings
    out: list[Chunk] = []
    # (level, title, node_id) from the top down
    stack: list[tuple[int, str, str | None]] = []
    bounds = [(None, 0, heads[0].line if heads else len(note.lines))]
    for k, h in enumerate(heads):
        end = heads[k + 1].line if k + 1 < len(heads) else len(note.lines)
        bounds.append((h, h.line + 1, end))

    for h, start, end in bounds:
        if h is not None:
            while stack and stack[-1][0] >= h.level:
                stack.pop()
            stack.append((h.level, h.title, h.node_id))
        path = [t for _, t, _ in stack] if h is not None else []
        if any(_fold(t) in skip or t.lstrip().startswith("*") for t in path):
            continue
        owner = next((nid for _, _, nid in reversed(stack) if nid), None) if h else None
        body = [
            (i, _plain(note.lines[i]).strip())
            for i in range(start, end)
            if _is_content(note.lines[i]) and not _BLOCK_RE.match(note.lines[i])
        ]
        if not body:
            continue
        groups: list[list[tuple[int, str]]] = [[]]
        words = 0
        total = sum(len(t.split()) for _, t in body)
        for i, text in body:
            n = len(text.split())
            if groups[-1] and words + n > chunk_words and total > chunk_words * 1.5:
                groups.append([])
                words = 0
            groups[-1].append((i, text))
            words += n
        for g in groups:
            out.append(
                Chunk(
                    path=note.path,
                    node_id=owner or note.node_id,
                    heading=" › ".join(path),
                    line=g[0][0],
                    lines=[i for i, _ in g],
                    text="\n".join(t for _, t in g),
                )
            )
    return out


def embed_text(title: str, heading: str, text: str) -> str:
    """What gets embedded for a chunk: where it sits, then what it says."""
    head = " › ".join(p for p in (title, heading) if p)
    return (head + "\n" + text).strip()[:EMBED_CHARS]


def text_hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def passage_hash(title: str, heading: str, text: str) -> str:
    """Key for a passage's privacy label: all of its text, not just what is embedded.

    :func:`embed_text` is clipped, so two passages could share an ``ehash`` and
    differ further down; a label must never carry over to text nobody judged.
    """
    return text_hash("\x1f".join((title, heading, text)))


def fts_terms(query: str) -> list[str]:
    """Distinct lower-case query words the FTS tokenizer would also produce."""
    seen: list[str] = []
    for t in _FTS_TOKEN_RE.findall(query.lower()):
        if t not in STOPWORDS and t not in seen:
            seen.append(t)
    return seen


def fts_query(terms: Iterable[str]) -> str:
    """An FTS5 MATCH expression: any of the words, each quoted."""
    return " OR ".join('"' + t.replace('"', '""') + '"' for t in terms)


# ------------------------------------------------------------------ store


class VaultStore:
    """The ``vault.db`` cache.  ``path=None`` keeps it in memory."""

    def __init__(self, path: Path | str | None = None) -> None:
        if path is None or str(path) == ":memory:":
            self.path: Path | None = None
            target = ":memory:"
        else:
            self.path = Path(path).expanduser()
            self.path.parent.mkdir(parents=True, exist_ok=True)
            target = str(self.path)
        # One connection shared by threads (MCP tools run on workers): every use
        # goes through self._lock.
        self._lock = threading.RLock()
        self.conn = sqlite3.connect(target, check_same_thread=False, timeout=30)
        self.conn.row_factory = sqlite3.Row
        if self.path is not None:
            self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self.conn.executescript(_VECTORS_SCHEMA)
        self.conn.executescript(_LABELS_SCHEMA)
        # Bumped whenever chunks or vectors change; invalidates the vector matrix.
        self._generation = 0
        self._matrix: dict[str, tuple[tuple[Any, ...], Any, Any]] = {}

    def close(self) -> None:
        self.conn.close()

    # ---------------------------------------------------------- schema

    def _meta(self, key: str) -> str | None:
        try:
            row = self.conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        except sqlite3.OperationalError:
            return None
        return row[0] if row else None

    def _reset(self) -> None:
        for t in _TABLES:
            self.conn.execute(f"DROP TABLE IF EXISTS {t}")
        self.conn.executescript(_SCHEMA)

    # ------------------------------------------------------------ sync

    def sync(
        self,
        index: VaultIndex,
        *,
        private: Iterable[str] = (),
        skip_sections: frozenset[str] = AGENT_HEADINGS,
        rebuild: bool = False,
    ) -> SyncStats:
        """Bring the cache in line with *index*; re-chunk only changed files.

        *private* is the set of vault-relative paths to flag as private.
        """
        with self._lock:
            return self._sync(index, set(private), skip_sections, rebuild)

    def _sync(
        self,
        index: VaultIndex,
        private: set[str],
        skip_sections: frozenset[str],
        rebuild: bool,
    ) -> SyncStats:
        t0 = time.perf_counter()
        stats = SyncStats(files=len(index.notes))
        root = str(Path(index.root).resolve())
        skip_key = ",".join(sorted(_fold(s) for s in skip_sections))

        with self.conn:
            if (
                rebuild
                or self._meta("schema") != SCHEMA_VERSION
                or self._meta("root") != root
                or self._meta("skip_sections") != skip_key
            ):
                self._reset()
                stats.rebuilt = True
                self.conn.executemany(
                    "INSERT INTO meta VALUES (?, ?)",
                    [("schema", SCHEMA_VERSION), ("root", root), ("skip_sections", skip_key)],
                )

            known = {
                r["path"]: (r["mtime_ns"], r["size"], r["private"])
                for r in self.conn.execute("SELECT path, mtime_ns, size, private FROM files")
            }
            current: dict[str, tuple[int, int]] = {}
            for rel, note in index.notes.items():
                try:
                    st = os.stat(note.abs_path)
                    current[rel] = (st.st_mtime_ns, st.st_size)
                except OSError:
                    current[rel] = (0, len(note.text))

            removed = [p for p in known if p not in current]
            changed = [
                p for p, sig in current.items() if p not in known or known[p][:2] != sig
            ]
            stats.removed = len(removed)
            stats.added = sum(1 for p in changed if p not in known)
            stats.updated = len(changed) - stats.added

            for p in removed + [p for p in changed if p in known]:
                self._delete_file(p)
            for p in changed:
                self._insert_file(index.notes[p], current[p], p in private, skip_sections)

            # Privacy rules may have changed for files whose text did not.
            for p, (_, _, was_private) in known.items():
                if p in current and p not in changed and bool(was_private) != (p in private):
                    self.conn.execute(
                        "UPDATE files SET private = ? WHERE path = ?", (int(p in private), p)
                    )

            # Link resolution depends on the whole vault (a new note can resolve
            # an old roam: link), so links are rewritten whenever anything changed.
            if removed or changed:
                self.conn.execute("DELETE FROM links")
                self.conn.executemany(
                    "INSERT INTO links VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    [
                        (
                            lk.src, lk.line, lk.kind, lk.target, lk.description,
                            lk.heading, lk.resolved, lk.status,
                        )
                        for note in index.notes.values()
                        for lk in note.links
                    ],
                )
                self.conn.execute(
                    "INSERT OR REPLACE INTO meta VALUES ('synced_at', ?)",
                    (time.strftime("%Y-%m-%dT%H:%M:%S"),),
                )
                # Embeddings of text that no chunk has any more.
                self.conn.execute(
                    "DELETE FROM vectors WHERE hash NOT IN "
                    "(SELECT ehash FROM chunks WHERE ehash IS NOT NULL)"
                )
                # Labels too: their topics and keywords describe text that is gone.
                self.conn.execute(
                    "DELETE FROM labels WHERE hash NOT IN "
                    "(SELECT phash FROM chunks WHERE phash IS NOT NULL)"
                )
                self._generation += 1

        stats.chunks = self.conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        stats.seconds = time.perf_counter() - t0
        return stats

    def _delete_file(self, path: str) -> None:
        ids = [r[0] for r in self.conn.execute("SELECT id FROM chunks WHERE path = ?", (path,))]
        if ids:
            self.conn.executemany("DELETE FROM chunks_fts WHERE rowid = ?", [(i,) for i in ids])
        for table, col in (("chunks", "path"), ("files", "path"), ("nodes", "path"),
                           ("aliases", "path")):
            self.conn.execute(f"DELETE FROM {table} WHERE {col} = ?", (path,))

    def _insert_file(
        self,
        note: OrgNote,
        sig: tuple[int, int],
        private: bool,
        skip_sections: frozenset[str],
    ) -> None:
        jd = note.journal_date
        nd = note_day(note)
        self.conn.execute(
            "INSERT INTO files VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                note.path, sig[0], sig[1], note.kind, note.node_id, note.display_title,
                note.category, " ".join(note.tags), json.dumps(note.aliases),
                jd.isoformat() if jd else None, nd.isoformat() if nd else None,
                note.words, int(private),
            ),
        )
        node_rows = []
        if note.node_id:
            node_rows.append((note.node_id, note.path, None, note.display_title, 0, note.kind))
        for h in note.headings:
            if h.node_id:
                node_rows.append((h.node_id, note.path, h.title, h.title, h.line, note.kind))
        self.conn.executemany("INSERT INTO nodes VALUES (?, ?, ?, ?, ?, ?)", node_rows)
        self.conn.executemany(
            "INSERT INTO aliases VALUES (?, ?, ?)",
            [(note.node_id, note.path, a) for a in note.aliases],
        )

        names = " ".join([note.display_title, *note.aliases, *note.tags]).replace("_", " ")
        chunks = chunk_note(note, skip_sections=skip_sections)
        if not chunks:
            # Keep every note findable by name even when it has no body text.
            chunks = [Chunk(note.path, note.node_id, "", 0, [], "")]
        for c in chunks:
            ehash = text_hash(embed_text(note.display_title, c.heading, c.text))
            cur = self.conn.execute(
                "INSERT INTO chunks (path, node_id, heading, line, lines, kind, jday, text, "
                "ehash, phash) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    c.path, c.node_id, c.heading, c.line, json.dumps(c.lines), note.kind,
                    jd.isoformat() if jd else None, c.text, ehash,
                    passage_hash(note.display_title, c.heading, c.text),
                ),
            )
            self.conn.execute(
                "INSERT INTO chunks_fts (rowid, names, heading, text) VALUES (?, ?, ?, ?)",
                (cur.lastrowid, names, c.heading, c.text),
            )

    # ---------------------------------------------------------- search

    def search(
        self,
        query: str,
        *,
        kind: str | None = None,
        since: date | None = None,
        include_private: bool = False,
        cleared_by: str | None = None,
        exclude_paths: Iterable[str] = (),
        limit: int = 50,
        weights: tuple[float, float, float] = (8.0, 3.0, 1.0),
    ) -> list[ChunkHit]:
        """Chunks matching any query word, best BM25 first.

        *weights* rank a match in the note's names, the heading path and the
        text.  *since* keeps journal days on or after that date only.
        """
        terms = fts_terms(query)
        if not terms:
            return []
        sql = [
            "SELECT c.*, -bm25(chunks_fts, ?, ?, ?) AS score",
            "FROM chunks_fts JOIN chunks c ON c.id = chunks_fts.rowid",
            "JOIN files f ON f.path = c.path",
            "WHERE chunks_fts MATCH ?",
        ]
        params: list[object] = [*weights, fts_query(terms)]
        if not include_private:
            sql.append("AND f.private = 0")
        if cleared_by:
            sql.append(_CLEARED_SQL)
            params.append(cleared_by)
        if kind:
            sql.append("AND c.kind = ?")
            params.append(kind)
        if since:
            sql.append("AND c.jday >= ?")
            params.append(since.isoformat())
        excluded = list(exclude_paths)
        if excluded:
            sql.append(f"AND c.path NOT IN ({','.join('?' * len(excluded))})")
            params.extend(excluded)
        sql.append("ORDER BY score DESC LIMIT ?")
        params.append(limit)
        try:
            with self._lock:
                rows = self.conn.execute("\n".join(sql), params).fetchall()
        except sqlite3.OperationalError as exc:
            if "no such table" in str(exc):
                return []  # never synced
            raise
        return [
            ChunkHit(
                id=r["id"], path=r["path"], node_id=r["node_id"], heading=r["heading"],
                line=r["line"], lines=json.loads(r["lines"] or "[]"), kind=r["kind"],
                jday=r["jday"], text=r["text"], score=r["score"],
            )
            for r in rows
        ]

    # ------------------------------------------------------- embeddings

    def pending_embeddings(self, model: str, limit: int | None = None) -> list[tuple[str, str]]:
        """(hash, text) of distinct chunk texts with no vector for *model* yet."""
        sql = (
            "SELECT c.ehash, f.title, c.heading, c.text FROM chunks c "
            "JOIN files f ON f.path = c.path "
            "LEFT JOIN vectors v ON v.hash = c.ehash AND v.model = ? "
            "WHERE v.hash IS NULL AND c.ehash IS NOT NULL GROUP BY c.ehash "
            "ORDER BY MAX(COALESCE(c.jday, '')) DESC"
        )
        params: list[object] = [model]
        if limit:
            sql += " LIMIT ?"
            params.append(limit)
        try:
            with self._lock:
                rows = self.conn.execute(sql, params).fetchall()
        except sqlite3.OperationalError as exc:
            if "no such table" in str(exc):
                return []
            raise
        return [(r[0], embed_text(r[1] or "", r[2] or "", r[3] or "")) for r in rows]

    def embed_pending(
        self,
        embedder: VaultEmbedder,
        *,
        batch_size: int = 32,
        limit: int | None = None,
        progress: Callable[[int, int], None] | None = None,
        should_stop: Callable[[], bool] | None = None,
    ) -> int:
        """Embed chunks that have no vector for ``embedder.model``; returns how many.

        Newest journal days go first, so a partial run still covers recent work.
        The database lock is held only while reading and writing, never while
        the embedder runs, so searches keep working during a long run.
        """
        import numpy as np

        pending = self.pending_embeddings(embedder.model, limit)
        done = 0
        for start in range(0, len(pending), batch_size):
            if should_stop is not None and should_stop():
                break
            batch = pending[start : start + batch_size]
            vecs = embedder.embed_documents([t for _, t in batch])
            rows = []
            for (h, _), v in zip(batch, vecs, strict=True):
                arr = np.asarray(v, dtype=np.float32)
                norm = float(np.linalg.norm(arr))
                if norm > 0:
                    arr = arr / norm
                rows.append((h, embedder.model, int(arr.shape[0]), arr.tobytes()))
            with self._lock, self.conn:
                self.conn.executemany("INSERT OR REPLACE INTO vectors VALUES (?, ?, ?, ?)", rows)
                self._generation += 1
            done += len(rows)
            if progress is not None:
                progress(done, len(pending))
        return done

    def _vector_matrix(self, model: str) -> tuple[Any, Any]:
        """(chunk ids, unit vectors) for every chunk with a vector for *model*."""
        import numpy as np

        # Another process (the CLI, a second server) may have written vault.db,
        # so the cache key includes the tables' state, not just our own counter.
        state = (self._generation, *self.conn.execute(
            "SELECT (SELECT COUNT(*) FROM vectors WHERE model = ?), "
            "(SELECT MAX(rowid) FROM vectors), (SELECT COUNT(*) FROM chunks), "
            "(SELECT MAX(id) FROM chunks)",
            (model,),
        ).fetchone())
        cached = self._matrix.get(model)
        if cached is not None and cached[0] == state:
            return cached[1], cached[2]
        rows = self.conn.execute(
            "SELECT c.id, v.dim, v.vec FROM chunks c JOIN vectors v "
            "ON v.hash = c.ehash AND v.model = ?",
            (model,),
        ).fetchall()
        dims = {r[1] for r in rows}
        if not rows or len(dims) != 1:
            ids, mat = np.zeros(0, dtype=np.int64), np.zeros((0, 1), dtype=np.float32)
        else:
            ids = np.fromiter((r[0] for r in rows), dtype=np.int64, count=len(rows))
            mat = np.frombuffer(b"".join(r[2] for r in rows), dtype=np.float32).reshape(
                len(rows), dims.pop()
            )
        self._matrix[model] = (state, ids, mat)
        return ids, mat

    def vector_search(
        self,
        query_vec: list[float],
        model: str,
        *,
        kind: str | None = None,
        since: date | None = None,
        include_private: bool = False,
        cleared_by: str | None = None,
        exclude_paths: Iterable[str] = (),
        limit: int = 50,
    ) -> list[ChunkHit]:
        """Chunks nearest to *query_vec* (cosine), same filters as :meth:`search`."""
        import numpy as np

        with self._lock:
            try:
                ids, mat = self._vector_matrix(model)
            except sqlite3.OperationalError as exc:
                if "no such table" in str(exc):
                    return []
                raise
            if len(ids) == 0:
                return []
            q = np.asarray(query_vec, dtype=np.float32)
            if q.shape[0] != mat.shape[1]:
                return []
            norm = float(np.linalg.norm(q))
            scores = mat @ (q / norm if norm > 0 else q)
            take = min(len(ids), max(limit * 8, 200))
            top = np.argpartition(-scores, take - 1)[:take]
            by_id = {int(ids[i]): float(scores[i]) for i in top}

            sql = [
                "SELECT c.* FROM chunks c JOIN files f ON f.path = c.path",
                f"WHERE c.id IN ({','.join('?' * len(by_id))})",
            ]
            params: list[object] = list(by_id)
            if not include_private:
                sql.append("AND f.private = 0")
            if cleared_by:
                sql.append(_CLEARED_SQL)
                params.append(cleared_by)
            if kind:
                sql.append("AND c.kind = ?")
                params.append(kind)
            if since:
                sql.append("AND c.jday >= ?")
                params.append(since.isoformat())
            excluded = list(exclude_paths)
            if excluded:
                sql.append(f"AND c.path NOT IN ({','.join('?' * len(excluded))})")
                params.extend(excluded)
            rows = self.conn.execute("\n".join(sql), params).fetchall()
        hits = [
            ChunkHit(
                id=r["id"], path=r["path"], node_id=r["node_id"], heading=r["heading"],
                line=r["line"], lines=json.loads(r["lines"] or "[]"), kind=r["kind"],
                jday=r["jday"], text=r["text"], score=by_id[r["id"]],
            )
            for r in rows
        ]
        hits.sort(key=lambda h: -h.score)
        return hits[:limit]

    def embedded_count(self, model: str) -> int:
        with self._lock:
            try:
                return self.conn.execute(
                    "SELECT COUNT(*) FROM chunks c JOIN vectors v "
                    "ON v.hash = c.ehash AND v.model = ?",
                    (model,),
                ).fetchone()[0]
            except sqlite3.OperationalError:
                return 0

    # ---------------------------------------------------------- labels

    def label_pending(
        self,
        labeler: Any,
        *,
        limit: int | None = None,
        progress: Callable[[int, int], None] | None = None,
    ) -> int:
        """Label passages *labeler* has not judged yet, newest journals first.

        Each label is saved as it is made, so a run can be stopped and resumed.
        """
        sql = (
            "SELECT c.phash, f.title, c.heading, c.text FROM chunks c "
            "JOIN files f ON f.path = c.path "
            "LEFT JOIN labels l ON l.hash = c.phash AND l.model = ? "
            "WHERE l.hash IS NULL AND c.text != '' GROUP BY c.phash "
            "ORDER BY MAX(COALESCE(c.jday, '')) DESC, c.phash"
        )
        params: list[object] = [labeler.key]
        if limit:
            sql += " LIMIT ?"
            params.append(limit)
        with self._lock:
            pending = self.conn.execute(sql, params).fetchall()
        for done, (phash, title, heading, text) in enumerate(pending, 1):
            label = labeler.label(title or "", heading or "", text)
            with self._lock, self.conn:
                self.conn.execute(
                    "INSERT OR REPLACE INTO labels VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (
                        phash, labeler.key, label.audience, label.kind,
                        json.dumps(label.topics), json.dumps(label.keywords), label.reason,
                    ),
                )
            if progress is not None:
                progress(done, len(pending))
        return len(pending)

    def label_counts(self, key: str) -> dict[str, int]:
        """Passages per audience for label set *key*, plus ``unlabelled``."""
        with self._lock:
            rows = self.conn.execute(
                "SELECT COALESCE(l.audience, 'unlabelled'), COUNT(*) FROM chunks c "
                "LEFT JOIN labels l ON l.hash = c.phash AND l.model = ? "
                "WHERE c.text != '' GROUP BY 1",
                (key,),
            ).fetchall()
        return {r[0]: r[1] for r in rows}

    def label_topics(
        self, key: str, *, since: date | None = None
    ) -> list[tuple[str, str, int, str]]:
        """(topic, kind, passages, last day) over every passage, private ones too.

        For local use only: topic names of private passages are private.
        """
        seen: dict[tuple[str, str], tuple[int, str]] = {}
        with self._lock:
            rows = self.conn.execute(
                "SELECT l.topics, l.kind, COALESCE(c.jday, '') FROM labels l "
                "JOIN chunks c ON c.phash = l.hash WHERE l.model = ? "
                "AND COALESCE(c.jday, '') >= ?",
                (key, since.isoformat() if since else ""),
            ).fetchall()
        for topics, kind, day in rows:
            for topic in json.loads(topics or "[]"):
                n, last = seen.get((topic.lower(), kind), (0, ""))
                seen[(topic.lower(), kind)] = (n + 1, max(last, day))
        out = [(t, k, n, last) for (t, k), (n, last) in seen.items()]
        return sorted(out, key=lambda r: (-r[2], r[0]))

    def cleared_hashes(self, key: str) -> frozenset[str]:
        """Hashes of the passages label set *key* cleared for the cloud."""
        with self._lock:
            rows = self.conn.execute(
                "SELECT hash FROM labels WHERE model = ? AND audience = 'cloud'", (key,)
            ).fetchall()
        return frozenset(r[0] for r in rows)

    def label_stamp(self) -> tuple[int, int]:
        """Changes whenever labels are added or dropped, by any process."""
        with self._lock:
            return tuple(
                self.conn.execute(
                    "SELECT COUNT(*), COALESCE(MAX(rowid), 0) FROM labels"
                ).fetchone()
            )

    # ----------------------------------------------------------- stats

    def stats(self) -> dict[str, object]:
        with self._lock:
            return self._stats()

    def _stats(self) -> dict[str, object]:
        q = self.conn.execute

        def count(sql: str) -> int:
            try:
                return q(sql).fetchone()[0]
            except sqlite3.OperationalError:
                return 0

        return {
            "path": str(self.path) if self.path else ":memory:",
            "schema": self._meta("schema"),
            "root": self._meta("root"),
            "synced_at": self._meta("synced_at"),
            "files": count("SELECT COUNT(*) FROM files"),
            "private_files": count("SELECT COUNT(*) FROM files WHERE private = 1"),
            "nodes": count("SELECT COUNT(*) FROM nodes"),
            "links": count("SELECT COUNT(*) FROM links"),
            "chunks": count("SELECT COUNT(*) FROM chunks"),
            "vectors": count("SELECT COUNT(*) FROM vectors"),
            "vector_models": ", ".join(
                r[0] for r in q("SELECT DISTINCT model FROM vectors").fetchall()
            ) or None,
            "bytes": self.path.stat().st_size if self.path and self.path.exists() else None,
        }
