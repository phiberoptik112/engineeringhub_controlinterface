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

The index is rebuilt automatically when any ``.org`` file changes (checked at
most every ``refresh_interval`` seconds).  When *privacy* rules are given,
private notes are dropped before anything is returned, which is what the MCP
layer does because its callers are cloud models.

Never edits notes.  Pure standard library apart from the package's own index.
"""

from __future__ import annotations

import os
import re
import threading
import time
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Protocol

from engineering_hub.vault.index import (
    DEFAULT_EXCLUDE_DIRS,
    Heading,
    OrgNote,
    VaultIndex,
)
from engineering_hub.vault.librarian import AGENT_HEADINGS, _fold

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

    def to_dict(self) -> dict[str, Any]:
        d = self.node.to_dict()
        d.update({"score": round(self.score, 2), "snippet": self.snippet})
        if self.line is not None:
            d["line"] = self.line + 1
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
    ) -> None:
        self.root = Path(root).expanduser().resolve()
        self.privacy = privacy
        self.exclude_dirs = frozenset(exclude_dirs)
        self.refresh_interval = refresh_interval
        self.skip_sections = frozenset(_fold(s) for s in skip_sections)
        self._lock = threading.Lock()
        self._index: VaultIndex | None = None
        self._stamp: tuple[int, float] | None = None
        self._checked_at = 0.0
        self.private_count = 0

    # ------------------------------------------------------------ indexing

    def _fingerprint(self) -> tuple[int, float]:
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
        return count, newest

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
                full = VaultIndex.build(self.root, exclude_dirs=self.exclude_dirs)
                if self.privacy is not None:
                    kept = {p: n for p, n in full.notes.items() if not self.privacy.is_private(n)}
                    self.private_count = len(full.notes) - len(kept)
                    full = VaultIndex(full.root, kept) if self.private_count else full
                self._index = full
                self._stamp = stamp
            return self._index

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
    ) -> list[SearchHit]:
        """Rank nodes by title/alias match, tag match, then body term hits.

        A keyword scorer, not semantic search: good for names, acronyms and
        exact phrases.  Heading nodes are returned when the match is inside
        a heading that has its own ID.
        """
        q = query.strip()
        if not q:
            return []
        q_lower = q.lower()
        terms = _tokens(q) or [q_lower]
        want_tags = {t.lower() for t in tags or []}
        hits: list[SearchHit] = []

        for note in self.index.notes.values():
            if kind and note.kind != kind:
                continue
            jd = note.journal_date
            if since and (jd is None or jd < since):
                continue
            note_tags = {t.lower() for t in note.tags}
            if want_tags and not want_tags <= note_tags:
                continue

            names = [n.lower() for n in [note.display_title, *note.aliases]]
            score = 0.0
            if q_lower in names:
                score += 20
            elif any(q_lower in n for n in names):
                score += 8
            score += 3 * sum(1 for t in terms if t in note_tags)

            best_line, best_line_score = None, 0
            body_hits = 0
            phrase_hit = False
            for i, line in enumerate(note.lines):
                if not _is_content(line):
                    continue
                low = _plain(line).lower()
                ls = sum(1 for t in terms if t in low)
                if len(terms) > 1 and q_lower in low:
                    ls += len(terms)
                    phrase_hit = True
                if ls:
                    body_hits += ls
                    if ls > best_line_score:
                        best_line, best_line_score = i, ls
            if body_hits:
                coverage = len({t for t in terms if t in note.text.lower()}) / len(terms)
                score += min(body_hits, 12) * 0.5 + 6 * coverage + (4 if phrase_hit else 0)
            if score <= 0:
                continue
            # Light recency boost for journals so recent context wins ties.
            if jd is not None:
                age = (date.today() - jd).days
                score += max(0.0, 2.0 - age / 90)

            heading = None
            if best_line is not None:
                owner, _, _ = _section_bounds(note, best_line)
                if owner is not None and owner.node_id:
                    heading = owner
                snippet = _clip(_plain(note.lines[best_line]), 240)
            else:
                first = next(
                    (ln for ln in note.lines if _is_content(ln) and not ln.startswith("*")), ""
                )
                snippet = _clip(_plain(first), 240)
            hits.append(SearchHit(self.ref(note, heading), score, snippet, best_line))

        hits.sort(key=lambda h: (-h.score, h.node.path))
        return hits[:limit]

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
        recent journal sections about it, then a short summary of each linked
        note and backlink.  When *ref_or_query* is not a node, the top search
        hits are packed instead.  Every block names its source ID.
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

        found = self.resolve(ref_or_query)
        if not found:
            hits = self.search(ref_or_query, limit=8)
            if not hits:
                return f"No vault notes match {ref_or_query!r}."
            add(
                f"# Vault context: {ref_or_query}\n\n"
                "No single node matched; top search hits follow."
            )
            for h in hits:
                if not add(f"## {h.node.title}\n{h.node.link} · `{h.node.path}`\n\n> {h.snippet}"):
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
