"""Parse an org-roam vault into a note-level link graph.

Pure standard library so it can run anywhere (no model, no org-roam.db).

What is parsed per ``.org`` file:

- the file-level property drawer (``:ID:``, ``:ROAM_ALIASES:``, ``:ROAM_REFS:``)
- ``#+title:``, ``#+filetags:`` (and legacy ``#+roam_tags:``), ``#+category:``
- headings, and ``:ID:`` drawers directly under a heading
- every bracket link ``[[target]]`` / ``[[target][description]]`` outside
  source and example blocks

Links are classified by kind and resolved to a note path where possible:

- ``id:``   -> the note owning that ID (file or heading ID)
- ``roam:`` -> the note whose title or alias matches (case-insensitive)
- ``file:`` -> the ``.org`` file at that path (relative to the linking file)
- anything else (``https:``, ``django:``, fuzzy ``[[Some text]]``) is kept for
  statistics but never becomes a graph edge.
"""

from __future__ import annotations

import os
import re
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

DEFAULT_EXCLUDE_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".journaler",
        "scratch",
        "node_modules",
        "__pycache__",
        ".venv",
        "venv",
        # Review output from ``engineering-hub vault review``: proposals, not notes.
        "note-reviews",
        # Output of ``engineering-hub vault postmortem draft|patterns``.
        "postmortem-drafts",
        "postmortem-reviews",
        # Output of ``engineering-hub vault links suggest``.
        "link-suggestions",
    }
)

_PROP_LINE_RE = re.compile(r"^\s*:([A-Za-z_][\w-]*):\s*(.*?)\s*$")
_HEADING_RE = re.compile(r"^(\*+)\s+(.*?)\s*$")
_KEYWORD_RE = re.compile(r"^\s*#\+([A-Za-z_]+)(:?)\s*(.*?)\s*$")
_LINK_RE = re.compile(r"\[\[([^\[\]]+)\](?:\[([^\[\]]*)\])?\]")
_SCHEME_RE = re.compile(r"^([A-Za-z][\w+.-]*):(.*)$", re.DOTALL)
_BLOCK_BEGIN_RE = re.compile(r"^\s*#\+begin_(src|example|export|quote|verse)\b", re.I)
_BLOCK_END_RE = re.compile(r"^\s*#\+end_(src|example|export|quote|verse)\b", re.I)
_DATE_IN_NAME_RE = re.compile(r"(\d{4})-(\d{2})-(\d{2})")
_MD_HEADING_RE = re.compile(r"^#{1,6}\s+\S")
_ALIAS_TOKEN_RE = re.compile(r'"([^"]+)"|(\S+)')
_TODO_KEYWORDS = ("TODO ", "DONE ", "NEXT ", "WAIT ", "PROPOSED ", "ACCEPTED ", "REJECTED ")
_TRAILING_TAGS_RE = re.compile(r"\s+:[\w@#%:-]+:\s*$")

# Link kinds that can become graph edges.
GRAPH_LINK_KINDS = frozenset({"id", "roam", "file"})


@dataclass
class Heading:
    """A heading inside a note."""

    level: int
    title: str
    line: int  # 0-based line index of the heading itself
    end_line: int  # exclusive: first line of the next same-or-higher heading
    node_id: str | None = None


@dataclass
class Link:
    """A bracket link found in a note."""

    src: str  # vault-relative path of the linking note
    line: int  # 0-based line index
    kind: str  # id | roam | file | https | django | fuzzy | ...
    target: str  # raw target after the scheme
    description: str | None
    heading: str | None  # enclosing heading title, if any
    resolved: str | None = None  # vault-relative path of the target note
    status: str = "external"  # resolved | dead_id | unresolved_roam | absolute_file
    #                           missing_file | non_org_file | external | fuzzy


@dataclass
class Mention:
    """A note title or alias that appears in another note without a link."""

    src: str
    target: str
    term: str
    line: int
    context: str


@dataclass
class OrgNote:
    """One ``.org`` file."""

    path: str  # vault-relative, forward slashes
    abs_path: Path
    node_id: str | None = None
    title: str | None = None
    aliases: list[str] = field(default_factory=list)
    refs: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    filetags_line: str | None = None
    legacy_roam_tags: bool = False
    category: str | None = None
    headings: list[Heading] = field(default_factory=list)
    links: list[Link] = field(default_factory=list)
    lines: list[str] = field(default_factory=list)
    words: int = 0
    markdown_heading_lines: int = 0

    @property
    def kind(self) -> str:
        """Coarse note kind from its location: journal, project, reference, hub, other."""
        top = self.path.split("/", 1)[0]
        if top in ("journal", "journals", "dailies", "daily"):
            return "journal"
        if top == "projects":
            return "project"
        if top == "references":
            return "reference"
        if top == "engineering-hub":
            return "agent"
        if "/" not in self.path:
            return "root"
        return "other"

    @property
    def journal_date(self) -> date | None:
        """Date for journal notes named ``YYYY-MM-DD.org``."""
        if self.kind != "journal":
            return None
        m = _DATE_IN_NAME_RE.search(Path(self.path).name)
        if not m:
            return None
        try:
            return date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        except ValueError:
            return None

    @property
    def display_title(self) -> str:
        return self.title or Path(self.path).stem

    @property
    def text(self) -> str:
        return "\n".join(self.lines)

    @property
    def filetags_malformed(self) -> bool:
        if not self.filetags_line:
            return False
        return not re.match(r"^\s*#\+filetags:\s*(:[^\s:]+)+:\s*$", self.filetags_line, re.I)

    def heading_by_title(self, title: str) -> Heading | None:
        want = title.strip().lower()
        for h in self.headings:
            if h.title.lower() == want:
                return h
        return None


def _clean_heading_title(raw: str) -> str:
    title = _TRAILING_TAGS_RE.sub("", raw).strip()
    for kw in _TODO_KEYWORDS:
        if title.startswith(kw):
            title = title[len(kw):].strip()
            break
    return title


def _split_tags(value: str) -> list[str]:
    return [t for t in value.strip().split(":") if t.strip()]


def _parse_aliases(value: str) -> list[str]:
    out: list[str] = []
    for quoted, bare in _ALIAS_TOKEN_RE.findall(value):
        alias = (quoted or bare).strip()
        if alias:
            out.append(alias)
    return out


def parse_org_file(abs_path: Path, rel_path: str) -> OrgNote:
    """Parse a single org file into an :class:`OrgNote`."""
    text = abs_path.read_text(encoding="utf-8", errors="replace")
    return parse_org_text(text, rel_path, abs_path)


def parse_org_text(text: str, rel_path: str, abs_path: Path | None = None) -> OrgNote:
    """Parse org text (for example an older git revision) into an :class:`OrgNote`."""
    if abs_path is None:
        abs_path = Path(rel_path)
    lines = text.splitlines()
    note = OrgNote(path=rel_path, abs_path=abs_path, lines=lines)

    in_drawer = False
    drawer_owner: Heading | None = None  # None while in the file-level drawer
    drawer_is_file_level = False
    in_block = False
    seen_heading = False
    current: Heading | None = None
    stack: list[Heading] = []

    for i, line in enumerate(lines):
        if in_block:
            if _BLOCK_END_RE.match(line):
                in_block = False
            continue
        if _BLOCK_BEGIN_RE.match(line):
            in_block = True
            continue

        hm = _HEADING_RE.match(line)
        if hm and not in_drawer:
            level = len(hm.group(1))
            h = Heading(
                level=level,
                title=_clean_heading_title(hm.group(2)),
                line=i,
                end_line=len(lines),
            )
            while stack and stack[-1].level >= level:
                stack.pop().end_line = i
            stack.append(h)
            note.headings.append(h)
            current = h
            seen_heading = True
            continue

        stripped = line.strip()
        if stripped.upper() == ":PROPERTIES:":
            in_drawer = True
            drawer_is_file_level = not seen_heading
            # A heading drawer must sit directly under its heading (planning lines allowed).
            drawer_owner = current if seen_heading else None
            continue
        if in_drawer:
            if stripped.upper() == ":END:":
                in_drawer = False
                continue
            pm = _PROP_LINE_RE.match(line)
            if pm:
                key, value = pm.group(1).upper(), pm.group(2)
                if key == "ID" and value:
                    if drawer_is_file_level and note.node_id is None:
                        note.node_id = value
                    elif drawer_owner is not None and drawer_owner.node_id is None:
                        drawer_owner.node_id = value
                elif key == "ROAM_ALIASES" and drawer_is_file_level:
                    note.aliases.extend(_parse_aliases(value))
                elif key == "ROAM_REFS" and drawer_is_file_level:
                    note.refs.extend(value.split())
            continue

        km = _KEYWORD_RE.match(line)
        if km:
            key = km.group(1).lower()
            value = km.group(3)
            if key == "title" and note.title is None:
                note.title = value.strip() or None
            elif key == "filetags":
                note.filetags_line = line
                note.tags = _split_tags(value)
            elif key == "roam_tags":
                note.legacy_roam_tags = True
                if not note.tags:
                    note.tags = [t for t in re.split(r"[\s:]+", value) if t]
            elif key == "category":
                note.category = value.strip() or None
            continue

        if _MD_HEADING_RE.match(line):
            note.markdown_heading_lines += 1
        note.words += len(line.split())

        for lm in _LINK_RE.finditer(line):
            raw_target, desc = lm.group(1).strip(), lm.group(2)
            sm = _SCHEME_RE.match(raw_target)
            if sm and not raw_target.startswith("/"):
                kind, target = sm.group(1).lower(), sm.group(2).strip()
            else:
                kind, target = "fuzzy", raw_target
            note.links.append(
                Link(
                    src=rel_path,
                    line=i,
                    kind=kind,
                    target=target,
                    description=desc,
                    heading=current.title if current else None,
                    status="fuzzy" if kind == "fuzzy" else "external",
                )
            )

    for h in stack:
        h.end_line = len(lines)
    return note


class VaultIndex:
    """All notes in a vault plus the resolved link graph."""

    def __init__(self, root: Path, notes: dict[str, OrgNote]) -> None:
        self.root = root
        self.notes = notes
        self.ids: dict[str, tuple[str, str | None]] = {}
        self.duplicate_ids: list[tuple[str, str, str]] = []
        self.title_index: dict[str, list[str]] = defaultdict(list)
        self.edges: dict[tuple[str, str], int] = defaultdict(int)
        self.out_links: dict[str, set[str]] = defaultdict(set)
        self.in_links: dict[str, set[str]] = defaultdict(set)
        self._index_ids_and_titles()
        self._resolve_links()

    # ------------------------------------------------------------------ build

    @classmethod
    def build(
        cls,
        root: Path,
        exclude_dirs: frozenset[str] | set[str] = DEFAULT_EXCLUDE_DIRS,
    ) -> "VaultIndex":
        """Walk *root* and parse every ``.org`` file not under an excluded dir."""
        root = Path(root).expanduser().resolve()
        if not root.is_dir():
            raise FileNotFoundError(f"Vault root not found: {root}")
        notes: dict[str, OrgNote] = {}
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = sorted(
                d for d in dirnames if d not in exclude_dirs and not d.startswith(".")
            )
            for name in sorted(filenames):
                if not name.endswith(".org") or name.startswith((".#", "#")):
                    continue
                abs_path = Path(dirpath) / name
                rel = abs_path.relative_to(root).as_posix()
                try:
                    notes[rel] = parse_org_file(abs_path, rel)
                except OSError:
                    continue
        return cls(root, notes)

    def _index_ids_and_titles(self) -> None:
        for rel, note in self.notes.items():
            owned: list[tuple[str, str | None]] = []
            if note.node_id:
                owned.append((note.node_id, None))
            owned.extend((h.node_id, h.title) for h in note.headings if h.node_id)
            for node_id, heading in owned:
                if node_id in self.ids and self.ids[node_id][0] != rel:
                    self.duplicate_ids.append((node_id, rel, self.ids[node_id][0]))
                    continue
                self.ids.setdefault(node_id, (rel, heading))
            for name in [note.title, *note.aliases]:
                if name:
                    key = name.strip().lower()
                    if rel not in self.title_index[key]:
                        self.title_index[key].append(rel)

    def _resolve_links(self) -> None:
        for rel, note in self.notes.items():
            for link in note.links:
                target_rel: str | None = None
                if link.kind == "id":
                    hit = self.ids.get(link.target)
                    if hit:
                        target_rel = hit[0]
                    else:
                        link.status = "dead_id"
                elif link.kind == "roam":
                    cands = self.title_index.get(link.target.strip().lower())
                    if cands:
                        target_rel = cands[0]
                    else:
                        link.status = "unresolved_roam"
                elif link.kind == "file":
                    path_part = link.target.split("::", 1)[0]
                    if path_part.startswith(("/", "~")):
                        # Flagged even when it resolves: absolute paths break on
                        # another machine or after the vault moves.
                        link.status = "absolute_file"
                        r = self._rel_if_inside(Path(path_part).expanduser())
                        target_rel = r if r in self.notes else None
                    else:
                        candidate = (note.abs_path.parent / path_part).resolve()
                        if not candidate.exists():
                            link.status = "missing_file"
                        else:
                            r = self._rel_if_inside(candidate)
                            if r and r in self.notes:
                                target_rel = r
                            else:
                                link.status = "non_org_file"
                if target_rel is not None:
                    link.resolved = target_rel
                    if link.status != "absolute_file":
                        link.status = "resolved"
                    if target_rel != rel:
                        self.edges[(rel, target_rel)] += 1
                        self.out_links[rel].add(target_rel)
                        self.in_links[target_rel].add(rel)

    def _rel_if_inside(self, path: Path) -> str | None:
        try:
            return path.resolve().relative_to(self.root).as_posix()
        except (ValueError, OSError):
            return None

    # ----------------------------------------------------------------- lookup

    def find(self, query: str) -> OrgNote | None:
        """Find a note by vault-relative path, absolute path, ID, title or alias."""
        q = query.strip()
        if not q:
            return None
        if q.startswith("id:"):
            q = q[3:]
        if q in self.notes:
            return self.notes[q]
        p = Path(q).expanduser()
        if p.is_absolute():
            rel = self._rel_if_inside(p)
            if rel and rel in self.notes:
                return self.notes[rel]
        if q in self.ids:
            return self.notes[self.ids[q][0]]
        cands = self.title_index.get(q.lower())
        if cands:
            return self.notes[cands[0]]
        # Last resort: unique filename stem match
        stems = [n for n in self.notes.values() if Path(n.path).stem.lower() == q.lower()]
        return stems[0] if len(stems) == 1 else None

    def neighbours(self, rel: str) -> tuple[list[str], list[str]]:
        """Return (outgoing, incoming) neighbour paths for a note."""
        return sorted(self.out_links.get(rel, ())), sorted(self.in_links.get(rel, ()))

    def degree(self, rel: str) -> int:
        return len(self.out_links.get(rel, ())) + len(self.in_links.get(rel, ()))

    def components(self) -> list[list[str]]:
        """Connected components of the undirected note graph, largest first."""
        adj: dict[str, set[str]] = defaultdict(set)
        for a, b in self.edges:
            adj[a].add(b)
            adj[b].add(a)
        seen: set[str] = set()
        comps: list[list[str]] = []
        for start in self.notes:
            if start in seen:
                continue
            seen.add(start)
            stack, comp = [start], []
            while stack:
                x = stack.pop()
                comp.append(x)
                for y in adj[x]:
                    if y not in seen:
                        seen.add(y)
                        stack.append(y)
            comps.append(sorted(comp))
        comps.sort(key=len, reverse=True)
        return comps

    # --------------------------------------------------------------- mentions

    def mention_terms(self, min_len: int = 4) -> dict[str, str]:
        """Map of lower-cased match term -> target note path.

        Uses titles and ``ROAM_ALIASES`` of non-journal notes.  Underscore and
        hyphen spellings are expanded to spaces too.  Terms shared by several
        notes are dropped as ambiguous.  All-caps aliases of 3+ characters
        (``LVT``, ``STC``) are kept even below *min_len*.
        """
        owners: dict[str, set[str]] = defaultdict(set)
        for rel, note in self.notes.items():
            if note.kind in ("journal", "agent"):
                continue
            names = [n for n in [note.title, *note.aliases] if n]
            for name in names:
                base = name.strip()
                is_acronym = base.isupper() and len(base) >= 3
                if len(base) < min_len and not is_acronym:
                    continue
                variants = {base, base.replace("_", " "), base.replace("-", " ")}
                for v in variants:
                    v = re.sub(r"\s+", " ", v).strip()
                    if v:
                        owners[v.lower() if not is_acronym else v].add(rel)
        return {term: next(iter(rels)) for term, rels in owners.items() if len(rels) == 1}

    def unlinked_mentions(
        self,
        src: str | None = None,
        min_len: int = 4,
        max_per_pair: int = 1,
    ) -> list[Mention]:
        """Find titles/aliases mentioned in text with no link to that note.

        If *src* is given only that note is scanned.  One mention per
        (source, target) pair is returned by default.
        """
        terms = self.mention_terms(min_len=min_len)
        if not terms:
            return []
        # Acronym keys keep their case and match case-sensitively; the rest are folded.
        cs_terms = {t: r for t, r in terms.items() if t.isupper()}
        ci_terms = {t: r for t, r in terms.items() if not t.isupper()}
        ci_re = _alternation(ci_terms, flags=re.IGNORECASE)
        cs_re = _alternation(cs_terms, flags=0)

        targets = [self.notes[src]] if src else list(self.notes.values())
        out: list[Mention] = []
        for note in targets:
            linked = self.out_links.get(note.path, set())
            counts: dict[str, int] = defaultdict(int)
            in_block = False
            in_drawer = False
            for i, line in enumerate(note.lines):
                if in_block:
                    in_block = not _BLOCK_END_RE.match(line)
                    continue
                if _BLOCK_BEGIN_RE.match(line):
                    in_block = True
                    continue
                s = line.strip()
                if s.upper() == ":PROPERTIES:":
                    in_drawer = True
                    continue
                if in_drawer:
                    in_drawer = s.upper() != ":END:"
                    continue
                if _KEYWORD_RE.match(line):
                    continue
                plain = _LINK_RE.sub(" ", line)
                for rx, table, fold in ((ci_re, ci_terms, True), (cs_re, cs_terms, False)):
                    if rx is None:
                        continue
                    for m in rx.finditer(plain):
                        key = m.group(0).lower() if fold else m.group(0)
                        key = re.sub(r"\s+", " ", key)
                        target = table.get(key)
                        if not target or target == note.path or target in linked:
                            continue
                        if counts[target] >= max_per_pair:
                            continue
                        counts[target] += 1
                        out.append(
                            Mention(
                                src=note.path,
                                target=target,
                                term=m.group(0),
                                line=i,
                                context=line.strip()[:200],
                            )
                        )
        return out


def _alternation(terms: dict[str, str], flags: int) -> re.Pattern[str] | None:
    if not terms:
        return None
    # Longest first so "LVT alert system" wins over "LVT".
    parts = sorted(terms, key=len, reverse=True)
    body = "|".join(re.escape(p).replace(r"\ ", r"\s+") for p in parts)
    return re.compile(r"(?<![\w/])(?:" + body + r")(?![\w/])", flags)
