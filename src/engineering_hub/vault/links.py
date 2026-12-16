"""Propose org-roam links for notes that have none.  Never edits notes.

Two steps per note:

1. **Candidates, no model.**  Every note with an ``:ID:`` (projects, references
   and other non-journal notes by default) is scored against the note being
   linked: exact title or alias mentions, the words of the target's title,
   shared filetags, and TF-IDF word overlap.  The top few become candidates,
   each with a short "why it came up".
2. **Model picks.**  The note text (or, for a long note, the lines most related
   to the candidates) and the candidate list go to the configured LLM in one
   bounded call (default ~8k tokens in).  The model chooses which candidates are
   real links and gives a one-sentence reason and the phrase where the link
   belongs.  Anything it names that is not a candidate is dropped.

With ``use_model=False`` step 2 is skipped and the strongest candidates are
proposed with their heuristic reasons.

Results go to one org review file per run (plus a JSON sidecar), with a
checkbox and a paste-ready ``[[id:...][Title]]`` per link.  ``read_accepted``
reads the ticked boxes back so ``vault links accepted`` can print what to paste
where.  Nothing in this module writes to a note.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any

from engineering_hub.vault.index import OrgNote, VaultIndex
from engineering_hub.vault.review import (
    CHARS_PER_TOKEN,
    _confidence,
    _extract_json,
    _note_excerpt,
    _org_escape,
    estimate_tokens,
)

DEFAULT_MAX_CONTEXT_TOKENS = 8_000
DEFAULT_RESPONSE_TOKENS = 4_000
DEFAULT_CANDIDATES = 12
DEFAULT_MAX_LINKS = 5
DEFAULT_MIN_SCORE = 0.3
# Without a model to judge, only propose candidates with this much evidence.
HEURISTIC_MIN_SCORE = 1.0
DEFAULT_MIN_WORDS = 15
PROMPT_FILENAME = "link-suggester.txt"
OUTPUT_SUBDIR = "link-suggestions"

_BLOCK_BEGIN_RE = re.compile(r"^\s*#\+begin_(src|example|export)\b", re.I)
_BLOCK_END_RE = re.compile(r"^\s*#\+end_(src|example|export)\b", re.I)
_KEYWORD_LINE_RE = re.compile(r"^\s*#\+")
_LINK_RE = re.compile(r"\[\[([^\[\]]+)\](?:\[([^\[\]]*)\])?\]")
_WORD_RE = re.compile(r"[a-z][a-z0-9]{2,}")
_URL_RE = re.compile(r"https?://\S+")
_WS_RE = re.compile(r"\s+")
_LABEL_RE = re.compile(r"^\s*c\s*(\d+)\s*$", re.I)
_ACCEPTED_RE = re.compile(r"^\s*[-+]\s+\[[Xx]\]\s+.*?\[\[id:([^\]\[]+)\](?:\[([^\]\[]*)\])?\]")
_NOTE_PATH_RE = re.compile(r"^\s*:NOTE_PATH:\s*(.+?)\s*$")

STOPWORDS: frozenset[str] = frozenset(
    """
    the and for are but not you all any can had her was one our out has have this that
    with from they will would there their what about which when make like time just him
    know take into year your good some could them see other than then now look only come
    its over think also back after use two how work first well way even new want because
    these give day most more very been were did does doing done being get got going gone
    should may might must shall need needs needed into onto upon per via etc yes yeah okay
    today tomorrow yesterday week weeks month months still really thing things stuff lot
    lots much many few each every here where who whom whose why while during before
    above below under again further once same such own too off same both nor than then
    let lets maybe probably something anything nothing everything someone people bit
    todo done next wait end begin src example properties title filetags http https www
    com org html png jpg pdf file files note notes line lines id roam
    """.split()
)


def tokenize(text: str) -> list[str]:
    """Lower-cased words of 3+ characters, with ``_``/``-`` split and URLs removed."""
    text = _URL_RE.sub(" ", text).lower().replace("_", " ").replace("-", " ")
    return [w for w in _WORD_RE.findall(text) if w not in STOPWORDS]


def content_lines(note: OrgNote) -> list[tuple[int, str]]:
    """(line index, text) for prose and heading lines.

    Drawers, ``#+`` keywords and src/example/export blocks are skipped.  Links
    are replaced by their description (or target) so their words still count.
    """
    out: list[tuple[int, str]] = []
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
        if not s or _KEYWORD_LINE_RE.match(line):
            continue
        text = _LINK_RE.sub(lambda m: m.group(2) or m.group(1).split(":", 1)[-1], line)
        out.append((i, text.rstrip()))
    return out


# --------------------------------------------------------------------------- scoring


class TermStats:
    """Document frequencies and weighted term vectors for every note in the vault."""

    def __init__(self, index: VaultIndex) -> None:
        self.index = index
        self.body_terms: dict[str, Counter[str]] = {}
        df: Counter[str] = Counter()
        for rel, note in index.notes.items():
            terms: Counter[str] = Counter()
            for _, text in content_lines(note):
                terms.update(tokenize(text))
            self.body_terms[rel] = terms
            df.update(set(terms) | set(self.name_terms(note)))
        self.df = df
        self.n_docs = max(1, len(index.notes))
        tag_df: Counter[str] = Counter()
        for note in index.notes.values():
            tag_df.update({t.lower() for t in note.tags})
        self.tag_df = tag_df
        self._vec_cache: dict[tuple[str, bool], dict[str, float]] = {}

    @staticmethod
    def name_terms(note: OrgNote) -> list[str]:
        words: list[str] = []
        for name in [note.title or note.abs_path.stem, *note.aliases]:
            words.extend(tokenize(name))
        return words

    def idf(self, term: str) -> float:
        return math.log((self.n_docs + 1) / (self.df.get(term, 0) + 1)) + 1.0

    def vector(self, rel: str, *, as_target: bool) -> dict[str, float]:
        """Unit TF-IDF vector.  As a target, title/alias/tag/heading words weigh more."""
        key = (rel, as_target)
        if key in self._vec_cache:
            return self._vec_cache[key]
        note = self.index.notes[rel]
        counts: Counter[str] = Counter(self.body_terms.get(rel, {}))
        if as_target:
            for w in self.name_terms(note):
                counts[w] += 4
            for t in note.tags:
                for w in tokenize(t):
                    counts[w] += 2
            for h in note.headings:
                for w in tokenize(h.title):
                    counts[w] += 1
        max_df = 0.4 * self.n_docs
        vec = {
            t: (1.0 + math.log(c)) * self.idf(t)
            for t, c in counts.items()
            if c > 0 and self.df.get(t, 0) <= max_df
        }
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        vec = {t: v / norm for t, v in vec.items()}
        self._vec_cache[key] = vec
        return vec


@dataclass
class Candidate:
    """A note that the note being linked might link to."""

    path: str
    node_id: str
    title: str
    kind: str
    aliases: list[str]
    tags: list[str]
    score: float
    mention: str | None = None
    title_words: list[str] = field(default_factory=list)
    shared_tags: list[str] = field(default_factory=list)
    tag_words: list[str] = field(default_factory=list)
    shared_terms: list[str] = field(default_factory=list)
    line: int | None = None  # 0-based line in the source note where it fits best
    excerpt: str = ""
    label: str = ""

    @property
    def evidence(self) -> str:
        parts: list[str] = []
        if self.mention:
            parts.append(f'names "{self.mention}"')
        if self.title_words:
            parts.append("title words " + ", ".join(self.title_words))
        if self.shared_tags:
            parts.append("shared tags " + ", ".join(f":{t}:" for t in self.shared_tags))
        if self.tag_words:
            parts.append("tag words " + ", ".join(self.tag_words))
        if self.shared_terms:
            parts.append("shared words " + ", ".join(self.shared_terms))
        return "; ".join(parts) or "weak word overlap"


def is_linkable_target(note: OrgNote, *, include_journals: bool = False) -> bool:
    if not note.node_id or note.kind == "agent":
        return False
    return include_journals or note.kind != "journal"


def find_candidates(
    index: VaultIndex,
    stats: TermStats,
    note: OrgNote,
    *,
    limit: int = DEFAULT_CANDIDATES,
    min_score: float = DEFAULT_MIN_SCORE,
    include_journals: bool = False,
) -> list[Candidate]:
    """Score every linkable note against *note*; return the best *limit*, labelled C1..Cn.

    Notes already linked in either direction are skipped (org-roam shows the
    backlink already).
    """
    linked = set(index.out_links.get(note.path, ())) | set(index.in_links.get(note.path, ()))
    src_lines = content_lines(note)
    src_terms = stats.body_terms.get(note.path, Counter())
    src_vec = stats.vector(note.path, as_target=False)
    src_tags = {t.lower() for t in note.tags}
    mentions = {
        m.target: m for m in index.unlinked_mentions(src=note.path, max_per_pair=1)
    }

    out: list[Candidate] = []
    for rel, target in index.notes.items():
        if rel == note.path or rel in linked:
            continue
        if not is_linkable_target(target, include_journals=include_journals):
            continue
        owner = index.ids.get(target.node_id or "")
        if owner is None or owner[0] != rel:
            continue  # duplicate ID: org-roam resolves it to the other file
        score = 0.0
        cand = Candidate(
            path=rel,
            node_id=target.node_id or "",
            title=target.display_title,
            kind=target.kind,
            aliases=list(target.aliases),
            tags=list(target.tags),
            score=0.0,
        )
        m = mentions.get(rel)
        if m is not None:
            score += 2.0
            cand.mention = m.term
            cand.line = m.line

        # Words of the title (not as an exact phrase), weighted by rarity.  A
        # one-word title counts only if the word is fairly rare in the vault.
        tw = sorted(set(stats.name_terms(target)))
        if tw and m is None:
            hit = [w for w in tw if src_terms.get(w)]
            total = sum(stats.idf(w) for w in tw)
            frac = sum(stats.idf(w) for w in hit) / total if total else 0.0
            if hit and (len(tw) > 1 or stats.df.get(tw[0], 0) <= 0.1 * stats.n_docs):
                score += frac
                cand.title_words = hit

        # Shared filetags, and the target's tags used as words in this note
        # (a journal heading "LVT" for notes tagged :lvt:).  Tags most notes
        # carry are ignored.
        common_tag = 0.3 * stats.n_docs
        target_tags = {
            x.lower() for x in target.tags if stats.tag_df.get(x.lower(), 0) <= common_tag
        }
        shared_tags = sorted(src_tags & target_tags)
        # A tag counts as a word only if few notes carry it (":lvt:", not ":project:").
        distinctive = max(4, int(0.02 * stats.n_docs))
        tag_words = sorted(
            t
            for t in target_tags - set(shared_tags)
            if t not in STOPWORDS
            and stats.tag_df.get(t, 0) <= distinctive
            and src_terms.get(t)
        )
        if shared_tags or tag_words:
            score += min(1.2, 0.4 * len(shared_tags) + 0.5 * len(tag_words))
            cand.shared_tags = shared_tags
            cand.tag_words = tag_words

        # TF-IDF overlap.
        tvec = stats.vector(rel, as_target=True)
        contrib = {t: v * tvec[t] for t, v in src_vec.items() if t in tvec}
        cos = sum(contrib.values())
        if cos > 0:
            score += 2.5 * cos
            cand.shared_terms = [
                t for t, _ in sorted(contrib.items(), key=lambda x: -x[1])[:4]
            ]

        cand.score = round(score, 3)
        if cand.score >= min_score:
            out.append(cand)

    out.sort(key=lambda c: (-c.score, c.title.lower()))
    out = out[:limit]
    for i, c in enumerate(out, 1):
        c.label = f"C{i}"
        c.excerpt = _note_excerpt(index.notes[c.path], 220)
        if c.line is None:
            c.line = _best_line(src_lines, set(c.title_words) | set(c.shared_terms))
    return out


def _best_line(lines: list[tuple[int, str]], words: set[str]) -> int | None:
    best, best_hits = None, 0
    for i, text in lines:
        hits = len(words & set(tokenize(text)))
        if hits > best_hits:
            best, best_hits = i, hits
    return best


# --------------------------------------------------------------------------- selection


def note_date(note: OrgNote) -> date | None:
    if note.journal_date:
        return note.journal_date
    try:
        return datetime.fromtimestamp(note.abs_path.stat().st_mtime).date()
    except OSError:
        return None


def select_notes(
    index: VaultIndex,
    *,
    kinds: Iterable[str] | None = None,
    since: date | None = None,
    until: date | None = None,
    include_linked: bool = False,
    min_words: int = DEFAULT_MIN_WORDS,
    skip_paths: set[str] | None = None,
    limit: int = 10,
) -> list[OrgNote]:
    """Notes to suggest links for, newest first.

    By default only notes with no links in or out (orphans) that have some
    prose.  Agent output under ``engineering-hub/`` is never selected.
    """
    kind_set = {k.lower() for k in kinds} if kinds else None
    skip = skip_paths or set()
    picked: list[tuple[date, str, OrgNote]] = []
    for rel, note in index.notes.items():
        if note.kind == "agent" or rel in skip:
            continue
        if kind_set and note.kind not in kind_set:
            continue
        if not include_linked and index.degree(rel) > 0:
            continue
        if note.words < min_words:
            continue
        d = note_date(note) or date.min
        if since and d < since:
            continue
        if until and d > until:
            continue
        picked.append((d, rel, note))
    picked.sort(key=lambda x: (x[0], x[1]), reverse=True)
    notes = [n for _, _, n in picked]
    return notes[:limit] if limit > 0 else notes


# --------------------------------------------------------------------------- context


@dataclass
class LinkContext:
    note_path: str
    note_id: str | None
    title: str
    kind: str
    tags: list[str]
    body: str
    excerpted: bool
    candidates: list[Candidate]
    max_links: int
    max_tokens: int
    note_abs_path: str = ""
    note_date: str = ""

    @property
    def approx_tokens(self) -> int:
        return estimate_tokens(render_link_message(self))


def _fit_body(
    lines: list[tuple[int, str]],
    budget_chars: int,
    focus: dict[int, int],
) -> tuple[str, bool]:
    """Whole text if it fits, else headings plus the lines most related to candidates."""
    full = "\n".join(t for _, t in lines)
    if len(full) <= budget_chars:
        return full, False
    # Rank: candidate-relevant lines first, then headings, then the opening lines.
    rank: dict[int, float] = {}
    for pos, (i, text) in enumerate(lines):
        r = focus.get(i, 0) * 10.0
        if text.lstrip().startswith("*"):
            r += 3.0
        if pos < 8:
            r += 2.0
        rank[pos] = r - pos * 1e-6  # stable: earlier wins ties
    keep: set[int] = set()
    size = 0
    for pos in sorted(rank, key=lambda p: -rank[p]):
        # Keep the neighbours of a focus line for context.
        group = [pos] if not focus.get(lines[pos][0]) else [pos - 1, pos, pos + 1]
        for g in group:
            if g < 0 or g >= len(lines) or g in keep:
                continue
            n = len(lines[g][1]) + 1
            if size + n > budget_chars:
                continue
            keep.add(g)
            size += n
        if size >= budget_chars * 0.97:
            break
    out: list[str] = []
    last = -1
    for pos in sorted(keep):
        if last >= 0 and pos != last + 1:
            out.append("[…]")
        elif last < 0 and pos != 0:
            out.append("[…]")
        out.append(lines[pos][1][:budget_chars])
        last = pos
    if last != len(lines) - 1:
        out.append("[…]")
    return "\n".join(out), True


def build_link_context(
    index: VaultIndex,
    stats: TermStats,
    note: OrgNote,
    *,
    candidates: list[Candidate] | None = None,
    n_candidates: int = DEFAULT_CANDIDATES,
    max_links: int = DEFAULT_MAX_LINKS,
    max_tokens: int = DEFAULT_MAX_CONTEXT_TOKENS,
    include_journals: bool = False,
    min_score: float = DEFAULT_MIN_SCORE,
) -> LinkContext:
    """One bounded model input: the note (or its relevant lines) plus the candidates."""
    if max_tokens < 2_000:
        raise ValueError("max_tokens must be at least 2000")
    if candidates is None:
        candidates = find_candidates(
            index,
            stats,
            note,
            limit=n_candidates,
            min_score=min_score,
            include_journals=include_journals,
        )
    lines = content_lines(note)
    ctx = LinkContext(
        note_path=note.path,
        note_id=note.node_id,
        title=note.display_title,
        kind=note.kind,
        tags=list(note.tags),
        body="",
        excerpted=False,
        candidates=list(candidates),
        max_links=max_links,
        max_tokens=max_tokens,
        note_abs_path=str(note.abs_path),
        note_date=(note.journal_date.isoformat() if note.journal_date else ""),
    )
    # Lines that bear on a candidate get priority when the note must be cut.
    focus: dict[int, int] = defaultdict(int)
    words: set[str] = set()
    for c in candidates:
        words |= set(c.title_words) | set(c.shared_terms)
        words |= set(tokenize(c.mention or ""))
        if c.line is not None:
            focus[c.line] += 2
    for i, text in lines:
        hits = len(words & set(tokenize(text)))
        if hits:
            focus[i] += hits

    while True:
        overhead = len(render_link_message(ctx)) + 50
        budget_chars = max_tokens * CHARS_PER_TOKEN - overhead
        if budget_chars >= 1_500 or not ctx.candidates:
            break
        # Candidate block too large for the budget: drop the weakest.
        ctx.candidates.pop()
    budget_chars = max(budget_chars, 500)
    for _ in range(5):
        ctx.body, ctx.excerpted = _fit_body(lines, budget_chars, focus)
        excess = ctx.approx_tokens - max_tokens
        if excess <= 0:
            break
        # Gap markers and rounding can push it slightly over; shrink and refit.
        budget_chars -= excess * CHARS_PER_TOKEN + 100
        if budget_chars < 500:
            break
    return ctx


def render_link_message(ctx: LinkContext) -> str:
    out: list[str] = []
    out.append(f"# Note: {ctx.title}")
    meta = f"Path: {ctx.note_path} | Kind: {ctx.kind}"
    if ctx.note_date:
        meta += f" ({ctx.note_date})"
    out.append(meta)
    out.append(f"Filetags: {', '.join(ctx.tags) or '(none)'}")
    out.append("")
    if ctx.excerpted:
        out.append(
            "## Note text (long note: headings and the lines most related to the "
            "candidates; […] marks gaps)"
        )
    else:
        out.append("## Note text")
    out.append("<note>")
    out.append(ctx.body)
    out.append("</note>")
    out.append("")
    if ctx.candidates:
        out.append("## Candidate notes (label | title | aliases | tags)")
        for c in ctx.candidates:
            aliases = f" | aka {', '.join(c.aliases)}" if c.aliases else ""
            tags = f" | :{':'.join(c.tags)}:" if c.tags else ""
            out.append(f"{c.label} | {c.title}{aliases}{tags}")
            if c.excerpt:
                out.append(f"   About: {c.excerpt}")
            out.append(f"   Came up because: {c.evidence}")
    else:
        out.append("## Candidate notes")
        out.append("(none)")
    out.append("")
    out.append(
        f"Choose at most {ctx.max_links} candidates this note should link to, or none. "
        "Return the JSON object only."
    )
    return "\n".join(out)


# --------------------------------------------------------------------------- model step

DEFAULT_SYSTEM_PROMPT = """\
You suggest org-roam links for one note in an engineer's knowledge base. A human
reads your suggestions and decides which to add; you never edit the note.

You get the note's text and a short list of candidate notes that a keyword
search found. Choose the candidates the note should link to.

A link is worth adding when the note works on, discusses, decides something
about, or depends on the candidate's subject, so that following the link later
would help. Shared common words alone are not enough. Returning no links is a
good answer when none fit.

Rules:
- Use only candidate labels from the list (C1, C2, ...).
- "where": copy a short phrase (3 to 10 words) from the note where the link
  belongs.
- "reason": one sentence on how the note relates to the candidate.
- "confidence": a number from 0 to 1.
- Answer with one JSON object and nothing else:
{"links": [{"candidate": "C1", "where": "<phrase from the note>",
            "reason": "<one sentence>", "confidence": 0.8}]}
"""


def load_link_prompt(prompts_dir: Path | None) -> str:
    """``link-suggester.txt`` from *prompts_dir* if present, else the built-in prompt."""
    if prompts_dir is not None:
        path = Path(prompts_dir) / PROMPT_FILENAME
        if path.is_file():
            text = path.read_text(encoding="utf-8").strip()
            if text:
                return text
    return DEFAULT_SYSTEM_PROMPT


@dataclass
class LinkSuggestion:
    target_id: str
    target_title: str
    target_path: str
    reason: str
    confidence: float | None
    where: str = ""
    where_found: bool = False
    line: int | None = None  # 0-based
    evidence: str = ""
    source: str = "model"  # model | heuristic
    label: str = ""


@dataclass
class NoteLinkResult:
    note_path: str
    note_id: str | None
    title: str
    kind: str
    note_abs_path: str
    suggestions: list[LinkSuggestion]
    candidates: list[Candidate] = field(default_factory=list)
    dropped: list[dict[str, Any]] = field(default_factory=list)
    parsed: bool = True
    raw: str = ""
    context_tokens: int = 0
    excerpted: bool = False
    error: str | None = None


def _norm(text: str) -> str:
    text = (
        text.replace("’", "'")
        .replace("‘", "'")
        .replace("“", '"')
        .replace("”", '"')
        .replace("…", "...")
    )
    return _WS_RE.sub(" ", text).strip().lower()


def find_phrase(phrase: str, note: OrgNote) -> int | None:
    """0-based line where *phrase* appears (case and spacing ignored), else None."""
    want = _norm(phrase).strip(" .,;:\"'")
    if len(want) < 3:
        return None
    for i, text in content_lines(note):
        if want in _norm(text):
            return i
    # Phrase spanning a line break: search the joined text.
    joined = [(i, _norm(t)) for i, t in content_lines(note)]
    flat = " ".join(t for _, t in joined)
    pos = flat.find(want)
    if pos < 0:
        return None
    acc = 0
    for i, t in joined:
        acc += len(t) + 1
        if acc > pos:
            return i
    return None


def _resolve_candidate(item: dict[str, Any], ctx: LinkContext) -> Candidate | None:
    by_label = {c.label.lower(): c for c in ctx.candidates}
    by_id = {c.node_id: c for c in ctx.candidates}
    by_title = {c.title.lower(): c for c in ctx.candidates}
    for key in ("candidate", "label", "target", "target_id", "id"):
        val = item.get(key)
        if val is None:
            continue
        s = str(val).strip()
        m = _LABEL_RE.match(s)
        if m and f"c{m.group(1)}" in by_label:
            return by_label[f"c{m.group(1)}"]
        if s.lower().startswith("id:"):
            s = s[3:].strip()
        if s in by_id:
            return by_id[s]
        if s.lower() in by_title:
            return by_title[s.lower()]
    title = str(item.get("title") or "").strip().lower()
    return by_title.get(title)


def parse_link_response(raw: str, ctx: LinkContext, note: OrgNote) -> NoteLinkResult:
    """Validate the model's picks against the candidate list.  Unknown targets are dropped."""
    result = NoteLinkResult(
        note_path=ctx.note_path,
        note_id=ctx.note_id,
        title=ctx.title,
        kind=ctx.kind,
        note_abs_path=ctx.note_abs_path,
        suggestions=[],
        candidates=list(ctx.candidates),
        raw=raw,
        context_tokens=ctx.approx_tokens,
        excerpted=ctx.excerpted,
    )
    try:
        data = _extract_json(raw)
    except ValueError:
        if raw.strip().startswith("[") or "[" in raw:
            try:
                data = json.loads(raw[raw.find("[") : raw.rfind("]") + 1])
            except (json.JSONDecodeError, ValueError):
                result.parsed = False
                return result
        else:
            result.parsed = False
            return result
    if isinstance(data, dict):
        items = data.get("links")
        if items is None:
            items = data.get("suggestions", [])
    elif isinstance(data, list):
        items = data
    else:
        result.parsed = False
        return result
    if not isinstance(items, list):
        items = []

    seen: set[str] = set()
    kept: list[LinkSuggestion] = []
    for item in items:
        if not isinstance(item, dict):
            result.dropped.append({"item": item, "reason": "not an object"})
            continue
        cand = _resolve_candidate(item, ctx)
        if cand is None:
            result.dropped.append({"item": item, "reason": "not one of the candidates"})
            continue
        if cand.node_id in seen:
            result.dropped.append({"item": item, "reason": "duplicate"})
            continue
        seen.add(cand.node_id)
        where = str(item.get("where") or "").strip()
        line = find_phrase(where, note) if where else None
        reason = str(item.get("reason") or item.get("rationale") or "").strip()
        kept.append(
            LinkSuggestion(
                target_id=cand.node_id,
                target_title=cand.title,
                target_path=cand.path,
                reason=reason or cand.evidence,
                confidence=_confidence(item.get("confidence")),
                where=where,
                where_found=line is not None,
                line=line if line is not None else cand.line,
                evidence=cand.evidence,
                source="model",
                label=cand.label,
            )
        )
    kept.sort(key=lambda s: -(s.confidence or 0.0))
    for extra in kept[ctx.max_links :]:
        result.dropped.append({"item": extra.label, "reason": "over the per-note limit"})
    result.suggestions = kept[: ctx.max_links]
    return result


def heuristic_result(
    ctx: LinkContext,
    *,
    min_score: float = HEURISTIC_MIN_SCORE,
) -> NoteLinkResult:
    """Propose the strongest candidates without a model, with their evidence as the reason."""
    sugs = [
        LinkSuggestion(
            target_id=c.node_id,
            target_title=c.title,
            target_path=c.path,
            reason=c.evidence,
            confidence=round(min(0.9, c.score / 3.0), 2),
            line=c.line,
            evidence=c.evidence,
            source="heuristic",
            label=c.label,
        )
        for c in ctx.candidates
        if c.score >= min_score
    ][: ctx.max_links]
    return NoteLinkResult(
        note_path=ctx.note_path,
        note_id=ctx.note_id,
        title=ctx.title,
        kind=ctx.kind,
        note_abs_path=ctx.note_abs_path,
        suggestions=sugs,
        candidates=list(ctx.candidates),
        context_tokens=ctx.approx_tokens,
        excerpted=ctx.excerpted,
    )


# --------------------------------------------------------------------------- output


@dataclass
class LinkRun:
    """Settings of one ``vault links suggest`` run, recorded in the review file."""

    model_label: str
    max_context_tokens: int
    candidates_per_note: int
    max_links: int
    started_at: datetime
    notes_selected: int = 0


def _line_text(note_lines: list[str], line: int | None) -> str:
    if line is None or line >= len(note_lines):
        return ""
    return note_lines[line].strip()[:140]


def render_links_org(
    run: LinkRun,
    results: list[NoteLinkResult],
    *,
    note_lines: dict[str, list[str]] | None = None,
) -> str:
    """The review file.  It has no ``:ID:``, so org-roam does not index its links."""
    note_lines = note_lines or {}
    ts = run.started_at.strftime("%Y-%m-%d %H:%M")
    n_links = sum(len(r.suggestions) for r in results)
    out: list[str] = [
        f"#+title: Link suggestions {ts}",
        f"#+date: {ts}",
        "#+filetags: :link_review:",
        "",
        "* How to use this file",
        "Nothing in your notes was changed. Each checkbox is a proposed link.",
        "Tick the ones you want (C-c C-c on the checkbox), save, then run",
        "  engineering-hub vault links accepted <this file>",
        "to get the ticked links grouped by note, ready to paste. Or copy a",
        "[[id:...]] link straight from here. Every target ID was checked against",
        "your vault when this file was written.",
        "",
        f"- Model :: {run.model_label or 'none (keyword candidates only)'}",
        f"- Notes :: {len(results)} of {run.notes_selected} selected, {n_links} links proposed",
        f"- Budget :: ~{run.max_context_tokens} tokens in per note, "
        f"{run.candidates_per_note} candidates, at most {run.max_links} links per note",
        "",
    ]
    quiet = [r for r in results if r.parsed and not r.error and not r.suggestions]
    for r in results:
        if r in quiet:
            continue
        heading = r.title if r.title != Path(r.note_path).stem else r.note_path
        out.append(f"* {_org_escape(heading).strip()}")
        out.append(":PROPERTIES:")
        out.append(f":NOTE_PATH: {r.note_path}")
        if r.note_id:
            out.append(f":NOTE_ID: {r.note_id}")
        out.append(":END:")
        out.append(f"- Note :: [[file:{r.note_abs_path or r.note_path}][{r.note_path}]]")
        if not r.note_id:
            out.append(
                "- Heads up :: this note has no :ID:, so org-roam will not record links "
                "from it until it gets one (M-x org-id-get-create at the top)."
            )
        if r.error:
            out.append(f"- Error :: {_org_escape(r.error)}")
        elif not r.parsed:
            out.append("The model output could not be parsed; see Raw output below.")
        lines = note_lines.get(r.note_path, [])
        for s in r.suggestions:
            conf = f" ({s.confidence:.2f})" if s.confidence is not None else ""
            out.append(
                f"- [ ] [[id:{s.target_id}][{s.target_title}]] :: "
                f"{_org_escape(s.reason).strip()}{conf}"
            )
            if s.where and s.where_found and s.line is not None:
                out.append(f"  - Where :: line {s.line + 1}, \"{_org_escape(s.where).strip()}\"")
            elif s.where:
                phrase = _org_escape(s.where).strip()
                out.append(f'  - Where :: "{phrase}" (phrase not found in the note)')
            elif s.line is not None:
                txt = _line_text(lines, s.line)
                tail = f", {_org_escape(txt).strip()}" if txt else ""
                out.append(f"  - Where :: line {s.line + 1}{tail}")
            if s.source == "model":
                out.append(f"  - Came up because :: {s.evidence}")
        if r.dropped:
            reasons = Counter(d["reason"] for d in r.dropped)
            out.append(
                "- Dropped :: " + ", ".join(f"{n} {why}" for why, n in reasons.most_common())
            )
        if not r.parsed and r.raw:
            out.append("** Raw output")
            out.append("#+begin_example")
            out.append(_org_escape(r.raw.replace("#+end_example", "# +end_example")))
            out.append("#+end_example")
        out.append("")
    if quiet:
        out.append(f"* Nothing to link ({len(quiet)} notes)")
        out.append("No candidate was a good enough fit for these notes.")
        for r in quiet:
            out.append(f"- {r.note_path} ({len(r.candidates)} candidates considered)")
        out.append("")
    return "\n".join(out).rstrip() + "\n"


def links_paths(out_dir: Path, when: datetime) -> tuple[Path, Path]:
    stem = f"{when.strftime('%Y%m%d-%H%M%S')}-links"
    return out_dir / f"{stem}.org", out_dir / f"{stem}.json"


def _atomic_write(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def write_link_review(
    run: LinkRun,
    results: list[NoteLinkResult],
    out_dir: Path,
    *,
    note_lines: dict[str, list[str]] | None = None,
) -> tuple[Path, Path]:
    """Write (or rewrite) the run's org review file and JSON sidecar."""
    out_dir = Path(out_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    org_path, json_path = links_paths(out_dir, run.started_at)
    sidecar = {
        "generated_at": run.started_at.isoformat(timespec="seconds"),
        "model": run.model_label,
        "max_context_tokens": run.max_context_tokens,
        "candidates_per_note": run.candidates_per_note,
        "max_links": run.max_links,
        "notes": [
            {
                "note_path": r.note_path,
                "note_id": r.note_id,
                "title": r.title,
                "kind": r.kind,
                "parsed": r.parsed,
                "error": r.error,
                "context_tokens": r.context_tokens,
                "excerpted": r.excerpted,
                "suggestions": [asdict(s) for s in r.suggestions],
                "candidates": [
                    {
                        "label": c.label,
                        "id": c.node_id,
                        "title": c.title,
                        "path": c.path,
                        "score": c.score,
                        "evidence": c.evidence,
                    }
                    for c in r.candidates
                ],
                "dropped": r.dropped,
            }
            for r in results
        ],
    }
    _atomic_write(org_path, render_links_org(run, results, note_lines=note_lines))
    _atomic_write(json_path, json.dumps(sidecar, indent=2, default=str) + "\n")
    return org_path, json_path


def previously_suggested(out_dir: Path) -> set[str]:
    """Note paths that an earlier run in *out_dir* finished."""
    seen: set[str] = set()
    out_dir = Path(out_dir).expanduser()
    if not out_dir.is_dir():
        return seen
    for path in out_dir.glob("*-links.json"):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        for n in data.get("notes", []):
            # Notes that errored or whose output didn't parse are tried again.
            if (
                isinstance(n, dict)
                and n.get("note_path")
                and not n.get("error")
                and n.get("parsed", True)
            ):
                seen.add(str(n["note_path"]))
    return seen


# --------------------------------------------------------------------------- accepting


@dataclass
class AcceptedLink:
    note_path: str
    target_id: str
    label: str


def read_accepted(review_path: Path) -> list[AcceptedLink]:
    """Ticked ``- [X] [[id:...]]`` items in a review file, with the note each belongs to."""
    out: list[AcceptedLink] = []
    current: str | None = None
    for line in Path(review_path).read_text(encoding="utf-8").splitlines():
        m = _NOTE_PATH_RE.match(line)
        if m:
            current = m.group(1)
            continue
        if line.startswith("* "):
            current = None
            continue
        a = _ACCEPTED_RE.match(line)
        if a and current:
            out.append(AcceptedLink(current, a.group(1).strip(), (a.group(2) or "").strip()))
    return out
