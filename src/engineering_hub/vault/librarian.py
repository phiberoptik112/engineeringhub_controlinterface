"""The librarian: back-references for what you are writing about now.  Never edits notes.

For each topic in your newest journal entries the librarian finds what the
vault already holds on it (older journal days included, linked or not) and
writes a short brief: what you said before, dated links to those passages, past
decisions, workflow lessons, and a few suggestions.

Three steps per run:

1. **Topics, no model.**  Each heading you wrote in the journal days of the
   window is one topic (``** LVT`` under ``* Today's Notes``).  Text written
   straight under a template heading (``* Thoughts``) is a topic of its own for
   that day.  Sections agents write (briefings, topic maps, overnight tasks)
   are skipped.  The same heading on several days is one topic.  A topic whose
   text has not changed since its last brief is skipped (``briefed.json``).
2. **Back-references, no model.**  Every note is cut into heading-sized
   passages (long sections split into ~220-word chunks).  Passages are scored
   against the topic with TF-IDF word overlap, plus exact mentions of the
   topic's heading, notes the topic names by title or alias, and notes the topic
   already links to.  Passages that read as decisions ("decided", "going
   with") or lessons ("next time", "should have", a post-mortem's "What to
   improve") are flagged.  Journal days inside the window are left out: the
   point is the past.
3. **Brief.**  The topic and the best passages go to the configured LLM in one
   bounded call (default ~8k tokens in, sized for a local model).  It returns a
   summary, which passages matter and why, decisions and lessons with exact
   quotes, and suggestions.  Labels it invents are dropped and every quote must
   be found in the passage it cites.  With ``use_model=False`` the passages are
   listed with their evidence and flagged lines.

Output is one org file per run (plus a JSON sidecar) under the outputs tree,
and a short markdown digest the Journaler can load into its chat context.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any

from engineering_hub.vault.index import OrgNote, VaultIndex, _alternation
from engineering_hub.vault.links import content_lines, tokenize
from engineering_hub.vault.postmortem import is_postmortem, quote_in_text
from engineering_hub.vault.review import (
    CHARS_PER_TOKEN,
    _extract_json,
    _org_escape,
    estimate_tokens,
)

DEFAULT_MAX_CONTEXT_TOKENS = 8_000
DEFAULT_RESPONSE_TOKENS = 4_000  # room for a thinking model to finish its JSON
DEFAULT_TOPICS = 5
DEFAULT_PASSAGES = 8
DEFAULT_DAYS = 2
DEFAULT_MIN_SCORE = 8.0  # BM25 points: about one rare shared word plus a common one
DEFAULT_MIN_WORDS = 4
CHUNK_WORDS = 220
PASSAGE_CHARS = 900
PER_NOTE = 2
PROMPT_FILENAME = "librarian.txt"
OUTPUT_SUBDIR = "librarian"
BRIEFED_FILENAME = "briefed.json"

# Journal headings written by agents, not by the engineer (compared case-folded).
AGENT_HEADINGS: frozenset[str] = frozenset(
    {
        "overnight agent tasks",
        "pending agent tasks",
        "completed agent tasks",
        "morning briefing",
        "discussion briefing",
        "daily summary",
        "midday summary",
        "topic map",
        "topic hints",
        "topic finder",
        "journaler cross-references",
        "engineering hub messages",
        "librarian",
        "timesheet",
        "agent suggestions",
    }
)
# Template headings of a daily journal: their sub-headings are the topics.
CONTAINER_HEADINGS: frozenset[str] = frozenset(
    {"today's notes", "todays notes", "thoughts", "tasks", "notes"}
)
# Post-mortem sections that hold lessons.
LESSON_SECTIONS: frozenset[str] = frozenset(
    {"what to improve", "prep vs. reality", "prep vs reality", "next time", "what went well"}
)

LESSON_RE = re.compile(
    r"\b(lessons?|learned|learnt|next time|note to self|should have|shouldn'?t have|"
    r"takeaways?|mistakes?|gotchas?|remember to|in hindsight|worked well|didn'?t work)\b",
    re.IGNORECASE,
)
DECISION_RE = re.compile(
    r"\b(decided|decision was|going with|went with|chose|settled on|the plan is|agreed to|"
    r"we'?ll use|i'?ll use|switch(?:ed)? to)\b",
    re.IGNORECASE,
)
# Chatty words that carry no topic in a journal (on top of the link scorer's stopwords).
FILLER_WORDS: frozenset[str] = frozenset(
    """
    basically actually gotta gonna wanna kinda sorta pretty right wonder worth better best
    able getting got through using used quick quickly mentioned yet those these his hers
    lets let's i'm ive i've im dont don't didnt didn't cant can't wont won't its it's
    thats that's theres there's whats what's though although around always never ever
    sure feel felt think thought guess seems seem seemed definitely probably honestly
    good great nice bad big small little lot lots kind sort way ways put make made
    going goes went come came keep kept start started stuff thing things also again
    """.split()
)
# The query keeps only its most distinctive words, and only words that are not everywhere.
QUERY_TERMS = 24
MAX_DF_FRACTION = 0.08

_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")
_WS_RE = re.compile(r"\s+")
_CREATED_RE = re.compile(r"^\s*#\+created:\s*\[?(\d{4})-(\d{2})-(\d{2})", re.IGNORECASE)
_STAMP_NAME_RE = re.compile(r"^(\d{4})(\d{2})(\d{2})")
_LABEL_RE = re.compile(r"^\s*p\s*(\d+)\s*$", re.IGNORECASE)

DEFAULT_SYSTEM_PROMPT = """\
You are the librarian for an engineer's org-roam journal and knowledge base.
The engineer is writing about a topic today. You get what they wrote and a
numbered list of passages from their older notes that a keyword search found.
Write a short brief that brings back what they already know about this topic.

Rules:
- Use only passage labels from the list (P1, P2, ...). Skip passages that are
  not really about the topic; shared common words are not enough.
- "summary": 2 to 4 sentences on what the older notes say about the topic, how
  it has developed, and anything today's text seems to have forgotten.
- "decisions" and "lessons": copy the exact words from the passage in "quote"
  (8 to 200 characters). Leave them out when the passages hold none.
- "suggestions": at most 3 concrete workflow suggestions drawn from those
  lessons and decisions (what to reuse, what to avoid repeating).
- "questions": at most 2 questions worth asking about the topic now.
- Answer with one JSON object and nothing else:
{"summary": "<2-4 sentences>",
 "references": [{"passage": "P1", "why": "<one sentence>"}],
 "decisions": [{"passage": "P2", "decision": "<what was decided>", "quote": "<exact words>"}],
 "lessons": [{"passage": "P3", "lesson": "<the lesson>", "quote": "<exact words>"}],
 "suggestions": ["<suggestion>"],
 "questions": ["<question>"]}
"""


def _fold(text: str) -> str:
    text = text.replace("’", "'").replace("‘", "'")
    return _WS_RE.sub(" ", text).strip().rstrip(":").strip().lower()


def note_day(note: OrgNote) -> date | None:
    """A note's date: journal day, ``#+created:``, or a ``YYYYMMDD`` file-name stamp."""
    if note.journal_date:
        return note.journal_date
    for line in note.lines[:40]:
        m = _CREATED_RE.match(line)
        if m:
            try:
                return date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
            except ValueError:
                break
    m = _STAMP_NAME_RE.match(Path(note.path).name)
    if m:
        try:
            return date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        except ValueError:
            return None
    return None


@dataclass
class _Section:
    title_path: list[str]  # heading titles from the top down ([] for the preamble)
    line: int  # heading line (or 0 for the preamble)
    own_end: int  # first line of the next heading of any level
    node_id: str | None
    level: int


def _sections(note: OrgNote) -> list[_Section]:
    """The preamble plus one section per heading, each with its own lines only."""
    out: list[_Section] = []
    first = note.headings[0].line if note.headings else len(note.lines)
    out.append(_Section([], 0, first, None, 0))
    stack: list[tuple[int, str]] = []
    for k, h in enumerate(note.headings):
        while stack and stack[-1][0] >= h.level:
            stack.pop()
        stack.append((h.level, h.title))
        own_end = note.headings[k + 1].line if k + 1 < len(note.headings) else len(note.lines)
        out.append(_Section([t for _, t in stack], h.line, own_end, h.node_id, h.level))
    return out


def _is_agent(path: list[str], skip: frozenset[str]) -> bool:
    """Agent-written: a known agent heading, or Markdown bold leaking into a heading."""
    return any(_fold(t) in skip or t.lstrip().startswith("*") for t in path)


# --------------------------------------------------------------------------- topics


@dataclass
class Topic:
    """One thing you wrote about in the window."""

    key: str
    title: str
    query_title: str  # heading words used in the search ("" for template headings)
    text: str
    days: list[date] = field(default_factory=list)
    sources: list[str] = field(
        default_factory=list
    )  # "journal/2026-12-16.org › Today's Notes › LVT"
    source_paths: list[str] = field(default_factory=list)
    linked_paths: list[str] = field(default_factory=list)
    node_id: str | None = None  # the journal (or heading) ID of the newest source

    @property
    def words(self) -> int:
        return len(tokenize(self.query_title + " " + self.text))

    @property
    def last_day(self) -> date:
        return max(self.days) if self.days else date.min

    def fingerprint(self) -> str:
        return hashlib.sha256(_fold(self.title + "\n" + self.text).encode("utf-8")).hexdigest()[:16]


def extract_topics(
    index: VaultIndex,
    *,
    since: date,
    until: date,
    skip_headings: frozenset[str] = AGENT_HEADINGS,
    min_words: int = DEFAULT_MIN_WORDS,
) -> list[Topic]:
    """Topics from journal days in ``[since, until]``, newest first, then longest first."""
    journals = sorted(
        (n for n in index.notes.values() if n.journal_date and since <= n.journal_date <= until),
        key=lambda n: (n.journal_date, n.path),
    )
    topics: dict[str, Topic] = {}
    for note in journals:
        day = note.journal_date
        assert day is not None
        text_by_line = dict(content_lines(note))
        heading_lines = {h.line for h in note.headings}
        for sec in _sections(note):
            if not sec.title_path or _is_agent(sec.title_path, skip_headings):
                continue
            body = [
                text_by_line[i].strip()
                for i in range(sec.line + 1, sec.own_end)
                if i in text_by_line and i not in heading_lines
            ]
            title = sec.title_path[-1]
            is_container = sec.level == 1 and _fold(title) in CONTAINER_HEADINGS
            if is_container:
                if not body:
                    continue
                key = f"{day.isoformat()}:{_fold(title)}"
                display, query_title = f"{title} ({day:%b} {day.day})", ""
            else:
                key = _fold(title)
                display, query_title = title, title
            if len(tokenize(query_title + " " + " ".join(body))) < min_words:
                continue
            topic = topics.get(key)
            if topic is None:
                topic = topics[key] = Topic(
                    key=key, title=display, query_title=query_title, text=""
                )
            if day not in topic.days:
                topic.days.append(day)
            chunk = "\n".join(body)
            if chunk:
                topic.text = (
                    (topic.text + f"\n[{day.isoformat()}]\n" + chunk).strip()
                    if topic.text
                    else chunk
                )
            topic.sources.append(f"{note.path} › {' › '.join(sec.title_path)}")
            if note.path not in topic.source_paths:
                topic.source_paths.append(note.path)
            topic.node_id = sec.node_id or note.node_id or topic.node_id
            for link in note.links:
                if sec.line <= link.line < sec.own_end and link.resolved:
                    if link.resolved not in topic.linked_paths:
                        topic.linked_paths.append(link.resolved)
    out = list(topics.values())
    out.sort(key=lambda t: (t.last_day, t.words), reverse=True)
    return out


def adhoc_topic(text: str) -> Topic:
    """A topic you name on the command line (``--topic``)."""
    text = text.strip()
    title = text if len(text) <= 80 else text[:77].rstrip() + "..."
    short = len(text.split()) <= 6
    return Topic(
        key="adhoc:" + _fold(text)[:80],
        title=title,
        query_title=text if short else "",
        text="" if short else text,
    )


# --------------------------------------------------------------------------- passages


@dataclass
class Passage:
    """A heading-sized piece of a note that can be cited in a brief."""

    pid: int
    path: str
    note_title: str
    heading: str  # "Today's Notes › LVT" ("" for text before the first heading)
    line: int  # 0-based line where the passage starts
    text: str
    day: date | None
    kind: str
    node_id: str | None  # heading ID if it has one, else the note ID
    lesson: bool = False
    decision: bool = False

    @property
    def flags(self) -> list[str]:
        return [f for f, on in (("decision", self.decision), ("lesson", self.lesson)) if on]


def build_passages(
    index: VaultIndex,
    *,
    skip_headings: frozenset[str] = AGENT_HEADINGS,
    chunk_words: int = CHUNK_WORDS,
) -> list[Passage]:
    """Cut every note (agent output excluded) into passages."""
    out: list[Passage] = []
    for rel in sorted(index.notes):
        note = index.notes[rel]
        if note.kind == "agent":
            continue
        pm = is_postmortem(note)
        day = note_day(note)
        text_by_line = dict(content_lines(note))
        heading_lines = {h.line for h in note.headings}
        for sec in _sections(note):
            if _is_agent(sec.title_path, skip_headings):
                continue
            body = [
                (i, text_by_line[i].strip())
                for i in range(sec.line + (1 if sec.title_path else 0), sec.own_end)
                if i in text_by_line and i not in heading_lines and text_by_line[i].strip()
            ]
            if not body:
                continue
            in_lesson_section = (
                pm and bool(sec.title_path) and _fold(sec.title_path[-1]) in LESSON_SECTIONS
            )
            chunks: list[list[tuple[int, str]]] = [[]]
            words = 0
            total = sum(len(t.split()) for _, t in body)
            for i, text in body:
                n = len(text.split())
                if chunks[-1] and words + n > chunk_words and total > chunk_words * 1.5:
                    chunks.append([])
                    words = 0
                chunks[-1].append((i, text))
                words += n
            for chunk in chunks:
                text = "\n".join(t for _, t in chunk)
                out.append(
                    Passage(
                        pid=len(out),
                        path=rel,
                        note_title=note.display_title,
                        heading=" › ".join(sec.title_path),
                        line=chunk[0][0],
                        text=text,
                        day=day,
                        kind=note.kind,
                        node_id=sec.node_id or note.node_id,
                        lesson=in_lesson_section or bool(LESSON_RE.search(text)),
                        decision=bool(DECISION_RE.search(text)),
                    )
                )
    return out


@dataclass
class Hit:
    passage: Passage
    score: float
    reasons: list[str]
    label: str = ""

    @property
    def evidence(self) -> str:
        return "; ".join(self.reasons) or "word overlap"


class Library:
    """Passages of the whole vault with a BM25 index over them.

    BM25 (not cosine) so that one rare word shared with a long topic, a client
    or project name for instance, still brings its passage up.
    """

    K1 = 1.2
    B = 0.75

    def __init__(self, index: VaultIndex, passages: list[Passage] | None = None) -> None:
        self.index = index
        self.passages = passages if passages is not None else build_passages(index)
        self.counts: list[Counter[str]] = []
        self.lengths: list[int] = []
        df: Counter[str] = Counter()
        for p in self.passages:
            c: Counter[str] = Counter(tokenize(p.text))
            for w in tokenize(p.heading.rsplit(" › ", 1)[-1]):
                c[w] += 2
            self.counts.append(c)
            self.lengths.append(sum(c.values()))
            df.update(c.keys())
        self.df = df
        self.n = max(1, len(self.passages))
        self.avg_len = (sum(self.lengths) / len(self.lengths)) if self.lengths else 1.0
        terms = index.mention_terms()
        self._cs_terms = {t: r for t, r in terms.items() if t.isupper()}
        self._ci_terms = {t: r for t, r in terms.items() if not t.isupper()}
        self._ci_re = _alternation(self._ci_terms, flags=re.IGNORECASE)
        self._cs_re = _alternation(self._cs_terms, flags=0)

    def idf(self, term: str) -> float:
        d = self.df.get(term, 0)
        return math.log((self.n - d + 0.5) / (d + 0.5) + 1.0)

    def query_terms(self, topic: Topic) -> Counter[str]:
        """The topic's most distinctive words (title words count twice)."""
        q: Counter[str] = Counter(w for w in tokenize(topic.text) if w not in FILLER_WORDS)
        for w in tokenize(topic.query_title):
            if w not in FILLER_WORDS:
                q[w] += 1
        max_df = max(3, int(MAX_DF_FRACTION * self.n))
        title_words = set(tokenize(topic.query_title))
        # Title words stay even if common; the exact-heading bonus does most of their work.
        keep = {t: c for t, c in q.items() if self.df.get(t, 0) <= max_df or t in title_words}
        ranked = sorted(keep, key=lambda t: -(1.0 + math.log(keep[t])) * self.idf(t))[:QUERY_TERMS]
        return Counter({t: keep[t] for t in ranked})

    def bm25(self, pid: int, query: Counter[str]) -> tuple[float, dict[str, float]]:
        counts = self.counts[pid]
        norm = self.K1 * (1 - self.B + self.B * self.lengths[pid] / self.avg_len)
        contrib: dict[str, float] = {}
        for term, qtf in query.items():
            tf = counts.get(term, 0)
            if tf:
                weight = 1.0 + math.log(qtf)  # a word repeated in the topic counts a bit more
                contrib[term] = weight * self.idf(term) * tf * (self.K1 + 1) / (tf + norm)
        return sum(contrib.values()), contrib

    def named_notes(self, text: str) -> dict[str, str]:
        """Notes whose title or alias appears in *text*: path -> the words used."""
        found: dict[str, str] = {}
        for rx, table, fold in (
            (self._ci_re, self._ci_terms, True),
            (self._cs_re, self._cs_terms, False),
        ):
            if rx is None:
                continue
            for m in rx.finditer(text):
                key = _WS_RE.sub(" ", m.group(0).lower() if fold else m.group(0))
                rel = table.get(key)
                if rel and rel not in found:
                    found[rel] = m.group(0)
        return found

    def search(
        self,
        topic: Topic,
        *,
        exclude_paths: Iterable[str] = (),
        before: date | None = None,
        limit: int = DEFAULT_PASSAGES,
        per_note: int = PER_NOTE,
        min_score: float = DEFAULT_MIN_SCORE,
    ) -> list[Hit]:
        """Best passages for *topic*, at most *per_note* per note, oldest first.

        *before* leaves out journal days on or after that date (the topic's own
        days, and anything later when you brief an older window).
        """
        excluded = set(exclude_paths)
        q = self.query_terms(topic)
        named = self.named_notes(topic.query_title + "\n" + topic.text)
        linked = set(topic.linked_paths)
        title_re = None
        qt = topic.query_title.strip()
        if qt and len(qt) >= 3 and len(qt.split()) <= 6 and tokenize(qt):
            title_re = re.compile(
                r"(?<![\w/])" + re.escape(qt).replace(r"\ ", r"\s+") + r"(?![\w/])", re.I
            )

        scored: list[Hit] = []
        for p in self.passages:
            if p.path in excluded:
                continue
            if before is not None and p.kind == "journal" and p.day is not None and p.day >= before:
                continue
            reasons: list[str] = []
            score, contrib = self.bm25(p.pid, q)
            if contrib:
                top = [t for t, _ in sorted(contrib.items(), key=lambda x: -x[1])[:4]]
                reasons.append("shared words " + ", ".join(top))
            if title_re is not None and (title_re.search(p.text) or title_re.search(p.heading)):
                score += 6.0
                reasons.insert(0, f'names "{qt}"')
            if p.path in named:
                score += 4.0
                reasons.insert(0, f'your topic names "{named[p.path]}"')
            if p.path in linked:
                score += 4.0
                reasons.insert(0, "you linked this note")
            if score <= 0:
                continue
            if p.lesson or p.decision:
                score += 0.5
            if score >= min_score:
                scored.append(Hit(p, round(score, 2), reasons))

        scored.sort(key=lambda h: (-h.score, h.passage.path, h.passage.line))
        picked: list[Hit] = []
        per: Counter[str] = Counter()
        for h in scored:
            if per[h.passage.path] >= per_note:
                continue
            per[h.passage.path] += 1
            picked.append(h)
            if len(picked) >= limit:
                break
        picked.sort(key=lambda h: (h.passage.day or date.min, h.passage.path, h.passage.line))
        for i, h in enumerate(picked, 1):
            h.label = f"P{i}"
        return picked


# --------------------------------------------------------------------------- context


@dataclass
class BriefContext:
    topic: Topic
    hits: list[Hit]
    topic_text: str
    passage_texts: dict[str, str]  # label -> text sent to the model
    system_prompt_chars: int = len(DEFAULT_SYSTEM_PROMPT)
    trimmed: bool = False

    @property
    def approx_tokens(self) -> int:
        return (
            estimate_tokens(render_brief_message(self))
            + self.system_prompt_chars // CHARS_PER_TOKEN
        )


def _cut(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def build_brief_context(
    topic: Topic,
    hits: list[Hit],
    *,
    max_tokens: int = DEFAULT_MAX_CONTEXT_TOKENS,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
) -> BriefContext:
    """Fit the topic text and as many passages as possible into *max_tokens*."""
    budget = max_tokens * CHARS_PER_TOKEN - len(system_prompt) - 600
    topic_cap = max(600, int(budget * 0.3))
    trimmed = len(topic.text) > topic_cap
    topic_text = _cut(topic.text, topic_cap)
    left = budget - len(topic_text) - len(topic.title)
    kept: list[Hit] = []
    texts: dict[str, str] = {}
    # Fill in score order so the strongest passages survive a tight budget.
    for h in sorted(hits, key=lambda h: -h.score):
        text = _cut(h.passage.text, PASSAGE_CHARS)
        need = len(text) + 160
        if need > left:
            trimmed = True
            continue
        left -= need
        kept.append(h)
        texts[h.label] = text
    kept.sort(key=lambda h: int(h.label[1:]))
    return BriefContext(
        topic=topic,
        hits=kept,
        topic_text=topic_text,
        passage_texts=texts,
        system_prompt_chars=len(system_prompt),
        trimmed=trimmed,
    )


def _where(p: Passage) -> str:
    when = p.day.isoformat() if p.day else "undated"
    head = f" › {p.heading}" if p.heading else ""
    return f"{when} · {p.note_title}{head}"


def render_brief_message(ctx: BriefContext) -> str:
    t = ctx.topic
    days = ", ".join(d.isoformat() for d in sorted(t.days)) or "today"
    parts = [
        f"TOPIC: {t.title}",
        f"Written in: journal {days}",
        "",
        "What I wrote:",
        ctx.topic_text or "(only the heading)",
        "",
        "PASSAGES FROM OLDER NOTES (oldest first):",
    ]
    if not ctx.hits:
        parts.append("(none found)")
    for h in ctx.hits:
        flags = f" [{', '.join(h.passage.flags)}]" if h.passage.flags else ""
        parts.append(f"\n[{h.label}] {_where(h.passage)}{flags}")
        parts.append(ctx.passage_texts.get(h.label, ""))
    return "\n".join(parts) + "\n"


def load_librarian_prompt(prompts_dir: Path | None) -> str:
    if prompts_dir is not None:
        path = Path(prompts_dir) / PROMPT_FILENAME
        if path.is_file():
            text = path.read_text(encoding="utf-8").strip()
            if text:
                return text
    return DEFAULT_SYSTEM_PROMPT


# --------------------------------------------------------------------------- briefs


@dataclass
class Cited:
    label: str
    text: str  # the decision or lesson, or why the passage matters
    quote: str = ""


@dataclass
class TopicBrief:
    topic: Topic
    hits: list[Hit]
    summary: str = ""
    references: list[Cited] = field(default_factory=list)
    decisions: list[Cited] = field(default_factory=list)
    lessons: list[Cited] = field(default_factory=list)
    suggestions: list[str] = field(default_factory=list)
    questions: list[str] = field(default_factory=list)
    used_model: bool = False
    parsed: bool = True
    dropped: int = 0  # items the model gave that failed validation
    raw: str = ""

    def hit(self, label: str) -> Hit | None:
        return next((h for h in self.hits if h.label == label), None)


def _label(value: Any, valid: set[str]) -> str | None:
    if not isinstance(value, str):
        return None
    m = _LABEL_RE.match(value)
    if not m:
        return None
    label = f"P{int(m.group(1))}"
    return label if label in valid else None


def _strings(value: Any, limit: int, max_chars: int = 300) -> list[str]:
    if not isinstance(value, list):
        return []
    out = [
        _cut(_WS_RE.sub(" ", v).strip(), max_chars)
        for v in value
        if isinstance(v, str) and v.strip()
    ]
    return out[:limit]


def parse_brief_response(raw: str, ctx: BriefContext) -> TopicBrief:
    """Validate the model's brief against the passages it was shown."""
    brief = TopicBrief(topic=ctx.topic, hits=ctx.hits, used_model=True, raw=raw)
    try:
        data = _extract_json(raw)
    except ValueError:
        data = None
    if not isinstance(data, dict):
        brief.parsed = False
        brief.references = [Cited(h.label, h.evidence) for h in ctx.hits]
        return brief
    valid = {h.label for h in ctx.hits}
    texts = {h.label: h.passage.text for h in ctx.hits}
    brief.summary = _cut(_WS_RE.sub(" ", str(data.get("summary") or "")).strip(), 900)

    seen: set[str] = set()
    for item in data.get("references") or []:
        if not isinstance(item, dict):
            brief.dropped += 1
            continue
        label = _label(item.get("passage") or item.get("label"), valid)
        if label is None or label in seen:
            brief.dropped += 1
            continue
        seen.add(label)
        brief.references.append(Cited(label, _cut(str(item.get("why") or "").strip(), 300)))

    for key, field_name, target in (
        ("decisions", "decision", brief.decisions),
        ("lessons", "lesson", brief.lessons),
    ):
        for item in data.get(key) or []:
            if not isinstance(item, dict):
                brief.dropped += 1
                continue
            label = _label(item.get("passage") or item.get("label"), valid)
            quote = str(item.get("quote") or "").strip().strip('"')
            what = str(item.get(field_name) or "").strip()
            if label is None or not what or not quote_in_text(quote, texts[label]):
                brief.dropped += 1
                continue
            target.append(Cited(label, _cut(what, 300), _cut(quote, 240)))
            if label not in seen:  # a cited passage is a reference too
                seen.add(label)
                brief.references.append(Cited(label, ""))

    brief.suggestions = _strings(data.get("suggestions"), 3)
    brief.questions = _strings(data.get("questions"), 2)
    brief.references.sort(key=lambda c: int(c.label[1:]))
    return brief


def _first_sentence(text: str, rx: re.Pattern[str]) -> str:
    for line in text.splitlines():
        for sentence in _SENTENCE_RE.split(line):
            if rx.search(sentence):
                return _cut(sentence.strip().strip("*").strip(), 240)
    return ""


def heuristic_brief(ctx: BriefContext) -> TopicBrief:
    """A brief with no model: every passage with its evidence, flagged lines quoted."""
    brief = TopicBrief(topic=ctx.topic, hits=ctx.hits)
    for h in ctx.hits:
        brief.references.append(Cited(h.label, h.evidence))
        p = h.passage
        if p.decision:
            q = _first_sentence(p.text, DECISION_RE)
            if q:
                brief.decisions.append(Cited(h.label, q, q))
        if p.lesson:
            q = _first_sentence(p.text, LESSON_RE) or _cut(p.text.splitlines()[0], 240)
            brief.lessons.append(Cited(h.label, q, q))
    n = len(ctx.hits)
    if n:
        oldest = next((h.passage.day for h in ctx.hits if h.passage.day), None)
        since = f", going back to {oldest.isoformat()}" if oldest else ""
        brief.summary = f"{n} older passage{'s touch' if n != 1 else ' touches'} on this{since}."
    else:
        brief.summary = "Nothing older in the vault matches this topic."
    return brief


# --------------------------------------------------------------------------- output


@dataclass
class LibrarianRun:
    started_at: datetime
    since: date | None
    until: date | None
    model_label: str = ""
    max_context_tokens: int = DEFAULT_MAX_CONTEXT_TOKENS
    topics_found: int = 0
    topics_skipped: int = 0


def _link(p: Passage) -> str:
    label = p.note_title + (f" › {p.heading.rsplit(' › ', 1)[-1]}" if p.heading else "")
    label = label.replace("[", "(").replace("]", ")")
    if p.node_id:
        return f"[[id:{p.node_id}][{label}]]"
    return f"[[file:{p.path}::{p.line + 1}][{label}]]"


def render_brief_org(brief: TopicBrief, vault_root: Path | None = None) -> str:
    """One brief as an org subtree (level-1 heading)."""
    t = brief.topic
    lines = [f"* {_org_escape(t.title)}", ":PROPERTIES:", f":TOPIC_KEY: {t.key}"]
    if t.days:
        lines.append(f":DAYS: {' '.join(d.isoformat() for d in sorted(t.days))}")
    lines.append(f":PASSAGES: {len(brief.hits)}")
    lines.append(":END:")
    if t.sources:
        lines.append("From: " + "; ".join(t.sources[:4]))
    if not brief.parsed:
        lines.append(
            "/The model's answer could not be read; passages are listed below"
            " and its raw text is in the JSON./"
        )
    if brief.summary:
        lines += ["", _org_escape(brief.summary)]
    if brief.hits:
        lines += ["", "** Past notes"]
        whys = {c.label: c.text for c in brief.references}
        shown = [h for h in brief.hits if h.label in whys] or brief.hits
        for h in shown:
            p = h.passage
            when = p.day.isoformat() if p.day else "undated"
            why = whys.get(h.label) or h.evidence
            flags = f" ({', '.join(p.flags)})" if p.flags else ""
            linked = " [already linked]" if p.path in t.linked_paths else ""
            target = _file_target(p, vault_root)
            lines.append(f"- {when} {target}{flags}{linked}: {_org_escape(why)}")
        others = [h for h in brief.hits if h not in shown]
        if others:
            lines.append(
                "- Also matched: " + ", ".join(_file_target(h.passage, vault_root) for h in others)
            )
    for heading, items in (("Decisions", brief.decisions), ("Workflow lessons", brief.lessons)):
        if not items:
            continue
        lines += ["", f"** {heading}"]
        for c in items:
            h = brief.hit(c.label)
            src = _file_target(h.passage, vault_root) if h else c.label
            text = _org_escape(c.text)
            if c.quote and c.quote != c.text:
                text += f' ("{_org_escape(c.quote)}")'
            lines.append(f"- {text} {src}")
    if brief.suggestions:
        lines += ["", "** Suggestions"] + [f"- {_org_escape(s)}" for s in brief.suggestions]
    if brief.questions:
        lines += ["", "** Questions"] + [f"- {_org_escape(q)}" for q in brief.questions]
    return "\n".join(lines) + "\n"


def _file_target(p: Passage, vault_root: Path | None) -> str:
    if p.node_id or vault_root is None:
        return _link(p)
    label = (
        (p.note_title + (f" › {p.heading.rsplit(' › ', 1)[-1]}" if p.heading else ""))
        .replace("[", "(")
        .replace("]", ")")
    )
    return f"[[file:{(vault_root / p.path).as_posix()}::{p.line + 1}][{label}]]"


def render_run_org(
    run: LibrarianRun, briefs: list[TopicBrief], vault_root: Path | None = None
) -> str:
    window = ""
    if run.since and run.until:
        window = f" for journal days {run.since.isoformat()} to {run.until.isoformat()}"
    head = [
        f"#+title: Librarian briefs {run.started_at:%Y-%m-%d %H:%M}",
        "#+filetags: :librarian:",
        "",
        f"Back-references{window}. Generated, read-only: nothing here was written into your notes.",
        f"Model: {run.model_label or 'none (keyword matches only)'};"
        f" up to ~{run.max_context_tokens} tokens per topic.",
        f"{len(briefs)} topic(s) briefed"
        + (f", {run.topics_skipped} unchanged since their last brief" if run.topics_skipped else "")
        + ".",
        "",
    ]
    return "\n".join(head) + "\n".join(render_brief_org(b, vault_root) for b in briefs)


def brief_to_dict(brief: TopicBrief, vault_root: Path | None = None) -> dict[str, Any]:
    t = brief.topic
    return {
        "topic": {
            "key": t.key,
            "title": t.title,
            "days": [d.isoformat() for d in t.days],
            "sources": t.sources,
            "linked_paths": t.linked_paths,
            "fingerprint": t.fingerprint(),
        },
        "summary": brief.summary,
        "passages": [
            {
                "label": h.label,
                "path": h.passage.path,
                "title": h.passage.note_title,
                "heading": h.passage.heading,
                "line": h.passage.line + 1,
                "day": h.passage.day.isoformat() if h.passage.day else None,
                "node_id": h.passage.node_id,
                "flags": h.passage.flags,
                "score": h.score,
                "evidence": h.evidence,
            }
            for h in brief.hits
        ],
        "references": [asdict(c) for c in brief.references],
        "decisions": [asdict(c) for c in brief.decisions],
        "lessons": [asdict(c) for c in brief.lessons],
        "suggestions": brief.suggestions,
        "questions": brief.questions,
        "used_model": brief.used_model,
        "parsed": brief.parsed,
        "dropped": brief.dropped,
        "raw": brief.raw if not brief.parsed else "",
        "org": render_brief_org(brief, vault_root),
    }


def librarian_paths(out_dir: Path, when: datetime) -> tuple[Path, Path]:
    stem = f"librarian-{when:%Y-%m-%d-%H%M%S}"
    return out_dir / f"{stem}.org", out_dir / f"{stem}.json"


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def write_briefs(
    run: LibrarianRun,
    briefs: list[TopicBrief],
    out_dir: Path,
    vault_root: Path | None = None,
) -> tuple[Path, Path]:
    org_path, json_path = librarian_paths(Path(out_dir), run.started_at)
    _atomic_write(org_path, render_run_org(run, briefs, vault_root))
    payload = {
        "started_at": run.started_at.isoformat(timespec="seconds"),
        "since": run.since.isoformat() if run.since else None,
        "until": run.until.isoformat() if run.until else None,
        "model": run.model_label,
        "max_context_tokens": run.max_context_tokens,
        "topics_found": run.topics_found,
        "topics_skipped": run.topics_skipped,
        "briefs": [brief_to_dict(b, vault_root) for b in briefs],
    }
    _atomic_write(json_path, json.dumps(payload, indent=2) + "\n")
    return org_path, json_path


# ----------------------------------------------------------- memory of what was briefed


def load_briefed(out_dir: Path) -> dict[str, dict[str, str]]:
    path = Path(out_dir) / BRIEFED_FILENAME
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def save_briefed(out_dir: Path, briefed: dict[str, dict[str, str]]) -> None:
    _atomic_write(
        Path(out_dir) / BRIEFED_FILENAME, json.dumps(briefed, indent=2, sort_keys=True) + "\n"
    )


def is_unchanged(topic: Topic, briefed: dict[str, dict[str, str]]) -> bool:
    return briefed.get(topic.key, {}).get("fingerprint") == topic.fingerprint()


# ------------------------------------------------------------- digest for the Journaler


def render_digest(briefs: list[TopicBrief], when: datetime, max_chars: int = 2_400) -> str:
    """A short markdown digest the Journaler loads into its chat context."""
    lines = [f"# Librarian {when:%Y-%m-%d}", ""]
    for b in briefs:
        if not b.hits:
            continue
        lines.append(f"**{b.topic.title}**: {b.summary}".strip())
        refs = [
            f"{h.passage.note_title} ({h.passage.day.isoformat() if h.passage.day else 'undated'})"
            for h in b.hits[:3]
        ]
        lines.append("Past notes: " + "; ".join(refs))
        if b.lessons:
            lines.append("Lesson: " + b.lessons[0].text)
        if b.decisions:
            lines.append("Decision: " + b.decisions[0].text)
        lines.append("")
    text = "\n".join(lines).strip() + "\n"
    return _cut(text, max_chars)


def digest_path(state_dir: Path, day: date) -> Path:
    return Path(state_dir) / OUTPUT_SUBDIR / f"{day.isoformat()}.md"
