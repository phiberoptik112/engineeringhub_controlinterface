"""Structured post-mortems of events, and an LLM pass that finds patterns across them.

An event is anything worth looking back on: an interview loop, a presentation,
a report submission, a project milestone.  Four pieces, none of which edits an
existing note:

- ``render_postmortem_note``: a post-mortem template as a new org-roam note.
- ``build_draft_context`` / ``parse_draft_response`` / ``render_draft_note``:
  ask the LLM for a first draft of a post-mortem from the journal entries
  around an event (for events that were never written up).  The draft goes to
  the outputs tree for a human to check and move into the vault.
- ``collect_postmortems`` / ``build_patterns_context``: gather post-mortem
  notes plus journal excerpts around each event, sized for a local model.
- ``parse_patterns_response`` / ``write_patterns_report``: validate the
  model's patterns (every quote must be found in the note it cites, and a
  pattern must be backed by two or more events) and write an org report plus
  JSON sidecar.

Token sizes use the same ``len(text) // 3`` estimate as ``vault review``.
"""

from __future__ import annotations

import json
import re
import uuid
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

from engineering_hub.vault.index import OrgNote, VaultIndex
from engineering_hub.vault.review import (
    CHARS_PER_TOKEN,
    _confidence,
    _extract_json,
    _org_escape,
    _slug,
    estimate_tokens,
)

POSTMORTEM_TAG = "postmortem"
KINDS = ("interview", "presentation", "report", "milestone", "project", "other")
OUTCOMES = ("pending", "positive", "mixed", "negative", "unknown")

DEFAULT_PATTERNS_TOKENS = 12_000
DEFAULT_DRAFT_TOKENS = 12_000
DEFAULT_PM_RESPONSE_TOKENS = 4_000  # room for a thinking model to finish its JSON
PATTERNS_PROMPT_FILENAME = "postmortem-patterns.txt"
DRAFT_PROMPT_FILENAME = "postmortem-drafter.txt"

SILENT = "Notes are silent."

# (section title, the prompt shown under it in a new note)
SECTIONS: tuple[tuple[str, str], ...] = (
    ("Context", "What was the event, who was there, and what was at stake?"),
    ("Prep", "What did you prepare, and roughly how much time went to each area?"),
    ("What happened", "Questions asked and topics that came up, in order. Add anything from paper notes or sketches."),
    ("What went well", "Moments that landed. Be specific."),
    ("What to improve", "Moments that didn't land, and why you think so."),
    ("Prep vs. reality", "What you prepped that never came up, and what came up that you hadn't prepped."),
    ("Impressions", "Gut read, energy, mood, how it felt walking out."),
    ("Outcome and feedback", "The result and any feedback, in the giver's own words where you have them."),
    ("Next time", "One to three concrete changes, as checkboxes."),
)
SECTION_NAMES = tuple(s for s, _ in SECTIONS)
# A short version for right after an event, when there are only a few minutes.
QUICK_SECTIONS = (
    "What happened",
    "What went well",
    "What to improve",
    "Impressions",
    "Outcome and feedback",
    "Next time",
)
_PROMPTS = {f"/{p}/" for _, p in SECTIONS}

# Order in which sections are kept when a bundle has to be trimmed.
_SECTION_PRIORITY = (
    "What to improve",
    "Prep vs. reality",
    "What went well",
    "Impressions",
    "Outcome and feedback",
    "Next time",
    "What happened",
    "Prep",
    "Context",
)

# Journal headings written by agents, not by the engineer.
AGENT_HEADINGS = frozenset({"overnight agent tasks", "topic map"})

PATTERN_TYPES = (
    "strength",
    "gap",
    "prep_mismatch",
    "perception_gap",
    "follow_through",
    "trend",
)

_DATE_RE = re.compile(r"(\d{4})-(\d{2})-(\d{2})")
_CHECKBOX_RE = re.compile(r"^\s*[-+]\s+\[([ xX-])\]\s*(.*?)\s*$")
_PROP_RE = re.compile(r"^\s*:([A-Za-z_][\w-]*):\s*(.*?)\s*$")
_KEYWORD_LINE_RE = re.compile(r"^\s*#\+")
_QUOTE_RE = re.compile(r"\"([^\"]{8,300})\"")
_WS_RE = re.compile(r"\s+")

DEFAULT_PATTERNS_PROMPT = """\
You read an engineer's post-mortems of past events (interviews, presentations,
report submissions, project milestones) together with short excerpts from
their journal around each event. They are often too close to these events to
see what repeats. Your job is to point out patterns across events, with
evidence, so they can decide what to change. You never edit their notes.

Look for:
- strength: something that goes well in two or more events.
- gap: a weakness that shows up in two or more events.
- prep_mismatch: prep effort going to topics that did not come up, or topics
  that came up without prep.
- perception_gap: how an event felt (FELT, impressions) differs from the
  outcome or feedback.
- follow_through: a "Next time" item from an earlier event, and whether later
  events show it was carried out.
- trend: something changing over time across events.

Rules:
- Every pattern needs evidence from at least two different events. Put
  single-event points under "observations".
- Evidence quotes must be copied exactly from the source text, 8 to 200
  characters, and cite the source key shown in brackets, like E2 or E2-J1.
- Say what the engineer could try next, in one sentence.
- Prefer a few well-evidenced patterns over many weak ones (at most 8).
- Confidence is a number from 0 to 1.
- Answer with one JSON object and nothing else, in this shape:
{"summary": "<2-4 sentences on the biggest patterns>",
 "patterns": [
   {"type": "gap", "title": "<short name>",
    "evidence": [{"source": "E1", "quote": "<exact words>"},
                 {"source": "E2-J1", "quote": "<exact words>"}],
    "rationale": "<why this is a pattern>", "try_next": "<one sentence>",
    "confidence": 0.7}
 ],
 "observations": [
   {"type": "gap", "title": "<short name>",
    "evidence": [{"source": "E1", "quote": "<exact words>"}],
    "rationale": "<why it matters>", "confidence": 0.5}
 ],
 "questions": ["<a question for the engineer to reflect on>"]}
"""

DEFAULT_DRAFT_PROMPT = """\
You write a first-draft post-mortem of one event from an engineer's own
journal entries, so they can check it and fill the gaps from memory. You never
edit their notes.

Rules:
- Use only what the journal entries and prep outline say. Do not invent
  questions, people, feelings or outcomes.
- Where the entries say nothing for a section, write exactly "Notes are silent."
- Quote the engineer's own words in double quotes, with the date in
  parentheses, when they carry the point: "felt good" (2025-12-19).
- Under "Prep vs. reality", compare the prep outline (word counts per heading)
  with what the entries say came up. Say plainly when the entries do not list
  what was asked.
- Keep each section short: a few bullet points or two or three sentences.
- Answer with one JSON object and nothing else, in this shape:
{"sections": {"Context": "...", "Prep": "...", "What happened": "...",
              "What went well": "...", "What to improve": "...",
              "Prep vs. reality": "...", "Impressions": "...",
              "Outcome and feedback": "...", "Next time": "..."},
 "felt_hint": <1-5 or null, only if the entries say how it felt>,
 "outcome_hint": "<pending|positive|mixed|negative|unknown>",
 "open_questions": ["<a question only the engineer can answer from memory>"]}
"""


# --------------------------------------------------------------------------- helpers


def load_prompt(prompts_dir: Path | None, filename: str, default: str) -> str:
    if prompts_dir is not None:
        path = Path(prompts_dir) / filename
        if path.is_file():
            text = path.read_text(encoding="utf-8").strip()
            if text:
                return text
    return default


def parse_date(value: str | None) -> date | None:
    if not value:
        return None
    m = _DATE_RE.search(value)
    if not m:
        return None
    try:
        return date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
    except ValueError:
        return None


def _norm(text: str) -> str:
    text = (
        text.replace("’", "'")
        .replace("‘", "'")
        .replace("“", '"')
        .replace("”", '"')
        .replace("…", "...")
    )
    return _WS_RE.sub(" ", text).strip().lower()


def quote_in_text(quote: str, text: str) -> bool:
    """True if every fragment of *quote* (split on ellipses) appears in *text*."""
    norm_text = _norm(text)
    frags = [f.strip(" .,;:-\"'") for f in _norm(quote).split("...")]
    frags = [f for f in frags if f]
    if not frags or sum(len(f) for f in frags) < 8:
        return False
    return all(f in norm_text for f in frags)


def file_properties(note: OrgNote) -> dict[str, str]:
    """Properties from the file-level drawer (before the first heading)."""
    props: dict[str, str] = {}
    in_drawer = False
    for line in note.lines:
        s = line.strip()
        if s.startswith("*"):
            break
        if s.upper() == ":PROPERTIES:":
            in_drawer = True
            continue
        if in_drawer:
            if s.upper() == ":END:":
                break
            m = _PROP_RE.match(line)
            if m:
                props[m.group(1).upper()] = m.group(2)
    return props


def _body_lines(note: OrgNote, start: int, end: int) -> list[str]:
    """Lines in a range with drawers and #+ keywords removed."""
    out: list[str] = []
    in_drawer = False
    for line in note.lines[start:end]:
        s = line.strip()
        if s.upper() == ":PROPERTIES:":
            in_drawer = True
            continue
        if in_drawer:
            if s.upper() == ":END:":
                in_drawer = False
            continue
        if _KEYWORD_LINE_RE.match(line):
            continue
        out.append(line)
    return out


def heading_word_counts(note: OrgNote, max_level: int = 1) -> list[tuple[str, int]]:
    """Words under each heading at or above *max_level*: a cheap picture of prep effort."""
    rows: list[tuple[str, int]] = []
    for h in note.headings:
        if h.level > max_level:
            continue
        words = sum(len(line.split()) for line in note.lines[h.line + 1 : h.end_line])
        rows.append((h.title, words))
    return rows


# --------------------------------------------------------------------------- new note


def render_postmortem_note(
    title: str,
    *,
    kind: str,
    event_date: date,
    org: str = "",
    keywords: list[str] | None = None,
    links: list[tuple[str, str]] | None = None,
    node_id: str | None = None,
    now: datetime | None = None,
    sections: dict[str, str] | None = None,
    felt: int | None = None,
    outcome: str = "pending",
    extra: str = "",
    quick: bool = False,
) -> str:
    """Org text for a post-mortem note.

    *links* are ``(id, title)`` pairs listed under Sources.  *sections* fills
    section bodies (a draft); empty sections get their prompt line instead.
    *quick* keeps only the sections worth writing in the first few minutes.
    """
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {', '.join(KINDS)}")
    if outcome not in OUTCOMES:
        raise ValueError(f"outcome must be one of {', '.join(OUTCOMES)}")
    now = now or datetime.now()
    node_id = node_id or str(uuid.uuid4())
    kw = ", ".join(k.strip() for k in (keywords or []) if k.strip())
    out = [
        ":PROPERTIES:",
        f":ID:       {node_id}",
        f":POSTMORTEM_KIND: {kind}",
        f":EVENT_DATE: {event_date.isoformat()}",
        f":ORG:      {org}".rstrip(),
        f":KEYWORDS: {kw}".rstrip(),
        f":FELT:     {felt if felt is not None else ''}".rstrip(),
        f":OUTCOME:  {outcome}",
        ":END:",
        f"#+title: Post-mortem: {title}",
        f"#+filetags: :{POSTMORTEM_TAG}:{kind}:",
        f"#+created: [{now.strftime('%Y-%m-%d %a %H:%M')}]",
        "",
    ]
    filled = sections or {}
    for name, prompt in SECTIONS:
        if quick and name not in QUICK_SECTIONS and not (filled.get(name) or "").strip():
            continue
        out.append(f"* {name}")
        body = (filled.get(name) or "").strip()
        if body:
            out.append(_org_escape(body))
        else:
            out.append(f"/{prompt}/")
            if name == "Next time":
                out.append("- [ ] ")
        out.append("")
    out.append("* Sources")
    if links:
        for lid, ltitle in links:
            out.append(f"- [[id:{lid}][{ltitle}]]")
    else:
        out.append("/Journal entries and notes this post-mortem draws on./")
    out.append("")
    if extra.strip():
        out.append(extra.rstrip())
        out.append("")
    return "\n".join(out).rstrip() + "\n"


def postmortem_filename(title: str, event_date: date) -> str:
    return f"{event_date.strftime('%Y%m%d')}-postmortem-{_slug(title)}.org"


# --------------------------------------------------------------------------- parse notes


@dataclass
class PostMortem:
    path: str
    node_id: str | None
    title: str
    kind: str
    event_date: date | None
    org: str
    keywords: list[str]
    felt: int | None
    outcome: str
    sections: dict[str, str]
    open_actions: list[str]
    done_actions: list[str]


def is_postmortem(note: OrgNote) -> bool:
    if POSTMORTEM_TAG in {t.lower() for t in note.tags}:
        return True
    return "POSTMORTEM_KIND" in file_properties(note)


def _clean_section(lines: list[str]) -> str:
    kept = []
    for line in lines:
        s = line.strip()
        if s in _PROMPTS:
            continue
        m = _CHECKBOX_RE.match(line)
        if m and not m.group(2):
            continue
        kept.append(line.rstrip())
    while kept and not kept[0].strip():
        kept.pop(0)
    while kept and not kept[-1].strip():
        kept.pop()
    return "\n".join(kept)


def parse_postmortem(note: OrgNote) -> PostMortem:
    props = file_properties(note)
    canon = {n.lower(): n for n in SECTION_NAMES}
    sections: dict[str, str] = {}
    open_actions: list[str] = []
    done_actions: list[str] = []
    for h in note.headings:
        if h.level != 1 or h.title.lower() == "sources":
            continue
        name = canon.get(h.title.lower(), h.title)
        text = _clean_section(_body_lines(note, h.line + 1, h.end_line))
        if text:
            sections[name] = text
        if name == "Next time":
            for line in note.lines[h.line + 1 : h.end_line]:
                m = _CHECKBOX_RE.match(line)
                if m and m.group(2):
                    (done_actions if m.group(1) in "xX" else open_actions).append(m.group(2))
    felt_raw = props.get("FELT", "").strip()
    felt = int(felt_raw) if felt_raw.isdigit() and 1 <= int(felt_raw) <= 5 else None
    kind = props.get("POSTMORTEM_KIND", "").strip().lower() or "other"
    title = note.display_title
    if title.lower().startswith("post-mortem:"):
        title = title.split(":", 1)[1].strip()
    keywords = [k.strip() for k in props.get("KEYWORDS", "").split(",") if k.strip()]
    return PostMortem(
        path=note.path,
        node_id=note.node_id,
        title=title,
        kind=kind,
        event_date=parse_date(props.get("EVENT_DATE")) or parse_date(Path(note.path).name),
        org=props.get("ORG", "").strip(),
        keywords=keywords,
        felt=felt,
        outcome=props.get("OUTCOME", "").strip().lower() or "unknown",
        sections=sections,
        open_actions=open_actions,
        done_actions=done_actions,
    )


def collect_postmortems(
    index: VaultIndex,
    *,
    kind: str | None = None,
    since: date | None = None,
    limit: int = 12,
) -> list[PostMortem]:
    """Post-mortem notes, oldest first, keeping the *limit* most recent events."""
    pms = [parse_postmortem(n) for n in index.notes.values() if is_postmortem(n)]
    if kind:
        pms = [p for p in pms if p.kind == kind]
    if since:
        pms = [p for p in pms if p.event_date and p.event_date >= since]
    pms.sort(key=lambda p: (p.event_date or date.min, p.path))
    return pms[-limit:] if limit > 0 else pms


def pending_postmortems(
    pms: list[PostMortem], today: date, *, outcome_after_days: int = 14
) -> list[tuple[PostMortem, str]]:
    """Post-mortems that need attention, oldest event first.

    - the event has passed and no section is filled in yet
    - the outcome is still ``pending`` *outcome_after_days* after the event
    Notes made ahead of an event (future EVENT_DATE) are not due yet.
    """
    out: list[tuple[PostMortem, str]] = []
    for pm in sorted(pms, key=lambda p: (p.event_date or date.min, p.path)):
        if pm.event_date is None or pm.event_date > today:
            continue
        written = [n for n in SECTION_NAMES if n in pm.sections]
        if not written:
            days = (today - pm.event_date).days
            when = "today" if days == 0 else f"{days} day{'s' if days != 1 else ''} ago"
            out.append((pm, f"not written up yet (event {when})"))
        elif pm.outcome == "pending" and (today - pm.event_date).days >= outcome_after_days:
            out.append((pm, "outcome still pending; add the result or feedback"))
    return out


# --------------------------------------------------------------------------- journals


@dataclass
class JournalExcerpt:
    path: str
    node_id: str | None
    day: date
    text: str
    hits: int


def journal_excerpts(
    index: VaultIndex,
    start: date,
    end: date,
    terms: list[str],
    *,
    context_lines: int = 2,
    max_chars_per_note: int = 1_500,
) -> list[JournalExcerpt]:
    """Journal text between *start* and *end* (inclusive), oldest first.

    With *terms*, only lines matching a term (plus *context_lines* around
    them) are kept and journals with no match are skipped.  Without terms each
    journal's own text is kept.  Agent-written sections are left out.
    """
    pats = [re.compile(r"\b" + re.escape(t.strip()), re.I) for t in terms if t.strip()]
    out: list[JournalExcerpt] = []
    for note in index.notes.values():
        day = note.journal_date
        if day is None or not (start <= day <= end):
            continue
        skip: set[int] = set()
        for h in note.headings:
            if h.title.lower() in AGENT_HEADINGS:
                skip.update(range(h.line, h.end_line))
        keep_idx: list[int] = []
        in_drawer = False
        for i, line in enumerate(note.lines):
            s = line.strip()
            if s.upper() == ":PROPERTIES:":
                in_drawer = True
                continue
            if in_drawer:
                if s.upper() == ":END:":
                    in_drawer = False
                continue
            if i in skip or _KEYWORD_LINE_RE.match(line) or not s:
                continue
            keep_idx.append(i)
        hits = 0
        if pats:
            hit_lines = [i for i in keep_idx if any(p.search(note.lines[i]) for p in pats)]
            hits = len(hit_lines)
            if not hit_lines:
                continue
            wanted: set[int] = set()
            pos = {i: k for k, i in enumerate(keep_idx)}
            for i in hit_lines:
                k = pos[i]
                for j in keep_idx[max(0, k - context_lines) : k + context_lines + 1]:
                    wanted.add(j)
            chosen = sorted(wanted)
        else:
            chosen = keep_idx
        pieces: list[str] = []
        prev = None
        for i in chosen:
            if prev is not None and i - prev > 1 and pats:
                pieces.append("[...]")
            pieces.append(note.lines[i].rstrip())
            prev = i
        text = "\n".join(pieces)
        if len(text) > max_chars_per_note:
            text = text[:max_chars_per_note].rstrip() + " [...]"
        out.append(JournalExcerpt(note.path, note.node_id, day, text, hits))
    out.sort(key=lambda j: (j.day, j.path))
    return out


def _fit_excerpts(excerpts: list[JournalExcerpt], budget_chars: int) -> list[JournalExcerpt]:
    """Shrink per-journal text evenly until the total fits; drop the emptiest if needed."""
    items = list(excerpts)
    while items and sum(len(j.text) for j in items) > budget_chars:
        cap = max(200, budget_chars // len(items))
        if all(len(j.text) <= cap for j in items):
            items.sort(key=lambda j: (j.hits, j.day))
            items.pop(0)
            items.sort(key=lambda j: (j.day, j.path))
            continue
        items = [
            JournalExcerpt(j.path, j.node_id, j.day, j.text[:cap].rstrip() + " [...]", j.hits)
            if len(j.text) > cap
            else j
            for j in items
        ]
    return items


# --------------------------------------------------------------------------- draft


@dataclass
class DraftContext:
    title: str
    kind: str
    event_date: date
    start: date
    end: date
    terms: list[str]
    excerpts: list[JournalExcerpt]
    prep: list[tuple[str, str, list[tuple[str, int]]]]  # (path, title, [(heading, words)])
    max_tokens: int

    @property
    def approx_tokens(self) -> int:
        return estimate_tokens(render_draft_message(self))


def build_draft_context(
    index: VaultIndex,
    *,
    title: str,
    kind: str,
    event_date: date,
    start: date,
    end: date,
    terms: list[str],
    prep_notes: list[OrgNote] | None = None,
    max_tokens: int = DEFAULT_DRAFT_TOKENS,
) -> DraftContext:
    if max_tokens < 2_000:
        raise ValueError("max_tokens must be at least 2000")
    if end < start:
        raise ValueError("end date is before start date")
    prep = [
        (n.path, n.display_title, heading_word_counts(n)) for n in (prep_notes or [])
    ]
    ctx = DraftContext(title, kind, event_date, start, end, list(terms), [], prep, max_tokens)
    overhead = len(render_draft_message(ctx))
    budget = max_tokens * CHARS_PER_TOKEN - overhead - 200
    ctx.excerpts = _fit_excerpts(journal_excerpts(index, start, end, terms), max(budget, 0))
    return ctx


def render_draft_message(ctx: DraftContext) -> str:
    out = [
        f"# Event: {ctx.title}",
        f"Kind: {ctx.kind}",
        f"Event date: {ctx.event_date.isoformat()}",
        f"Journal window: {ctx.start.isoformat()} to {ctx.end.isoformat()}",
        f"Search terms: {', '.join(ctx.terms) or '(none: whole entries)'}",
        "",
    ]
    for path, title, rows in ctx.prep:
        total = sum(w for _, w in rows) or 1
        out.append(f"## Prep outline: {title} ({path})")
        for heading, words in rows:
            out.append(f"- {heading}: {words} words ({100 * words // total}%)")
        out.append("")
    out.append("## Journal entries")
    if not ctx.excerpts:
        out.append("(no journal entries matched)")
    for j in ctx.excerpts:
        out.append(f"### {j.day.isoformat()} ({j.path})")
        out.append(j.text)
        out.append("")
    out.append("Return the JSON object only.")
    return "\n".join(out)


@dataclass
class DraftResult:
    sections: dict[str, str]
    felt_hint: int | None
    outcome_hint: str
    open_questions: list[str]
    unverified_quotes: list[str] = field(default_factory=list)
    parsed: bool = True
    raw: str = ""


def parse_draft_response(raw: str, ctx: DraftContext) -> DraftResult:
    """Keep known sections; flag quoted phrases that are not in the journal text."""
    try:
        data = _extract_json(raw)
    except ValueError:
        return DraftResult({}, None, "unknown", [], parsed=False, raw=raw)
    if not isinstance(data, dict):
        return DraftResult({}, None, "unknown", [], parsed=False, raw=raw)
    raw_sections = data.get("sections") or {}
    if not isinstance(raw_sections, dict):
        raw_sections = {}
    canon = {n.lower(): n for n in SECTION_NAMES}
    sections: dict[str, str] = {}
    for key, value in raw_sections.items():
        name = canon.get(str(key).strip().lower())
        if name is None:
            continue
        if isinstance(value, list):
            value = "\n".join(f"- {v}" for v in value)
        text = str(value or "").strip()
        if text:
            sections[name] = text
    source_text = "\n".join(j.text for j in ctx.excerpts)
    unverified: list[str] = []
    for text in sections.values():
        for q in _QUOTE_RE.findall(text):
            if not quote_in_text(q, source_text) and q not in unverified:
                unverified.append(q)
    felt = data.get("felt_hint")
    felt_hint = int(felt) if isinstance(felt, (int, float)) and 1 <= felt <= 5 else None
    outcome = str(data.get("outcome_hint") or "unknown").strip().lower()
    if outcome not in OUTCOMES:
        outcome = "unknown"
    questions = data.get("open_questions") or []
    if not isinstance(questions, list):
        questions = []
    return DraftResult(
        sections=sections,
        felt_hint=felt_hint,
        outcome_hint=outcome,
        open_questions=[str(q).strip() for q in questions if str(q).strip()][:10],
        unverified_quotes=unverified,
        parsed=True,
        raw=raw,
    )


def render_draft_note(
    ctx: DraftContext,
    result: DraftResult,
    *,
    org: str = "",
    model_label: str = "",
    now: datetime | None = None,
    node_id: str | None = None,
) -> str:
    """A full post-mortem note pre-filled by the model, with a review section at the end."""
    now = now or datetime.now()
    links = [(j.node_id, f"Journal {j.day.isoformat()}") for j in ctx.excerpts if j.node_id]
    review = [
        "* Draft review (delete this section once checked)",
        f"Drafted {now.strftime('%Y-%m-%d %H:%M')} by {model_label or 'the LLM'} from "
        f"{len(ctx.excerpts)} journal entries ({ctx.start.isoformat()} to {ctx.end.isoformat()}). "
        "Nothing in your notes was changed. Check every section against your memory.",
    ]
    if not result.parsed:
        review.append("The model output could not be parsed, so the sections are empty.")
        review.append("#+begin_example")
        review.append(_org_escape(result.raw.replace("#+end_example", "# +end_example")))
        review.append("#+end_example")
    if result.unverified_quotes:
        review.append("** Quotes not found in the journal text")
        review.extend(f"- \"{_org_escape(q)}\"" for q in result.unverified_quotes)
    if result.open_questions:
        review.append("** Questions only you can answer")
        review.extend(f"- {_org_escape(q)}" for q in result.open_questions)
    return render_postmortem_note(
        ctx.title,
        kind=ctx.kind,
        event_date=ctx.event_date,
        org=org,
        keywords=ctx.terms,
        links=links,
        node_id=node_id,
        now=now,
        sections=result.sections,
        felt=result.felt_hint,
        outcome=result.outcome_hint,
        extra="\n".join(review),
    )


# --------------------------------------------------------------------------- patterns


@dataclass
class EventBundle:
    key: str  # E1, E2, ...
    pm: PostMortem
    digest: str
    journals: list[tuple[str, JournalExcerpt]]  # (key like E1-J1, excerpt)


@dataclass
class PatternsContext:
    bundles: list[EventBundle]
    open_actions: list[tuple[str, str]]  # (event key, action)
    max_tokens: int
    trimmed: bool = False

    @property
    def approx_tokens(self) -> int:
        return estimate_tokens(render_patterns_message(self))

    def sources(self) -> dict[str, tuple[str, str | None, str, set[str]]]:
        """key -> (path, node id, label, event keys it belongs to)."""
        out: dict[str, tuple[str, str | None, str, set[str]]] = {}
        for b in self.bundles:
            out[b.key] = (b.pm.path, b.pm.node_id, f"Post-mortem: {b.pm.title}", {b.key})
            for jkey, j in b.journals:
                out[jkey] = (j.path, j.node_id, f"Journal {j.day.isoformat()}", {b.key})
        # A journal near two events belongs to both.
        by_path: dict[str, set[str]] = {}
        for _, (path, _, _, events) in out.items():
            by_path.setdefault(path, set()).update(events)
        return {k: (p, i, label, by_path[p]) for k, (p, i, label, _) in out.items()}


def _digest(pm: PostMortem, budget_chars: int) -> str:
    """Section text in priority order, cut to *budget_chars*."""
    parts: list[str] = []
    size = 0
    names = list(_SECTION_PRIORITY) + [n for n in pm.sections if n not in _SECTION_PRIORITY]
    for name in names:
        text = pm.sections.get(name)
        if not text:
            continue
        block = f"[{name}]\n{text}"
        room = budget_chars - size
        if room < 120:
            break
        if len(block) > room:
            block = block[: room - 6].rstrip() + " [...]"
        parts.append(block)
        size += len(block) + 1
    return "\n".join(parts) if parts else "(no sections filled in)"


def build_patterns_context(
    index: VaultIndex,
    pms: list[PostMortem],
    *,
    max_tokens: int = DEFAULT_PATTERNS_TOKENS,
    days_before: int = 3,
    days_after: int = 7,
    journals_per_event: int = 4,
) -> PatternsContext:
    """Bundle each post-mortem with nearby journal excerpts, sized to *max_tokens*.

    The budget is split evenly between events.  Within an event, about two
    thirds go to the post-mortem and the rest to journal excerpts that mention
    its org or keywords.
    """
    if max_tokens < 2_000:
        raise ValueError("max_tokens must be at least 2000")
    open_actions = [(f"E{i}", a) for i, pm in enumerate(pms, 1) for a in pm.open_actions]
    shell = PatternsContext([], open_actions, max_tokens)
    overhead = len(render_patterns_message(shell)) + 300
    per_event = max(600, (max_tokens * CHARS_PER_TOKEN - overhead) // max(1, len(pms)))
    bundles: list[EventBundle] = []
    trimmed = False
    for i, pm in enumerate(pms, 1):
        key = f"E{i}"
        full = sum(len(t) for t in pm.sections.values())
        digest = _digest(pm, int(per_event * 0.65))
        trimmed = trimmed or full > int(per_event * 0.65)
        journals: list[tuple[str, JournalExcerpt]] = []
        terms = [t for t in [pm.org, *pm.keywords] if t]
        if pm.event_date and terms:
            found = journal_excerpts(
                index,
                pm.event_date - timedelta(days=days_before),
                pm.event_date + timedelta(days=days_after),
                terms,
                context_lines=1,
                max_chars_per_note=600,
            )
            found = [j for j in found if j.path != pm.path]
            found.sort(key=lambda j: -j.hits)
            found = sorted(found[:journals_per_event], key=lambda j: j.day)
            room = per_event - len(digest)
            fitted = _fit_excerpts(found, max(room, 0))
            trimmed = trimmed or len(fitted) < len(found)
            journals = [(f"{key}-J{n}", j) for n, j in enumerate(fitted, 1)]
        bundles.append(EventBundle(key, pm, digest, journals))
    return PatternsContext(bundles, open_actions, max_tokens, trimmed)


def render_patterns_message(ctx: PatternsContext) -> str:
    out = [f"# Post-mortems: {len(ctx.bundles)} events, oldest first", ""]
    if ctx.bundles:
        out.append("## Felt vs. outcome")
        for b in ctx.bundles:
            felt = b.pm.felt if b.pm.felt is not None else "?"
            out.append(f"- {b.key}: felt {felt}/5, outcome {b.pm.outcome}")
        out.append("")
    if ctx.open_actions:
        out.append("## Unchecked 'Next time' items from these post-mortems")
        for key, action in ctx.open_actions:
            out.append(f"- {key}: {action}")
        out.append("")
    for b in ctx.bundles:
        pm = b.pm
        when = pm.event_date.isoformat() if pm.event_date else "date unknown"
        org = f", {pm.org}" if pm.org else ""
        out.append(f"## [{b.key}] {pm.title} ({pm.kind}{org}, {when})")
        out.append(b.digest)
        for jkey, j in b.journals:
            out.append(f"### [{jkey}] Journal {j.day.isoformat()}")
            out.append(j.text)
        out.append("")
    out.append("Return the JSON object only.")
    return "\n".join(out)


@dataclass
class Evidence:
    source: str
    quote: str
    path: str
    node_id: str | None
    label: str


@dataclass
class Pattern:
    type: str
    title: str
    rationale: str
    confidence: float | None
    try_next: str
    evidence: list[Evidence]
    events: list[str]


@dataclass
class PatternsResult:
    summary: str
    patterns: list[Pattern]
    observations: list[Pattern]
    questions: list[str]
    dropped: list[dict[str, Any]] = field(default_factory=list)
    parsed: bool = True
    raw: str = ""


def parse_patterns_response(
    raw: str, ctx: PatternsContext, index: VaultIndex
) -> PatternsResult:
    """Validate model output.

    Evidence is kept only when its source key exists and its quote is found in
    that note's text.  A pattern needs kept evidence from two or more events;
    with one event it becomes an observation; with none it is dropped.
    """
    try:
        data = _extract_json(raw)
    except ValueError:
        return PatternsResult("", [], [], [], parsed=False, raw=raw)
    if not isinstance(data, dict):
        return PatternsResult("", [], [], [], parsed=False, raw=raw)

    sources = ctx.sources()
    texts: dict[str, str] = {}
    dropped: list[dict[str, Any]] = []
    patterns: list[Pattern] = []
    observations: list[Pattern] = []
    seen: set[str] = set()

    items: list[Any] = []
    for bucket in ("patterns", "observations"):
        value = data.get(bucket) or []
        if isinstance(value, list):
            items.extend(value)

    for item in items:
        if not isinstance(item, dict):
            dropped.append({"item": item, "reason": "not an object"})
            continue
        ptype = str(item.get("type") or "").strip().lower()
        title = str(item.get("title") or "").strip()
        if ptype not in PATTERN_TYPES:
            dropped.append({"item": item, "reason": f"unknown type {ptype!r}"})
            continue
        if not title:
            dropped.append({"item": item, "reason": "no title"})
            continue
        if title.lower() in seen:
            dropped.append({"item": item, "reason": "duplicate"})
            continue
        evidence: list[Evidence] = []
        raw_ev = item.get("evidence") or []
        for ev in raw_ev if isinstance(raw_ev, list) else []:
            if not isinstance(ev, dict):
                continue
            src = str(ev.get("source") or "").strip().strip("[]")
            quote = str(ev.get("quote") or "").strip()
            if src not in sources:
                dropped.append({"item": ev, "reason": f"unknown source {src!r}"})
                continue
            path, node_id, label, _ = sources[src]
            if path not in texts:
                texts[path] = index.notes[path].text if path in index.notes else ""
            if not quote_in_text(quote, texts[path]):
                dropped.append({"item": ev, "reason": "quote not found in source"})
                continue
            evidence.append(Evidence(src, quote, path, node_id, label))
        events = sorted({e for ev in evidence for e in sources[ev.source][3]}, key=_event_order)
        if not evidence:
            dropped.append({"item": {"title": title}, "reason": "no verifiable evidence"})
            continue
        pat = Pattern(
            type=ptype,
            title=title,
            rationale=str(item.get("rationale") or "").strip(),
            confidence=_confidence(item.get("confidence")),
            try_next=str(item.get("try_next") or "").strip(),
            evidence=evidence,
            events=events,
        )
        seen.add(title.lower())
        (patterns if len(events) >= 2 else observations).append(pat)

    patterns.sort(key=lambda p: (-len(p.events), -(p.confidence or 0.0)))
    observations.sort(key=lambda p: -(p.confidence or 0.0))
    questions = data.get("questions") or []
    if not isinstance(questions, list):
        questions = []
    return PatternsResult(
        summary=str(data.get("summary") or "").strip(),
        patterns=patterns[:8],
        observations=observations[:8],
        questions=[str(q).strip() for q in questions if str(q).strip()][:6],
        dropped=dropped,
        parsed=True,
        raw=raw,
    )


def _event_order(key: str) -> int:
    try:
        return int(key.lstrip("E"))
    except ValueError:
        return 0


def _link(node_id: str | None, path: str, label: str, roam_root: Path | None) -> str:
    if node_id:
        return f"[[id:{node_id}][{label}]]"
    target = (roam_root / path) if roam_root else Path(path)
    return f"[[file:{target}][{label}]]"


def render_patterns_org(
    ctx: PatternsContext,
    result: PatternsResult,
    *,
    model_label: str = "",
    roam_root: Path | None = None,
    generated_at: datetime | None = None,
) -> str:
    """Org report a human reads.  No :ID:, so org-roam does not index it."""
    ts = (generated_at or datetime.now()).strftime("%Y-%m-%d %H:%M")
    by_key = {b.key: b for b in ctx.bundles}
    out = [
        "#+title: Post-mortem patterns",
        f"#+date: {ts}",
        "#+filetags: :postmortem_review:",
        "",
        "* How to read this",
        "Nothing in your notes was changed. Every quote below was found in the note it",
        "cites; patterns need evidence from two or more events. Treat each one as a",
        "question to check against your memory, not a verdict.",
        "",
        f"- Model :: {model_label or 'unknown'}",
        f"- Context :: ~{ctx.approx_tokens} tokens"
        + (" (some text trimmed to fit)" if ctx.trimmed else ""),
        "",
        "* Events",
    ]
    for b in ctx.bundles:
        pm = b.pm
        when = pm.event_date.isoformat() if pm.event_date else "date unknown"
        felt = f"felt {pm.felt}/5" if pm.felt is not None else "felt ?"
        out.append(
            f"- {b.key} :: {_link(pm.node_id, pm.path, pm.title, roam_root)} "
            f"({pm.kind}, {when}, {felt}, outcome {pm.outcome}, {len(b.journals)} journal excerpts)"
        )
    out += ["", "* Summary", _org_escape(result.summary) if result.summary else "(no summary)", ""]

    def _block(p: Pattern) -> None:
        out.append(f"** {p.title}")
        out.append(":PROPERTIES:")
        out.append(f":TYPE: {p.type}")
        if p.confidence is not None:
            out.append(f":CONFIDENCE: {p.confidence:.2f}")
        out.append(f":EVENTS: {' '.join(p.events)}")
        out.append(":END:")
        if p.rationale:
            out.append(_org_escape(p.rationale))
        for ev in p.evidence:
            out.append(
                f"- {_link(ev.node_id, ev.path, ev.label, roam_root)} ({ev.source}) :: "
                f"\"{_org_escape(ev.quote)}\""
            )
        if p.try_next:
            out.append(f"- Try next :: {_org_escape(p.try_next)}")
        out.append("")

    out.append("* Patterns across events")
    if not result.patterns:
        if len(ctx.bundles) < 2:
            out.append("Patterns need two or more post-mortems; only one was found.")
        elif result.parsed:
            out.append("No pattern passed validation.")
        else:
            out.append("The model output could not be parsed; see Raw output.")
        out.append("")
    for p in result.patterns:
        _block(p)
    if result.observations:
        out.append("* Single-event observations")
        for p in result.observations:
            _block(p)
    if ctx.open_actions:
        out.append("* Unchecked 'Next time' items")
        for key, action in ctx.open_actions:
            title = by_key[key].pm.title if key in by_key else key
            out.append(f"- [ ] {_org_escape(action)} ({title})")
        out.append("")
    if result.questions:
        out.append("* Questions to sit with")
        out.extend(f"- {_org_escape(q)}" for q in result.questions)
        out.append("")
    if result.dropped:
        out.append(f"* Dropped by validation ({len(result.dropped)})")
        for d in result.dropped[:20]:
            out.append(f"- {d['reason']}")
        out.append("")
    if not result.parsed and result.raw:
        out.append("* Raw output")
        out.append("#+begin_example")
        out.append(_org_escape(result.raw.replace("#+end_example", "# +end_example")))
        out.append("#+end_example")
        out.append("")
    return "\n".join(out).rstrip() + "\n"


def _atomic_write(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def write_patterns_report(
    ctx: PatternsContext,
    result: PatternsResult,
    out_dir: Path,
    *,
    model_label: str = "",
    roam_root: Path | None = None,
    when: datetime | None = None,
) -> tuple[Path, Path]:
    when = when or datetime.now()
    out_dir = Path(out_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{when.strftime('%Y%m%d-%H%M%S')}-postmortem-patterns"
    org_path, json_path = out_dir / f"{stem}.org", out_dir / f"{stem}.json"
    sidecar = {
        "generated_at": when.isoformat(timespec="seconds"),
        "model": model_label,
        "approx_context_tokens": ctx.approx_tokens,
        "trimmed": ctx.trimmed,
        "events": [
            {
                "key": b.key,
                "path": b.pm.path,
                "id": b.pm.node_id,
                "title": b.pm.title,
                "kind": b.pm.kind,
                "event_date": b.pm.event_date.isoformat() if b.pm.event_date else None,
                "felt": b.pm.felt,
                "outcome": b.pm.outcome,
                "journals": [{"key": k, "path": j.path} for k, j in b.journals],
            }
            for b in ctx.bundles
        ],
        "summary": result.summary,
        "parsed": result.parsed,
        "patterns": [asdict(p) for p in result.patterns],
        "observations": [asdict(p) for p in result.observations],
        "questions": result.questions,
        "open_actions": [{"event": k, "action": a} for k, a in ctx.open_actions],
        "dropped": result.dropped,
    }
    _atomic_write(
        org_path,
        render_patterns_org(
            ctx, result, model_label=model_label, roam_root=roam_root, generated_at=when
        ),
    )
    _atomic_write(json_path, json.dumps(sidecar, indent=2, default=str) + "\n")
    return org_path, json_path
