"""On-demand LLM review of one org-roam note (or one heading of it).

The review never edits the note.  It builds a bounded context (the note or a
slice of it, its graph neighbours, a catalogue of linkable notes and the
unlinked mentions the index already found), asks the configured LLM backend
for structured JSON suggestions, drops anything it cannot verify (for example
links to IDs that do not exist), and writes an org review file plus a JSON
sidecar for a human to accept or ignore.

Sized for a local model: the default budget is ~12k tokens of input, using the
repo's ``len(text) // 3`` estimate.  Large notes are reviewed one heading or
one part at a time.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Protocol

from engineering_hub.llm.answers import ask
from engineering_hub.vault.index import Heading, Mention, OrgNote, VaultIndex

CHARS_PER_TOKEN = 3
DEFAULT_MAX_CONTEXT_TOKENS = 12_000
DEFAULT_RESPONSE_TOKENS = 2_000
PROMPT_FILENAME = "note-reviewer.txt"

SUGGESTION_TYPES = ("add_link", "add_tag", "add_alias", "split", "stale", "fix")

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
_TAG_RE = re.compile(r"^[\w@#%-]+$")
_SLUG_RE = re.compile(r"[^a-z0-9]+")
_KEYWORD_LINE_RE = re.compile(r"^\s*#\+")

DEFAULT_SYSTEM_PROMPT = """\
You review one note from an engineer's org-roam knowledge base and suggest
improvements. You never rewrite the note. A human reads your suggestions and
decides what to apply.

Look for:
- add_link: the note discusses another note in the catalogue or neighbours but
  does not link to it. Use only labels from the context, like N3.
- add_tag: a short filetag that would group this note with related notes.
- add_alias: another name the note's subject goes by in the text (acronyms,
  short names), so mentions elsewhere can be linked.
- split: a section that is really its own topic and deserves its own note.
- stale: a fact, status or plan that reads as out of date or contradicted.
- fix: a broken link, a Markdown heading (`# ...`) inside org, or a structural
  problem.

Rules:
- Quote a short phrase from the note in "where" so the human can find the spot.
- Prefer a few high-value suggestions over many weak ones (at most 12).
- Confidence is a number from 0 to 1.
- Answer with one JSON object and nothing else, in this shape:
{"summary": "<2-3 sentences on what the note is and its main gap>",
 "suggestions": [
   {"type": "add_link", "target": "<label, like N3>", "where": "<phrase>",
    "rationale": "<why>", "confidence": 0.8},
   {"type": "add_tag", "tag": "<tag>", "rationale": "<why>", "confidence": 0.6},
   {"type": "add_alias", "alias": "<alias>", "rationale": "<why>", "confidence": 0.6},
   {"type": "split", "where": "<heading or phrase>", "title": "<new note title>",
    "rationale": "<why>", "confidence": 0.5},
   {"type": "stale", "where": "<phrase>", "rationale": "<why>", "confidence": 0.5},
   {"type": "fix", "where": "<phrase>", "text": "<what to change>",
    "rationale": "<why>", "confidence": 0.7}
 ]}
"""


class CompletionBackend(Protocol):
    def complete(self, system: str, user_message: str, max_tokens: int) -> str: ...


def estimate_tokens(text: str) -> int:
    return len(text) // CHARS_PER_TOKEN


def load_system_prompt(prompts_dir: Path | None) -> str:
    """Read ``note-reviewer.txt`` from *prompts_dir* if present, else the built-in prompt."""
    if prompts_dir is not None:
        path = Path(prompts_dir) / PROMPT_FILENAME
        if path.is_file():
            text = path.read_text(encoding="utf-8").strip()
            if text:
                return text
    return DEFAULT_SYSTEM_PROMPT


# --------------------------------------------------------------------------- context


@dataclass
class NeighbourSummary:
    path: str
    node_id: str | None
    title: str
    direction: str  # "out" (this note links to it) | "in" (it links here)
    kind: str
    excerpt: str


@dataclass
class ReviewContext:
    note_path: str
    note_id: str | None
    title: str
    scope: str  # "whole note", "heading: X", "part 2 of 5"
    part: int
    parts: int
    start_line: int
    end_line: int
    body: str
    outline: list[str]
    neighbours: list[NeighbourSummary]
    catalogue: list[dict[str, str]]
    mentions: list[Mention]
    tags: list[str]
    aliases: list[str]
    max_tokens: int
    truncated: bool = False
    # path -> {"id", "title"} for each mention target
    mention_targets: dict[str, dict[str, str]] = field(default_factory=dict)
    note_abs_path: str = ""

    @property
    def approx_tokens(self) -> int:
        return estimate_tokens(render_user_message(self))


def _note_excerpt(note: OrgNote, max_chars: int) -> str:
    """Opening prose of a note, skipping keywords, drawers and blank lines."""
    out: list[str] = []
    in_drawer = False
    size = 0
    for line in note.lines:
        s = line.strip()
        if s.upper() == ":PROPERTIES:":
            in_drawer = True
            continue
        if in_drawer:
            if s.upper() == ":END:":
                in_drawer = False
            continue
        if not s or _KEYWORD_LINE_RE.match(line):
            continue
        out.append(s)
        size += len(s) + 1
        if size >= max_chars:
            break
    text = " ".join(out)
    return text[:max_chars].rstrip() + ("…" if len(text) > max_chars else "")


def _split_parts(
    lines: list[str], start: int, end: int, budget_chars: int
) -> list[tuple[int, int]]:
    """Split ``lines[start:end]`` into ranges of at most *budget_chars*.

    Breaks fall on a heading line when one lies in the back half of the range.
    """
    parts: list[tuple[int, int]] = []
    cur_start = start
    size = 0
    last_heading = None
    for i in range(start, end):
        n = len(lines[i]) + 1
        if lines[i].startswith("*") and i > cur_start:
            last_heading = i
        if size + n > budget_chars and i > cur_start:
            use_heading = last_heading and last_heading - cur_start >= (i - cur_start) // 2
            cut = last_heading if use_heading else i
            parts.append((cur_start, cut))
            size = sum(len(lines[j]) + 1 for j in range(cut, i))
            cur_start = cut
            last_heading = None
        size += n
    parts.append((cur_start, end))
    return parts


def _outline(note: OrgNote, max_items: int = 60) -> list[str]:
    rows = []
    for h in note.headings[:max_items]:
        rows.append(f"{'  ' * (h.level - 1)}- {h.title}")
    if len(note.headings) > max_items:
        rows.append(f"- … {len(note.headings) - max_items} more headings")
    return rows


def _catalogue(index: VaultIndex, exclude: str, limit: int) -> list[dict[str, str]]:
    """Non-journal notes with IDs that *exclude* doesn't link to yet, most linked-to first."""
    linked = index.out_links.get(exclude, ())
    rows = [
        n
        for n in index.notes.values()
        if n.node_id and n.path != exclude and n.path not in linked
        and n.kind not in ("journal", "agent")
    ]
    rows.sort(key=lambda n: (-len(index.in_links.get(n.path, ())), n.display_title.lower()))
    return [
        {"id": n.node_id or "", "title": n.display_title, "aliases": ", ".join(n.aliases)}
        for n in rows[:limit]
    ]


def build_review_context(
    index: VaultIndex,
    note: OrgNote,
    *,
    heading: str | None = None,
    part: int = 1,
    max_tokens: int = DEFAULT_MAX_CONTEXT_TOKENS,
    max_neighbours: int = 12,
    neighbour_chars: int = 500,
    catalogue_limit: int = 80,
) -> ReviewContext:
    """Build a bounded review context for *note* (or one heading of it).

    Roughly 60% of the budget goes to the note body; the rest to the outline,
    neighbours, catalogue and mention candidates.  If the body does not fit it
    is split into parts at heading boundaries and *part* selects one.
    """
    if max_tokens < 2_000:
        raise ValueError("max_tokens must be at least 2000")
    lines = note.lines
    start, end = 0, len(lines)
    scope = "whole note"
    if heading:
        h: Heading | None = note.heading_by_title(heading)
        if h is None:
            matches = [x for x in note.headings if heading.lower() in x.title.lower()]
            h = matches[0] if len(matches) == 1 else None
        if h is None:
            raise LookupError(f"No heading matching {heading!r} in {note.path}")
        start, end = h.line, h.end_line
        scope = f"heading: {h.title}"

    body_budget = int(max_tokens * 0.6) * CHARS_PER_TOKEN
    ranges = _split_parts(lines, start, end, body_budget)
    parts = len(ranges)
    if not 1 <= part <= parts:
        raise ValueError(f"part must be between 1 and {parts}")
    p_start, p_end = ranges[part - 1]
    body = "\n".join(lines[p_start:p_end])
    truncated = False
    if len(body) > body_budget:  # a single giant line; hard cut
        body = body[:body_budget]
        truncated = True
    if parts > 1:
        scope = f"{scope}, part {part} of {parts}"

    outs, ins = index.neighbours(note.path)
    neighbours: list[NeighbourSummary] = []
    ordered = [(p, "out") for p in outs] + [(p, "in") for p in ins if p not in outs]
    # Prefer project/reference notes over journals when trimming.
    ordered.sort(key=lambda x: index.notes[x[0]].kind == "journal")
    for p, direction in ordered[:max_neighbours]:
        n = index.notes[p]
        neighbours.append(
            NeighbourSummary(
                path=p,
                node_id=n.node_id,
                title=n.display_title,
                direction=direction,
                kind=n.kind,
                excerpt=_note_excerpt(n, neighbour_chars),
            )
        )

    mentions = [
        m
        for m in index.unlinked_mentions(src=note.path, max_per_pair=1)
        if p_start <= m.line < p_end
    ]

    ctx = ReviewContext(
        note_path=note.path,
        note_id=note.node_id,
        title=note.display_title,
        scope=scope,
        part=part,
        parts=parts,
        start_line=p_start,
        end_line=p_end,
        body=body,
        outline=_outline(note),
        neighbours=neighbours,
        catalogue=_catalogue(index, note.path, catalogue_limit),
        mentions=mentions,
        tags=list(note.tags),
        aliases=list(note.aliases),
        max_tokens=max_tokens,
        truncated=truncated,
        note_abs_path=str(note.abs_path),
        mention_targets={
            m.target: {
                "id": index.notes[m.target].node_id or "",
                "title": index.notes[m.target].display_title,
            }
            for m in mentions
        },
    )
    # Trim the optional sections until the whole message fits.
    def _can_trim() -> bool:
        return bool(ctx.catalogue or ctx.neighbours or len(ctx.outline) > 10)

    while ctx.approx_tokens > max_tokens and _can_trim():
        if len(ctx.catalogue) > 20:
            ctx.catalogue = ctx.catalogue[: len(ctx.catalogue) // 2]
        elif ctx.neighbours:
            ctx.neighbours.pop()
        elif len(ctx.outline) > 10:
            ctx.outline = ctx.outline[:10] + ["- … (outline trimmed)"]
        else:
            ctx.catalogue = []
    return ctx


def link_labels(ctx: ReviewContext) -> dict[str, str]:
    """Node ID -> short label (N1, N2, ...) for every note the model may link to.

    Models miscopy long IDs; a label is one token or two.
    """
    ids = [n.node_id for n in ctx.neighbours if n.direction == "in"]
    ids += [ctx.mention_targets.get(m.target, {}).get("id") for m in ctx.mentions]
    ids += [c["id"] for c in ctx.catalogue]
    return {x: f"N{i}" for i, x in enumerate(dict.fromkeys(x for x in ids if x), 1)}


def render_user_message(ctx: ReviewContext) -> str:
    """The user message sent to the model."""
    labels = link_labels(ctx)

    def tag(node_id: str | None) -> str:
        return f"[{labels[node_id]}] " if node_id in labels else ""

    out: list[str] = []
    out.append(f"# Note under review: {ctx.title}")
    out.append(f"Path: {ctx.note_path}")
    out.append(f"Scope: {ctx.scope}")
    out.append(f"Filetags: {', '.join(ctx.tags) or '(none)'}")
    out.append(f"Aliases: {', '.join(ctx.aliases) or '(none)'}")
    out.append("")
    if ctx.outline:
        out.append("## Outline of the whole note")
        out.extend(ctx.outline)
        out.append("")
    out.append(f"## Note text (lines {ctx.start_line + 1}-{ctx.end_line})")
    out.append("<note>")
    out.append(ctx.body)
    out.append("</note>")
    if ctx.truncated:
        out.append("(text was cut to fit the context budget)")
    out.append("")
    if ctx.neighbours:
        out.append("## Linked notes")
        for n in ctx.neighbours:
            arrow = "this note links to" if n.direction == "out" else "links to this note"
            out.append(f"- {tag(n.node_id)}{n.title} ({n.kind}, {arrow}): {n.excerpt}")
        out.append("")
    if ctx.mentions:
        out.append("## Mentioned here without a link (found by exact title/alias match)")
        for m in ctx.mentions:
            t = ctx.mention_targets.get(m.target, {})
            out.append(
                f"- line {m.line + 1}: \"{m.term}\" -> {tag(t.get('id'))}"
                f"{t.get('title', m.target)}"
            )
        out.append("")
    if ctx.catalogue:
        out.append("## Notes you may link to ([label] title | aliases)")
        for c in ctx.catalogue:
            aliases = f" | {c['aliases']}" if c["aliases"] else ""
            out.append(f"- {tag(c['id'])}{c['title']}{aliases}")
        out.append("")
    out.append("Return the JSON object only.")
    return "\n".join(out)


# --------------------------------------------------------------------------- parsing


@dataclass
class Suggestion:
    suggestion_id: str
    type: str
    rationale: str
    confidence: float | None
    where: str = ""
    target_id: str | None = None
    target_title: str | None = None
    target_path: str | None = None
    tag: str | None = None
    alias: str | None = None
    title: str | None = None
    text: str | None = None


@dataclass
class ReviewResult:
    summary: str
    suggestions: list[Suggestion]
    dropped: list[dict[str, Any]] = field(default_factory=list)
    parsed: bool = True
    raw: str = ""


# A backslash JSON doesn't allow, as in LaTeX (``\\rho``) inside a string.
_BAD_ESCAPE_RE = re.compile(r'(\\["\\/bfnrt]|\\u[0-9a-fA-F]{4})|\\')


def _extract_json(raw: str) -> Any:
    text = _THINK_RE.sub("", raw).strip()
    if "<think>" in text.lower():  # unterminated think block: keep what follows the last close
        text = text.rsplit("</think>", 1)[-1]
    candidates = [m.group(1) for m in _FENCE_RE.finditer(text)] + [text]
    for cand in candidates:
        cand = cand.strip()
        try:
            return json.loads(cand)
        except (json.JSONDecodeError, ValueError):
            pass
        first, last = cand.find("{"), cand.rfind("}")
        if 0 <= first < last:
            try:
                return json.loads(cand[first : last + 1])
            except (json.JSONDecodeError, ValueError):
                pass
    fixed = _BAD_ESCAPE_RE.sub(lambda m: m[1] or "\\\\", raw)
    if fixed != raw:
        return _extract_json(fixed)
    raise ValueError("no JSON object found in model output")


def _confidence(value: Any) -> float | None:
    if isinstance(value, (int, float)):
        return max(0.0, min(1.0, float(value)))
    if isinstance(value, str):
        named = {"high": 0.8, "medium": 0.5, "low": 0.25}
        if value.strip().lower() in named:
            return named[value.strip().lower()]
        try:
            return max(0.0, min(1.0, float(value)))
        except ValueError:
            return None
    return None


def parse_review_response(
    raw: str, index: VaultIndex, note: OrgNote, ctx: ReviewContext | None = None
) -> ReviewResult:
    """Parse and validate model output.  Unverifiable suggestions are dropped, not guessed.

    *ctx* is what the model saw: it says which note each label stands for.
    """
    targets = {label: x for x, label in link_labels(ctx).items()} if ctx else {}
    try:
        data = _extract_json(raw)
    except ValueError:
        return ReviewResult(summary="", suggestions=[], parsed=False, raw=raw)
    if not isinstance(data, dict):
        return ReviewResult(summary="", suggestions=[], parsed=False, raw=raw)

    summary = str(data.get("summary") or "").strip()
    items = data.get("suggestions") or []
    if not isinstance(items, list):
        items = []

    kept: list[Suggestion] = []
    dropped: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for item in items:
        if not isinstance(item, dict):
            dropped.append({"item": item, "reason": "not an object"})
            continue
        stype = str(item.get("type") or "").strip().lower()
        if stype not in SUGGESTION_TYPES:
            dropped.append({"item": item, "reason": f"unknown type {stype!r}"})
            continue
        sug = Suggestion(
            suggestion_id="",
            type=stype,
            rationale=str(item.get("rationale") or "").strip(),
            confidence=_confidence(item.get("confidence")),
            where=str(item.get("where") or "").strip(),
        )
        key = ""
        if stype == "add_link":
            # Prompts of your own may still ask for "target_id".
            tid = str(item.get("target") or item.get("target_id") or "").strip().strip("[]")
            tid = targets.get(tid.upper(), tid.removeprefix("id:"))
            owner = index.ids.get(tid)
            if not owner:
                dropped.append({"item": item, "reason": "unknown link target"})
                continue
            target = index.notes[owner[0]]
            if target.path == note.path:
                dropped.append({"item": item, "reason": "links the note to itself"})
                continue
            if target.path in index.out_links.get(note.path, ()):
                dropped.append({"item": item, "reason": "already linked"})
                continue
            sug.target_id = tid
            sug.target_path = target.path
            sug.target_title = target.display_title
            key = tid
        elif stype == "add_tag":
            tag = str(item.get("tag") or "").strip().strip(":")
            if not tag or not _TAG_RE.match(tag):
                dropped.append({"item": item, "reason": "invalid tag"})
                continue
            if tag.lower() in {t.lower() for t in note.tags}:
                dropped.append({"item": item, "reason": "tag already present"})
                continue
            sug.tag = tag
            key = tag.lower()
        elif stype == "add_alias":
            alias = str(item.get("alias") or "").strip().strip('"')
            if not alias or len(alias) > 80:
                dropped.append({"item": item, "reason": "invalid alias"})
                continue
            existing = {a.lower() for a in note.aliases} | {(note.title or "").lower()}
            if alias.lower() in existing:
                dropped.append({"item": item, "reason": "alias already present"})
                continue
            sug.alias = alias
            key = alias.lower()
        elif stype == "split":
            sug.title = str(item.get("title") or "").strip() or None
            key = sug.where.lower()
        elif stype == "fix":
            sug.text = str(item.get("text") or "").strip() or None
            key = sug.where.lower() + "|" + (sug.text or "")
        else:  # stale
            key = sug.where.lower()
        if (stype, key) in seen:
            dropped.append({"item": item, "reason": "duplicate"})
            continue
        seen.add((stype, key))
        kept.append(sug)

    kept.sort(key=lambda s: -(s.confidence or 0.0))
    for i, s in enumerate(kept, 1):
        s.suggestion_id = f"S{i}"
    return ReviewResult(summary=summary, suggestions=kept, dropped=dropped, parsed=True, raw=raw)


# --------------------------------------------------------------------------- output


def _slug(text: str) -> str:
    return _SLUG_RE.sub("-", text.lower()).strip("-")[:50] or "note"


def _org_escape(text: str) -> str:
    """Keep model text from starting org headings or keywords inside the review file."""
    lines = []
    for line in text.splitlines():
        if line.lstrip().startswith(("*", "#+", ":")):
            line = " " + line
        lines.append(line)
    return "\n".join(lines)


def _sug_heading(s: Suggestion) -> str:
    if s.type == "add_link":
        return f"Link to {s.target_title}"
    if s.type == "add_tag":
        return f"Add tag :{s.tag}:"
    if s.type == "add_alias":
        return f"Add alias \"{s.alias}\""
    if s.type == "split":
        return f"Split out {s.title or s.where or 'a section'}"
    if s.type == "stale":
        return f"Check if stale: {s.where[:60]}"
    return f"Fix: {s.where[:60]}"


def render_review_org(
    ctx: ReviewContext,
    result: ReviewResult,
    *,
    model_label: str = "",
    generated_at: datetime | None = None,
) -> str:
    """Org file a human reads.  Has no :ID:, so org-roam does not index its links."""
    ts = (generated_at or datetime.now()).strftime("%Y-%m-%d %H:%M")
    out: list[str] = [
        f"#+title: Note review: {ctx.title}",
        f"#+date: {ts}",
        "#+filetags: :note_review:",
        "",
        "* Review instructions",
        "Nothing in your notes was changed. Each suggestion below is a proposal.",
        "Copy what you want into the note by hand, or ignore it. Link suggestions",
        "include a paste-ready link; every link target was checked against your vault.",
        "",
        f"- Note :: [[file:{ctx.note_abs_path or ctx.note_path}][{ctx.title}]] ({ctx.note_path})",
        f"- Scope :: {ctx.scope}",
        f"- Model :: {model_label or 'unknown'}",
        f"- Context :: ~{ctx.approx_tokens} tokens",
        "",
        "* Summary",
        _org_escape(result.summary) if result.summary else "(no summary)",
        "",
        "* Suggestions",
    ]
    if not result.suggestions:
        out.append(
            "No suggestions passed validation."
            if result.parsed
            else "The model output could not be parsed; see Raw output."
        )
    for s in result.suggestions:
        out.append(f"** PROPOSED {_sug_heading(s)}")
        out.append(":PROPERTIES:")
        out.append(f":SUGGESTION_ID: {s.suggestion_id}")
        out.append(f":TYPE: {s.type}")
        if s.confidence is not None:
            out.append(f":CONFIDENCE: {s.confidence:.2f}")
        if s.target_id:
            out.append(f":TARGET_ID: {s.target_id}")
            out.append(f":TARGET_PATH: {s.target_path}")
        out.append(":END:")
        if s.where:
            out.append(f"- Where :: {_org_escape(s.where)}")
        if s.type == "add_link":
            out.append(f"- Paste :: [[id:{s.target_id}][{s.target_title}]]")
        elif s.type == "add_tag":
            out.append(f"- Add to #+filetags :: :{s.tag}:")
        elif s.type == "add_alias":
            out.append(f"- Add to :ROAM_ALIASES: :: \"{s.alias}\"")
        elif s.type == "fix" and s.text:
            out.append(f"- Change :: {_org_escape(s.text)}")
        if s.rationale:
            out.append(_org_escape(s.rationale))
        out.append("")

    if ctx.mentions:
        out.append("* Unlinked mentions (exact matches, no model)")
        for m in ctx.mentions:
            t = ctx.mention_targets.get(m.target, {})
            line = f"- Line {m.line + 1}: \"{m.term}\" -> {t.get('title', m.target)}"
            if t.get("id"):
                line += f" :: [[id:{t['id']}][{t['title']}]]"
            out.append(line)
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


def review_paths(
    ctx: ReviewContext, out_dir: Path, when: datetime | None = None
) -> tuple[Path, Path]:
    when = when or datetime.now()
    stem = f"{when.strftime('%Y%m%d-%H%M%S')}-{_slug(Path(ctx.note_path).stem)}"
    if ctx.parts > 1:
        stem += f"-p{ctx.part}"
    return out_dir / f"{stem}.org", out_dir / f"{stem}.json"


def write_review(
    ctx: ReviewContext,
    result: ReviewResult,
    out_dir: Path,
    *,
    model_label: str = "",
    when: datetime | None = None,
) -> tuple[Path, Path]:
    """Write the review org file and JSON sidecar.  Refuses to overwrite the note itself."""
    when = when or datetime.now()
    out_dir = Path(out_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    org_path, json_path = review_paths(ctx, out_dir, when)
    org_text = render_review_org(ctx, result, model_label=model_label, generated_at=when)
    sidecar = {
        "generated_at": when.isoformat(timespec="seconds"),
        "model": model_label,
        "note_path": ctx.note_path,
        "note_id": ctx.note_id,
        "scope": ctx.scope,
        "part": ctx.part,
        "parts": ctx.parts,
        "lines": [ctx.start_line + 1, ctx.end_line],
        "approx_context_tokens": ctx.approx_tokens,
        "summary": result.summary,
        "parsed": result.parsed,
        "suggestions": [asdict(s) for s in result.suggestions],
        "dropped": result.dropped,
        "mentions": [asdict(m) for m in ctx.mentions],
    }
    for path, text in ((org_path, org_text), (json_path, json.dumps(sidecar, indent=2) + "\n")):
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(path)
    return org_path, json_path


def run_review(
    index: VaultIndex,
    note: OrgNote,
    backend: CompletionBackend,
    *,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    heading: str | None = None,
    part: int = 1,
    max_tokens: int = DEFAULT_MAX_CONTEXT_TOKENS,
    response_tokens: int = DEFAULT_RESPONSE_TOKENS,
) -> tuple[ReviewContext, ReviewResult]:
    """Build the context, call the model (twice if it can't be read), and validate the answer."""
    ctx = build_review_context(index, note, heading=heading, part=part, max_tokens=max_tokens)
    answer = ask(
        backend, system_prompt, render_user_message(ctx), response_tokens,
        lambda raw: parse_review_response(raw, index, note, ctx).parsed,
    )
    return ctx, parse_review_response(answer.text, index, note, ctx)
