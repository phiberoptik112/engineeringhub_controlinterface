"""Topic Finder: a slow call-and-response loop that classifies journal themes.

The daemon (or ``/topics find``) reads today's daily note minus agent-managed
sections, plus silent heuristic seeds from heading-frequency clustering, and
asks the user under ``* Topic Finder`` which content belongs to which topic,
what the kind is (work / project / life / personal / meta), and whether
themes are related or merely coincident.

Confirmed answers update ``{state_dir}/topics.yaml`` and upsert ``* Topic Map``.
Relatedness is never inferred from co-occurrence — only a user reply may set
``parent`` / ``related``.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import uuid
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any

from engineering_hub.journaler.org_writer import (
    _create_journal_file,
    _today_journal_path,
    append_to_today_journal,
    read_section_body,
    upsert_section_in_today_journal,
)
from engineering_hub.journaler.topic_taxonomy import (
    AGENT_MANAGED_JOURNAL_SECTIONS,
    apply_confirmation,
    format_topic_map_org,
    load_taxonomy,
    save_taxonomy,
    unlabeled_heuristic_seeds,
)

if TYPE_CHECKING:
    from engineering_hub.journaler.engine import ConversationEngine

logger = logging.getLogger(__name__)

DEFAULT_EXCLUDED_SECTIONS = AGENT_MANAGED_JOURNAL_SECTIONS

_REPLY_MARKER = "Reply (type your answer below this line):"

INTERVIEW_PROMPT = """\
You are the Journaler Topic Finder.  Your job is to help the user classify \
journal content into a durable topic taxonomy so later briefings do not mix \
life events with work projects.

The user may have written several unrelated things on the same day.  Same-day \
proximity, adjacent headings, or a heuristic "seen on N days" count are NOT \
evidence that two themes are related.  Never invent a link to a Django \
project or client because they appear in the same daily file.

Ask about ONE item only — the new content or unlabeled candidate below.

Confirmed topics from prior days are the source of truth.  Build on them:
- Do NOT re-ask the kind or identity of a theme that is already confirmed.
- Do NOT restart the "is this Moving or a client project?" disambiguation \
if that split is already in the roster.
- For new content, ask whether it attaches to an existing confirmed topic \
(name it and its kind), is a sub-topic of one, is a new top-level theme \
(then ask kind: work, project, life, personal, meta), or is coincidental \
timing unrelated to the roster.
- Offer "unrelated / coincidental timing" as an explicit option.
- If two confirmed topics look tangled, you may ask whether to split, merge, \
or re-parent — but only as a question, never as a fact.

Ask at most {max_questions} short questions.  Do NOT invent topics that are \
not grounded in the notes or candidate list.

Output ONE JSON object (no commentary):
{{"topic": "<short title for this interview>", "questions": ["q1", "q2"]}}

If the new content clearly belongs to a confirmed topic already listed, \
or there is nothing new to classify, output nothing.

## New content to classify
{notes}

## Confirmed topics (source of truth — already user-approved, carry over days)
{confirmed_roster}

## Heuristic candidates (NOT confirmed — frequency only; do not treat as facts)
{heuristic_seeds}
"""

RESOLUTION_PROMPT = """\
You are the Journaler Topic Finder.  Earlier you asked the user how to \
classify journal content.  Using the questions and the user's reply, emit a \
structured taxonomy update.

Rules:
- Prefer attaching to an existing confirmed topic (use its id) instead of \
creating a duplicate with a similar name.
- kind MUST be one of: work, project, life, personal, meta.  If the user did \
not give a kind and the content does not attach to a confirmed topic, use \
action "skip".
- Set parent / related ONLY when the user explicitly said those themes are \
related.  If they said the timing is coincidental, leave parent null and \
related empty.
- Never relate a life event to a project unless the user said they are linked.
- headings: journal heading titles the user attached to this topic.
- django_project_id only when kind is project and the user gave an id.

Output ONE JSON object (no commentary).  Use one of:
{{"action": "confirm", "id": "<existing-id if attaching, or omit>", "name": "<title>", "kind": "<kind>", \
"parent": null, "related": [], "aliases": [], "headings": ["..."], "django_project_id": null}}
{{"action": "recategorize", "id": "<existing-id>", "name": "<title>", "kind": "<kind>", \
"parent": "<id or null>", "related": [], "aliases": [], "headings": ["..."]}}
{{"action": "skip", "note": "<why no taxonomy change>"}}

## Interview topic
{topic}

## Your Questions
{questions}

## User Reply
{reply}

## Confirmed topics
{confirmed_roster}
"""


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------


@dataclass
class ConversationEntry:
    """A single inline interview thread anchored by ``:CONV_ID:``."""

    id: str
    source_hash: str
    topic: str
    status: str  # "awaiting_reply" | "confirmed" | "skipped"
    questions: list[str] = field(default_factory=list)
    reply_hash: str = ""
    confirmation: dict[str, Any] | None = None
    created_at: str = ""
    updated_at: str = ""

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> ConversationEntry:
        allowed = {f.name for f in cls.__dataclass_fields__.values()}
        kwargs = {k: v for k, v in data.items() if k in allowed}
        return cls(**kwargs)


@dataclass
class DayState:
    """Per-day Topic Finder conversation state."""

    conversations: list[ConversationEntry] = field(default_factory=list)
    processed_source_hashes: list[str] = field(default_factory=list)

    def find(self, conv_id: str) -> ConversationEntry | None:
        for c in self.conversations:
            if c.id == conv_id:
                return c
        return None

    def awaiting_reply(self) -> list[ConversationEntry]:
        return [c for c in self.conversations if c.status == "awaiting_reply"]


@dataclass
class CycleResult:
    """Summary of one ``run_cycle`` invocation."""

    questions_asked: int = 0
    confirmations_written: int = 0
    awaiting_reply: int = 0
    skipped_reason: str = ""

    def summary(self) -> str:
        if self.skipped_reason:
            return f"Topic Finder: {self.skipped_reason}"
        return (
            f"Topic Finder: asked {self.questions_asked} question set(s), "
            f"wrote {self.confirmations_written} confirmation(s); "
            f"{self.awaiting_reply} thread(s) awaiting reply."
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _hash(text: str) -> str:
    return hashlib.sha1(text.strip().encode("utf-8")).hexdigest()[:12]


def _heading_from_chunk(text: str) -> str:
    """First line of a note chunk, stripped of org stars/timestamps."""
    stripped = (text or "").strip()
    if not stripped:
        return ""
    first = stripped.splitlines()[0]
    first = re.sub(r"^\*+\s+", "", first)
    first = re.sub(r"^\[\d{4}-\d{2}-\d{2}[^\]]*\]\s*", "", first)
    first = re.sub(r"\s+:[\w:@]+:\s*$", "", first).strip()
    return first[:80]


def _org_timestamp() -> str:
    now = datetime.now()
    return now.strftime(f"[%Y-%m-%d {now.strftime('%a')} %H:%M]")


_SUBHEADING_RE = re.compile(r"^\*\* (.+)$", re.MULTILINE)


def _split_subblocks(body: str) -> list[str]:
    matches = list(_SUBHEADING_RE.finditer(body))
    if not matches:
        return []
    blocks: list[str] = []
    for i, m in enumerate(matches):
        start = m.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(body)
        blocks.append(body[start:end])
    return blocks


def _drawer_prop(block: str, key: str) -> str:
    m = re.search(rf"^\s*:{re.escape(key)}:\s*(.+)$", block, re.MULTILINE)
    return m.group(1).strip() if m else ""


def _reply_text(block: str) -> str:
    idx = block.find(_REPLY_MARKER)
    if idx == -1:
        return ""
    return block[idx + len(_REPLY_MARKER):].strip()


def _iter_json_objects(raw: str) -> list[dict[str, Any]]:
    text = raw.strip()
    if "```" in text:
        text = re.sub(r"```(?:json)?", "", text)
    objects: list[dict[str, Any]] = []
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            objects.append(obj)
    if objects:
        return objects
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return []
    if isinstance(parsed, dict):
        return [parsed]
    if isinstance(parsed, list):
        return [o for o in parsed if isinstance(o, dict)]
    return []


def _format_roster(taxonomy) -> str:
    confirmed = taxonomy.confirmed()
    if not confirmed:
        return "(none yet — first classification; ask kind for any new theme)"
    by_id = taxonomy.by_id()
    lines = [
        "Already confirmed (do not re-ask kind/identity; attach or extend these):"
    ]
    for topic in confirmed:
        parent = by_id.get(topic.parent or "")
        parent_bit = f", parent={parent.name}" if parent else ""
        related = [
            by_id[r].name for r in topic.related if r in by_id
        ]
        related_bit = f", related={related}" if related else ""
        alias_bit = ""
        extra = [a for a in topic.aliases if a.lower() != topic.name.lower()]
        if extra:
            alias_bit = f", aliases={extra[:6]}"
        refs = topic.journal_refs[-4:]
        ref_bit = ""
        if refs:
            ref_bit = ", attached=[" + "; ".join(
                f"{r.heading}@{r.date}" for r in refs if r.heading
            ) + "]"
        lines.append(
            f"- {topic.name} [{topic.kind}] id={topic.id}"
            f"{parent_bit}{related_bit}{alias_bit}{ref_bit}"
        )
    return "\n".join(lines)


def _format_seeds(seeds: list[dict[str, str | int]]) -> str:
    if not seeds:
        return "(none)"
    lines = []
    for item in seeds:
        name = item.get("topic", "")
        days = item.get("days_seen", "?")
        last = item.get("last_seen", "")
        lines.append(
            f"- CANDIDATE (heuristic, not confirmed): {name} "
            f"(seen {days}d, last {last})"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# State store
# ---------------------------------------------------------------------------


class TopicFinderState:
    """JSON-backed per-day store for Topic Finder threads."""

    def __init__(self, state_dir: Path) -> None:
        self._dir = state_dir / "topic_finder"
        self._dir.mkdir(parents=True, exist_ok=True)

    def _path(self, day: date | None = None) -> Path:
        return self._dir / f"{(day or date.today()).isoformat()}.json"

    def load(self, day: date | None = None) -> DayState:
        path = self._path(day)
        if not path.exists():
            return DayState()
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as exc:
            logger.warning("Failed to load topic-finder state %s: %s", path, exc)
            return DayState()
        return DayState(
            conversations=[
                ConversationEntry.from_dict(c) for c in data.get("conversations", [])
            ],
            processed_source_hashes=list(data.get("processed_source_hashes", [])),
        )

    def save(self, state: DayState, day: date | None = None) -> None:
        path = self._path(day)
        payload = {
            "conversations": [c.to_dict() for c in state.conversations],
            "processed_source_hashes": state.processed_source_hashes,
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def recent_pending(
        self, *, lookback_days: int = 3
    ) -> list[tuple[date, ConversationEntry]]:
        """Unanswered interviews from today and the previous lookback days."""
        pending: list[tuple[date, ConversationEntry]] = []
        today = date.today()
        for offset in range(lookback_days + 1):
            day = today - timedelta(days=offset)
            state = self.load(day)
            for entry in state.awaiting_reply():
                pending.append((day, entry))
        return pending


def format_pending_summary(state_dir: Path) -> str:
    """Markdown snippet for context injection when a reply is outstanding."""
    store = TopicFinderState(state_dir)
    pending = store.recent_pending()
    if not pending:
        return ""
    lines = [
        "### Topic Finder (pending)",
        "_Reply under * Topic Finder in the dated daily journal to confirm "
        "classification. Do not restart these questions on a new day._",
        "",
    ]
    for day, entry in pending:
        when = "today" if day == date.today() else day.isoformat()
        lines.append(f"- Awaiting reply ({when}): {entry.topic}")
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Topic Finder
# ---------------------------------------------------------------------------


class TopicFinder:
    """Drives the inline classify / confirm loop over the daily note."""

    def __init__(
        self,
        *,
        engine: ConversationEngine,
        journal_dir: Path,
        state_dir: Path,
        conversation_section: str = "Topic Finder",
        map_section: str = "Topic Map",
        excluded_sections: list[str] | None = None,
        max_questions: int = 2,
        max_tokens: int = 1024,
    ) -> None:
        self._engine = engine
        self._journal_dir = journal_dir.expanduser().resolve()
        self._state_dir = state_dir
        self._conversation_section = conversation_section
        self._map_section = map_section
        excluded = set(excluded_sections or DEFAULT_EXCLUDED_SECTIONS)
        excluded.add(conversation_section)
        excluded.add(map_section)
        excluded.update(AGENT_MANAGED_JOURNAL_SECTIONS)
        self._excluded_sections = excluded
        self._max_questions = max_questions
        self._max_tokens = max_tokens
        self._store = TopicFinderState(state_dir)

    @property
    def conversation_section(self) -> str:
        return self._conversation_section

    @property
    def map_section(self) -> str:
        return self._map_section

    def _today_path(self) -> Path:
        return _today_journal_path(self._journal_dir)

    def _read_intake_chunks(self) -> list[tuple[str, str]]:
        """Return ``(chunk_text, hash)`` units from non-managed note sections."""
        path = self._today_path()
        if not path.is_file():
            return []
        try:
            raw = path.read_text(encoding="utf-8")
        except OSError:
            return []

        heading_re = re.compile(r"^\* (.+)$", re.MULTILINE)
        matches = list(heading_re.finditer(raw))
        bodies: list[str] = []
        for i, m in enumerate(matches):
            heading = m.group(1).strip()
            heading_name = re.sub(r"\s+:[\w:@]+:\s*$", "", heading).strip()
            if heading_name in self._excluded_sections:
                continue
            start = m.end()
            end = matches[i + 1].start() if i + 1 < len(matches) else len(raw)
            bodies.append(raw[start:end])

        chunks: list[tuple[str, str]] = []
        for body in bodies:
            for para in re.split(r"\n\s*\n", body):
                text = para.strip()
                if not text or text.startswith(":"):
                    continue
                if len(text) < 12:
                    continue
                chunks.append((text, _hash(text)))
        return chunks

    def _conversation_blocks(self) -> list[str]:
        body = read_section_body(self._today_path(), self._conversation_section)
        return _split_subblocks(body)

    def _consume_already_classified(
        self,
        state: DayState,
        taxonomy,
        today: str,
    ) -> bool:
        """Attach and skip chunks that already match exactly one confirmed topic.

        Returns True when the durable taxonomy gained a new journal_ref.
        """
        processed = set(state.processed_source_hashes)
        changed = False
        for text, digest in self._read_intake_chunks():
            if digest in processed:
                continue
            matches = taxonomy.matching_topics(text)
            if len(matches) != 1:
                continue
            topic = matches[0]
            heading = _heading_from_chunk(text) or topic.name
            taxonomy.add_journal_ref(topic, today, heading)
            if heading.lower() != topic.name.lower() and heading not in topic.aliases:
                topic.aliases = list(dict.fromkeys([*topic.aliases, heading]))
                topic.updated_at = datetime.now().isoformat(timespec="seconds")
            state.processed_source_hashes.append(digest)
            processed.add(digest)
            changed = True
            logger.info(
                "Topic Finder: attached continuing note to confirmed '%s' [%s]",
                topic.name,
                topic.kind,
            )
        return changed

    def _next_intake(
        self,
        state: DayState,
        heuristic_seeds: list[dict[str, str | int]],
        taxonomy,
    ) -> tuple[str, str] | None:
        """Return the next unprocessed unlabeled note chunk or unlabeled seed."""
        processed = set(state.processed_source_hashes)
        pending_labels = {
            entry.topic.strip().lower()
            for _, entry in self._store.recent_pending()
            if entry.topic.strip()
        }
        for text, digest in self._read_intake_chunks():
            if digest in processed:
                continue
            matches = taxonomy.matching_topics(text)
            if len(matches) == 1:
                state.processed_source_hashes.append(digest)
                processed.add(digest)
                continue
            heading = _heading_from_chunk(text).lower()
            if heading and heading in pending_labels:
                state.processed_source_hashes.append(digest)
                processed.add(digest)
                continue
            if any(label and label in text.lower() for label in pending_labels):
                state.processed_source_hashes.append(digest)
                processed.add(digest)
                continue
            return text, digest
        for item in unlabeled_heuristic_seeds(heuristic_seeds, taxonomy):
            name = str(item.get("topic", "")).strip()
            if not name:
                continue
            digest = _hash(f"seed:{name}")
            if digest in processed:
                continue
            if name.lower() in pending_labels:
                continue
            days = item.get("days_seen", "?")
            last = item.get("last_seen", "")
            text = (
                f"Heuristic candidate (not confirmed): '{name}' has appeared "
                f"on {days} distinct days (last {last}).  Ask whether this is "
                f"a real theme, what kind it is, and whether it is unrelated "
                f"to other same-day headings.  Prefer attaching to a confirmed "
                f"topic from the roster instead of duplicating it."
            )
            return text, digest
        return None

    def _phase_interview(
        self,
        state: DayState,
        heuristic_seeds: list[dict[str, str | int]],
    ) -> int:
        if state.awaiting_reply():
            return 0
        # One open interview across recent days — do not restart yesterday's
        # unanswered thread with a similar question today.
        if any(day != date.today() for day, _ in self._store.recent_pending()):
            return 0

        taxonomy = load_taxonomy(self._state_dir)
        nxt = self._next_intake(state, heuristic_seeds, taxonomy)
        if nxt is None:
            return 0
        notes, source_hash = nxt

        unlabeled = unlabeled_heuristic_seeds(heuristic_seeds, taxonomy)
        prompt = INTERVIEW_PROMPT.format(
            max_questions=self._max_questions,
            notes=notes[:4000],
            confirmed_roster=_format_roster(taxonomy),
            heuristic_seeds=_format_seeds(unlabeled),
        )
        try:
            raw = self._engine._raw_complete(prompt, max_tokens=self._max_tokens)
        except Exception as exc:
            logger.warning("Topic Finder interview failed: %s", exc)
            return 0

        parsed = self._parse_interview(raw)
        # Consume this intake item even if the model found nothing to ask,
        # so we do not loop on the same chunk.
        if source_hash not in state.processed_source_hashes:
            state.processed_source_hashes.append(source_hash)

        if not parsed:
            return 0
        topic, questions = parsed
        conv_id = uuid.uuid4().hex[:8]
        now = datetime.now().isoformat(timespec="seconds")
        entry = ConversationEntry(
            id=conv_id,
            source_hash=source_hash,
            topic=topic,
            status="awaiting_reply",
            questions=questions[: self._max_questions],
            created_at=now,
            updated_at=now,
        )
        state.conversations.append(entry)
        self._write_question_block(entry)
        return 1

    def _phase_resolution(self, state: DayState) -> int:
        blocks = self._conversation_blocks()
        by_id: dict[str, str] = {}
        for block in blocks:
            cid = _drawer_prop(block, "CONV_ID")
            if cid:
                by_id[cid] = block

        written = 0
        taxonomy = load_taxonomy(self._state_dir)
        today = date.today().isoformat()
        changed = False
        for entry in state.conversations:
            if entry.status != "awaiting_reply":
                continue
            block = by_id.get(entry.id, "")
            if not block:
                continue
            reply = _reply_text(block)
            if not reply:
                continue
            reply_h = _hash(reply)
            if reply_h == entry.reply_hash:
                continue
            entry.reply_hash = reply_h

            obj = self._resolve_reply(entry, reply, taxonomy)
            entry.confirmation = obj
            topic = None
            if obj and str(obj.get("action", "confirm")).lower() not in (
                "skip",
                "ignore",
                "none",
            ):
                topic = apply_confirmation(
                    taxonomy, obj, today=today, reply_text=reply
                )
                if topic is not None:
                    changed = True
                    entry.status = "confirmed"
                else:
                    entry.status = "skipped"
            else:
                entry.status = "skipped"
            entry.updated_at = datetime.now().isoformat(timespec="seconds")
            self._write_confirmation_block(entry, topic)
            written += 1

        if written:
            if changed:
                save_taxonomy(self._state_dir, taxonomy)
            self._upsert_topic_map(taxonomy, today)
        return written

    def _write_question_block(self, entry: ConversationEntry) -> None:
        lines = [
            f"** {_org_timestamp()} {entry.topic}",
            ":PROPERTIES:",
            f":CONV_ID: {entry.id}",
            ":END:",
        ]
        for i, q in enumerate(entry.questions, start=1):
            lines.append(f"Q{i}: {q}")
        lines.append("")
        lines.append(_REPLY_MARKER)
        lines.append("")
        append_to_today_journal(
            self._journal_dir, self._conversation_section, "\n".join(lines)
        )

    def _write_confirmation_block(
        self, entry: ConversationEntry, topic
    ) -> None:
        if topic is None:
            lines = [
                f"** {_org_timestamp()} Skipped (re: {entry.id})",
                ":PROPERTIES:",
                f":CONFIRMED_FOR: {entry.id}",
                ":END:",
                "No taxonomy change.",
                "",
            ]
        else:
            lines = [
                f"** {_org_timestamp()} Confirmed: {topic.name} [{topic.kind}] "
                f"(re: {entry.id})",
                ":PROPERTIES:",
                f":CONFIRMED_FOR: {entry.id}",
                f":TOPIC_ID: {topic.id}",
                f":KIND: {topic.kind}",
                ":END:",
            ]
            if topic.journal_refs:
                attached = ", ".join(
                    r.heading for r in topic.journal_refs[-5:] if r.heading
                )
                if attached:
                    lines.append(f"Attached: {attached}")
            lines.append("")
        append_to_today_journal(
            self._journal_dir, self._conversation_section, "\n".join(lines)
        )

    def _upsert_topic_map(self, taxonomy, today: str) -> None:
        body = format_topic_map_org(taxonomy, today)
        ok, msg = upsert_section_in_today_journal(
            self._journal_dir, self._map_section, body
        )
        if not ok:
            logger.warning("Topic Finder failed to upsert Topic Map: %s", msg)

    def _parse_interview(self, raw: str) -> tuple[str, list[str]] | None:
        for obj in _iter_json_objects(raw):
            topic = str(obj.get("topic", "")).strip()
            questions = [
                str(q).strip() for q in obj.get("questions", []) if str(q).strip()
            ]
            if topic and questions:
                return topic, questions
        return None

    def _resolve_reply(
        self, entry: ConversationEntry, reply: str, taxonomy
    ) -> dict[str, Any] | None:
        prompt = RESOLUTION_PROMPT.format(
            topic=entry.topic,
            questions="\n".join(
                f"Q{i}: {q}" for i, q in enumerate(entry.questions, 1)
            ),
            reply=reply[:4000],
            confirmed_roster=_format_roster(taxonomy),
        )
        try:
            raw = self._engine._raw_complete(prompt, max_tokens=self._max_tokens)
        except Exception as exc:
            logger.warning("Topic Finder resolution failed: %s", exc)
            return None
        objects = _iter_json_objects(raw)
        return objects[0] if objects else None

    def run_cycle(
        self,
        heuristic_seeds: list[dict[str, str | int]] | None = None,
    ) -> CycleResult:
        """Run resolution first, then at most one new interview."""
        _create_journal_file(self._today_path())
        state = self._store.load()
        result = CycleResult()
        seeds = list(heuristic_seeds or [])
        taxonomy = load_taxonomy(self._state_dir)
        today = date.today().isoformat()
        attached = False
        try:
            attached = self._consume_already_classified(state, taxonomy, today)
            if attached:
                save_taxonomy(self._state_dir, taxonomy)
            result.confirmations_written = self._phase_resolution(state)
            result.questions_asked = self._phase_interview(state, seeds)
        finally:
            self._store.save(state)

        # Always refresh today's Topic Map from the durable taxonomy so
        # confirmed themes from prior days appear in a new daily journal.
        taxonomy = load_taxonomy(self._state_dir)
        if taxonomy.confirmed():
            self._upsert_topic_map(taxonomy, today)

        result.awaiting_reply = len(state.awaiting_reply())
        if (
            not result.questions_asked
            and not result.confirmations_written
            and not attached
            and any(d != date.today() for d, _ in self._store.recent_pending())
        ):
            result.skipped_reason = (
                "waiting on a prior-day Topic Finder reply; "
                "not restarting classification"
            )
        return result

    def status_summary(self) -> str:
        """Return a human-readable status line for today's conversations."""
        state = self._store.load()
        taxonomy = load_taxonomy(self._state_dir)
        counts: dict[str, int] = {
            "awaiting_reply": 0,
            "confirmed": 0,
            "skipped": 0,
        }
        for c in state.conversations:
            counts[c.status] = counts.get(c.status, 0) + 1
        confirmed_n = len(taxonomy.confirmed())
        pending = self._store.recent_pending()
        pending_bit = ""
        if pending:
            bits = []
            for day, entry in pending:
                when = "today" if day == date.today() else day.isoformat()
                bits.append(f"{entry.topic} ({when})")
            pending_bit = " Pending: " + "; ".join(bits) + "."
        return (
            f"Topic Finder status ({date.today().isoformat()}): "
            f"{counts['awaiting_reply']} awaiting reply, "
            f"{counts['confirmed']} confirmed, "
            f"{counts['skipped']} skipped; "
            f"{confirmed_n} topic(s) in taxonomy.{pending_bit}"
        )


def build_topic_finder(config, engine: ConversationEngine) -> TopicFinder:
    """Construct a :class:`TopicFinder` from a ``JournalerConfig``."""
    return TopicFinder(
        engine=engine,
        journal_dir=config.journal_dir,
        state_dir=config.state_dir,
        conversation_section=getattr(
            config, "topic_finder_conversation_section", "Topic Finder"
        ),
        map_section=getattr(config, "topic_finder_map_section", "Topic Map"),
        excluded_sections=getattr(config, "topic_finder_excluded_sections", None),
        max_questions=getattr(config, "topic_finder_max_questions", 2),
        max_tokens=getattr(config, "topic_finder_max_tokens", 1024),
    )


def heuristic_seeds_from_context(journal_ctx: object | None) -> list[dict[str, str | int]]:
    """Pull silent recurring-topic seeds from a JournalContext snapshot."""
    if journal_ctx is None:
        return []
    snap = getattr(journal_ctx, "_snapshot", None)
    if snap is None:
        return []
    topics = getattr(snap, "recurring_topics", None) or []
    return list(topics)
