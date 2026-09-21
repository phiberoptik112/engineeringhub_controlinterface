"""Durable topic taxonomy for the Journaler Topic Finder.

Confirmed topics live in ``{state_dir}/topics.yaml`` and are the only themes
injected into live chat / briefing context.  Heuristic heading-frequency
clusters must never write ``parent`` or ``related`` here — those links are
set only from a user reply (or a later explicit edit).
"""

from __future__ import annotations

import logging
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)

TOPIC_KINDS = ("work", "project", "life", "personal", "meta")
TOPIC_STATUSES = ("proposed", "confirmed", "archived")

TAXONOMY_FILENAME = "topics.yaml"

# Agent-managed daily-journal headings that must never become heuristic seeds
# or Topic Finder / Task-Integrator intake.
AGENT_MANAGED_JOURNAL_SECTIONS = (
    "Agent Conversation",
    "Overnight Agent Tasks",
    "Completed Agent Tasks",
    "Pending Agent Tasks",
    "Timesheet",
    "Journaler Cross-References",
    "Morning Briefing",
    "Discussion Briefing",
    "Daily Summary",
    "Topic Hints",
    "Topic Finder",
    "Topic Map",
)


def slugify_topic_id(name: str) -> str:
    """Return a stable slug id from a display name."""
    slug = re.sub(r"[^a-z0-9]+", "-", name.strip().lower()).strip("-")
    return (slug[:60] or "topic")


def normalize_kind(kind: str) -> str:
    """Return a valid kind, or empty string if the value is unknown."""
    k = str(kind or "").strip().lower()
    return k if k in TOPIC_KINDS else ""


def _now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


@dataclass
class JournalRef:
    """A heading in a daily journal attached to a topic."""

    date: str
    heading: str

    def to_dict(self) -> dict[str, str]:
        return {"date": self.date, "heading": self.heading}

    @classmethod
    def from_dict(cls, data: dict) -> JournalRef:
        return cls(
            date=str(data.get("date", "")).strip(),
            heading=str(data.get("heading", "")).strip(),
        )


@dataclass
class Topic:
    """One user-confirmed (or proposed) theme in the durable taxonomy."""

    id: str
    name: str
    kind: str
    parent: str | None = None
    related: list[str] = field(default_factory=list)
    django_project_id: int | None = None
    aliases: list[str] = field(default_factory=list)
    journal_refs: list[JournalRef] = field(default_factory=list)
    status: str = "confirmed"
    updated_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["journal_refs"] = [r.to_dict() for r in self.journal_refs]
        return data

    @classmethod
    def from_dict(cls, data: dict) -> Topic:
        allowed = {f.name for f in cls.__dataclass_fields__.values()}
        kwargs = {k: v for k, v in data.items() if k in allowed}
        kwargs["id"] = str(data.get("id", "")).strip()
        kwargs["name"] = str(data.get("name", "")).strip()
        kwargs["kind"] = str(data.get("kind", "")).strip().lower()
        parent = data.get("parent")
        kwargs["parent"] = str(parent).strip() if parent else None
        kwargs["related"] = [str(x).strip() for x in data.get("related", []) if str(x).strip()]
        kwargs["aliases"] = [str(x).strip() for x in data.get("aliases", []) if str(x).strip()]
        kwargs["journal_refs"] = [
            JournalRef.from_dict(r) for r in data.get("journal_refs", []) if isinstance(r, dict)
        ]
        status = str(data.get("status", "confirmed")).strip().lower()
        kwargs["status"] = status if status in TOPIC_STATUSES else "confirmed"
        django_id = data.get("django_project_id")
        if django_id is None or django_id == "":
            kwargs["django_project_id"] = None
        else:
            try:
                kwargs["django_project_id"] = int(django_id)
            except (TypeError, ValueError):
                kwargs["django_project_id"] = None
        return cls(**kwargs)

    def labels(self) -> set[str]:
        """Lowercased names that count as this topic (id, name, aliases, headings)."""
        out = {self.id.lower(), self.name.lower()}
        out.update(a.lower() for a in self.aliases)
        out.update(r.heading.lower() for r in self.journal_refs if r.heading)
        return {x for x in out if x}


@dataclass
class TopicTaxonomy:
    """In-memory view of ``topics.yaml``."""

    topics: list[Topic] = field(default_factory=list)

    def by_id(self) -> dict[str, Topic]:
        return {t.id: t for t in self.topics if t.id}

    def confirmed(self) -> list[Topic]:
        return [t for t in self.topics if t.status == "confirmed"]

    def find_by_label(self, label: str) -> Topic | None:
        """Match a heading / name / id / alias, ignoring archived topics."""
        needle = label.strip().lower()
        if not needle:
            return None
        for topic in self.topics:
            if topic.status == "archived":
                continue
            if needle in topic.labels():
                return topic
        return None

    def is_labeled(self, label: str) -> bool:
        return self.find_by_label(label) is not None

    def matching_topics(self, text: str) -> list[Topic]:
        """Confirmed topics whose name, alias, or attached heading appears in *text*.

        Phrase match uses non-alphanumeric boundaries so ``Moving`` hits
        ``moving boxes`` but a slug like ``to`` cannot match inside ``today``.
        """
        hay = (text or "").lower()
        if not hay:
            return []
        hits: list[Topic] = []
        for topic in self.confirmed():
            labels = sorted(
                (label for label in topic.labels() if len(label) >= 3),
                key=len,
                reverse=True,
            )
            for label in labels:
                pattern = rf"(?<![a-z0-9]){re.escape(label)}(?![a-z0-9])"
                if re.search(pattern, hay):
                    hits.append(topic)
                    break
        return hits


    def upsert(self, topic: Topic) -> Topic:
        topic.updated_at = topic.updated_at or _now_iso()
        existing = self.by_id().get(topic.id)
        if existing is None:
            self.topics.append(topic)
            return topic
        idx = self.topics.index(existing)
        self.topics[idx] = topic
        return topic

    def add_journal_ref(self, topic: Topic, date_str: str, heading: str) -> None:
        heading = heading.strip()
        date_str = date_str.strip()
        if not heading or not date_str:
            return
        for ref in topic.journal_refs:
            if ref.date == date_str and ref.heading.lower() == heading.lower():
                return
        topic.journal_refs.append(JournalRef(date=date_str, heading=heading))
        topic.updated_at = _now_iso()


def taxonomy_path(state_dir: Path) -> Path:
    return state_dir / TAXONOMY_FILENAME


def load_taxonomy(state_dir: Path) -> TopicTaxonomy:
    """Load ``topics.yaml``; missing or corrupt files yield an empty taxonomy."""
    path = taxonomy_path(state_dir)
    if not path.is_file():
        return TopicTaxonomy()
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError) as exc:
        logger.warning("Failed to load topic taxonomy %s: %s", path, exc)
        return TopicTaxonomy()
    if not isinstance(raw, dict):
        return TopicTaxonomy()
    items = raw.get("topics", [])
    if not isinstance(items, list):
        return TopicTaxonomy()
    topics: list[Topic] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        topic = Topic.from_dict(item)
        if topic.id and topic.name:
            topics.append(topic)
    return TopicTaxonomy(topics=topics)


def save_taxonomy(state_dir: Path, taxonomy: TopicTaxonomy) -> None:
    path = taxonomy_path(state_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"topics": [t.to_dict() for t in taxonomy.topics]}
    path.write_text(
        yaml.safe_dump(payload, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )


def unlabeled_heuristic_seeds(
    recurring: list[dict[str, str | int]],
    taxonomy: TopicTaxonomy,
) -> list[dict[str, str | int]]:
    """Return heuristic clusters that are not yet confirmed in the taxonomy."""
    out: list[dict[str, str | int]] = []
    for item in recurring:
        name = str(item.get("topic", "")).strip()
        if not name:
            continue
        if taxonomy.is_labeled(name):
            continue
        out.append(item)
    return out


def format_confirmed_topics_markdown(taxonomy: TopicTaxonomy) -> str:
    """Markdown block for system-prompt / briefing injection."""
    confirmed = taxonomy.confirmed()
    if not confirmed:
        return ""
    by_id = taxonomy.by_id()
    lines = [
        "### Confirmed Topics",
        "_User-confirmed taxonomy. Do not infer relatedness from co-occurrence "
        "in the same daily journal. Respect each topic's kind; do not mix "
        "`life` themes into project status._",
        "",
    ]
    for topic in confirmed:
        parent = by_id.get(topic.parent or "")
        parent_label = parent.name if parent else "none"
        related_names: list[str] = []
        for rid in topic.related:
            rel = by_id.get(rid)
            related_names.append(rel.name if rel else rid)
        related_label = ", ".join(related_names) if related_names else "none"
        django = (
            f"; django:{topic.django_project_id}"
            if topic.kind == "project" and topic.django_project_id is not None
            else ""
        )
        lines.append(
            f"- **{topic.name}** [{topic.kind}] — parent: {parent_label}; "
            f"related: {related_label}{django}"
        )
    lines.append("")
    return "\n".join(lines)


def format_topic_map_org(taxonomy: TopicTaxonomy, today: str) -> str:
    """Org body for the daily ``* Topic Map`` upsert."""
    confirmed = taxonomy.confirmed()
    if not confirmed:
        return "_No confirmed topics yet. Reply under * Topic Finder to classify new headings._\n"
    by_id = taxonomy.by_id()
    lines: list[str] = []
    for topic in confirmed:
        lines.append(f"** {topic.name}  :{topic.kind}:")
        lines.append(":PROPERTIES:")
        lines.append(f":TOPIC_ID: {topic.id}")
        lines.append(f":KIND: {topic.kind}")
        if topic.parent:
            parent = by_id.get(topic.parent)
            lines.append(f":PARENT: {parent.name if parent else topic.parent}")
        if topic.related:
            related_names = [
                (by_id[r].name if r in by_id else r) for r in topic.related
            ]
            lines.append(f":RELATED: {', '.join(related_names)}")
        if topic.kind == "project" and topic.django_project_id is not None:
            lines.append(f":DJANGO_ID: {topic.django_project_id}")
        lines.append(":END:")
        today_refs = [r for r in topic.journal_refs if r.date == today]
        other_refs = [r for r in topic.journal_refs if r.date != today]
        if today_refs:
            for ref in today_refs:
                lines.append(f"- {ref.heading} (today)")
        for ref in other_refs[-5:]:
            lines.append(f"- {ref.heading} ({ref.date})")
        if not today_refs and not other_refs:
            lines.append("- (no headings attached)")
        elif not today_refs:
            lines.append("- (no new headings today)")
        lines.append("")
    return "\n".join(lines)


def confirmed_topic_query(taxonomy: TopicTaxonomy, *, limit: int = 5) -> str:
    """Join confirmed topic names for memory search."""
    names = [t.name for t in taxonomy.confirmed() if t.name]
    return " ".join(names[:limit]).strip()


def _reply_endorses(reply: str, *tokens: str) -> bool:
    hay = reply.lower()
    for token in tokens:
        t = (token or "").strip().lower()
        if t and t in hay:
            return True
    return False


def _resolve_existing(taxonomy: TopicTaxonomy, label: str) -> Topic | None:
    return taxonomy.find_by_label(label)


def apply_confirmation(
    taxonomy: TopicTaxonomy,
    obj: dict[str, Any],
    *,
    today: str,
    reply_text: str,
) -> Topic | None:
    """Upsert a topic from a resolution JSON object.

    ``parent`` and ``related`` are applied only when the user reply endorses
    the linked topic by name, id, or alias.  Co-occurrence is never enough.
    """
    action = str(obj.get("action", "confirm")).strip().lower()
    if action in ("skip", "ignore", "none"):
        return None

    name = str(obj.get("name", "")).strip()
    kind = normalize_kind(str(obj.get("kind", "")))
    if not name or not kind:
        return None

    requested_id = str(obj.get("id", "")).strip()
    existing = None
    if requested_id:
        existing = taxonomy.by_id().get(requested_id)
    if existing is None:
        existing = taxonomy.find_by_label(name)

    topic_id = (existing.id if existing else None) or requested_id or slugify_topic_id(name)
    collision = taxonomy.by_id().get(topic_id)
    if collision is not None and existing is None and collision.name.lower() != name.lower():
        topic_id = f"{slugify_topic_id(name)}-{kind}"

    aliases = [str(a).strip() for a in obj.get("aliases", []) if str(a).strip()]
    if existing:
        merged_aliases = list(dict.fromkeys([*existing.aliases, *aliases]))
        journal_refs = list(existing.journal_refs)
        related = list(existing.related)
        parent = existing.parent
        django_id = existing.django_project_id
        status = existing.status
    else:
        merged_aliases = aliases
        journal_refs = []
        related = []
        parent = None
        django_id = None
        status = "confirmed"

    topic = Topic(
        id=topic_id,
        name=name,
        kind=kind,
        parent=parent,
        related=related,
        django_project_id=django_id,
        aliases=merged_aliases,
        journal_refs=journal_refs,
        status="confirmed" if action in ("confirm", "recategorize", "update") else status,
        updated_at=_now_iso(),
    )

    if "parent" in obj:
        topic.parent = None
        parent_label = obj.get("parent")
        if parent_label:
            parent_topic = _resolve_existing(taxonomy, str(parent_label))
            if parent_topic is not None and parent_topic.id != topic.id:
                if _reply_endorses(
                    reply_text,
                    parent_topic.id,
                    parent_topic.name,
                    *parent_topic.aliases,
                    str(parent_label),
                ):
                    topic.parent = parent_topic.id

    if "related" in obj:
        related_out: list[str] = []
        for rel_label in obj.get("related") or []:
            rel_topic = _resolve_existing(taxonomy, str(rel_label))
            if rel_topic is None or rel_topic.id == topic.id:
                continue
            if _reply_endorses(
                reply_text,
                rel_topic.id,
                rel_topic.name,
                *rel_topic.aliases,
                str(rel_label),
            ):
                related_out.append(rel_topic.id)
        topic.related = list(dict.fromkeys(related_out))

    django_raw = obj.get("django_project_id")
    if topic.kind == "project" and django_raw not in (None, ""):
        try:
            topic.django_project_id = int(django_raw)
        except (TypeError, ValueError):
            pass
    elif topic.kind != "project":
        topic.django_project_id = None

    headings = [str(h).strip() for h in obj.get("headings", []) if str(h).strip()]
    for heading in headings:
        taxonomy.add_journal_ref(topic, today, heading)
        if heading.lower() != topic.name.lower() and heading not in topic.aliases:
            topic.aliases = list(dict.fromkeys([*topic.aliases, heading]))

    taxonomy.upsert(topic)
    return topic
