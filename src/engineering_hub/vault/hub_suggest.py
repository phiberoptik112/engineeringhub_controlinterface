"""Hub suggestions: agent coworkers read a hub note and say what it is missing.

Once a week (or with ``vault suggest``) the hubs with new journal passages are
looked at, the busiest first:

1. **Context, no model.**  The hub note, its outline, the journal passages that
   name it (P1, P2, ...) and notes it could link to (N1, N2, ...).
2. **Proposals.**  Two or three personas each propose new sections, missing
   links, lines that look out of date, and ideas.
3. **Checks, no model.**  Each point taken from the notes must copy the words it
   rests on; points whose quote isn't in the passage are taken out.  A proposal is
   dropped when nothing is left, when its link target or phrase doesn't exist, or
   when it was made before.
4. **Second opinion.**  The others say whether they agree, and why not.

Nothing touches the note by itself.  Each hub gives one ``report`` in the review
queue, plus one item per new section nobody doubted.  Accepting a section adds
it under ``* Agent suggestions`` at the end of the hub, which agents never read
back as your words; move it to where it belongs to make it yours.

Privacy: hubs of kind ``personal`` are never looked at.  With local labels on,
only passages cleared for the cloud are used, *also when the model is local*:
agents should not bring up private threads on their own.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from itertools import zip_longest
from pathlib import Path
from typing import Any

from engineering_hub.director.queue import (
    KIND_NOTE_APPEND,
    KIND_REPORT,
    ReviewItem,
    ReviewQueue,
)
from engineering_hub.vault.discuss import (
    RULES,
    Job,
    Persona,
    _ago,
    _answer,
    _ask,
    _note_text,
    pick_personas,
    to_org,
)
from engineering_hub.vault.index import OrgNote, VaultIndex
from engineering_hub.vault.librarian import Library, Passage, Topic, _fold
from engineering_hub.vault.links import find_phrase
from engineering_hub.vault.review import CHARS_PER_TOKEN
from engineering_hub.vault.topic_hubs import TopicHub, read_topic_hubs
from engineering_hub.vault.writer import slugify

logger = logging.getLogger(__name__)

SOURCE = "vault.hub-suggest"
SECTION_HEADING = "Agent suggestions"  # also in librarian.AGENT_HEADINGS
STATE_FILENAME = "hub_suggestions.json"
DEFAULT_LIMIT = 1
DEFAULT_DAYS = 90
DEFAULT_MAX_CONTEXT_TOKENS = 12_000
DEFAULT_RESPONSE_TOKENS = 4_000
NAMED_PASSAGES = 12
MATCHED_PASSAGES = 6
LINK_TARGETS = 25
HUB_SHARE = 0.2  # of the prompt, for the text of a hub too long to show whole
PER_PERSON = 4

TYPES = {
    "section": "New sections",
    "link": "Missing links",
    "outdated": "Looks out of date",
    "idea": "Ideas beyond your notes",
}
_BLOCK_KEY_RE = re.compile(
    r"^\W*(TYPE|TITLE|WHERE|WHY|TEXT|Title|Where|Why|Text)\b\W*?:\W*?\s*(.*)$"
)
# The type on a line of its own, without its label.
_BARE_TYPE_RE = re.compile(r"^\W*(section|link|outdated|idea)\W*\n(?=\W*TITLE\b)", re.M | re.I)
_VERDICT_RE = re.compile(r"^\W*S(\d+)\W+(agree|doubt)\b\W*(.*)$", re.IGNORECASE)
# ``[P2 "the words"]``; the quote may hold brackets and quote marks of its own.
QUOTE_RE = re.compile(r"\[\s*(P\d+)\W{0,3}?\s*[\"“](.+?)[\"”]\s*\]", re.DOTALL)
_ITEM_RE = re.compile(r"^\s*(?:[-+*•]|\d+[.)])\s")
_TARGET_RE = re.compile(r"(?<!\w)N\d+(?!\w)")

Printer = Callable[[str], None]


# --------------------------------------------------------------------------- hubs


@dataclass
class Hub:
    """A hub note as the agents may see it, and what is new about it."""

    title: str
    names: list[str]
    note: OrgNote
    passages: list[Passage]  # journal passages that name it, newest first
    new: set[str]  # keys of the ones not looked at before
    called: re.Pattern[str] | None = None  # finds its names
    others: re.Pattern[str] | None = None  # finds the names of the other hubs
    other_paths: frozenset[str] = frozenset()

    def is_elsewhere(self, p: Passage) -> bool:
        """Does *p*, which only looks similar, belong to another hub?"""
        text = f"{p.note_title}\n{p.heading}\n{p.text}"
        if p in self.passages or (self.called and self.called.search(text)):
            return False
        return p.path in self.other_paths or bool(self.others and self.others.search(text))


class SuggestState:
    """Per hub: passages already looked at and suggestions already made."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.hubs: dict[str, dict[str, list[str]]] = {}
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            self.hubs = {k: dict(v) for k, v in data.get("hubs", {}).items()}
        except (OSError, ValueError, AttributeError, TypeError):
            pass

    def seen(self, node_id: str) -> set[str]:
        return set(self.hubs.get(node_id, {}).get("seen", []))

    def made(self, node_id: str) -> list[str]:
        return list(self.hubs.get(node_id, {}).get("made", []))

    def record(self, node_id: str, seen: set[str], made: list[str]) -> None:
        old = self.hubs.get(node_id, {})
        self.hubs[node_id] = {
            "seen": sorted(set(old.get("seen", [])) | seen),
            "made": list(dict.fromkeys([*old.get("made", []), *made])),
        }

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.name + ".tmp")
        text = json.dumps({"hubs": self.hubs}, indent=2, sort_keys=True)
        tmp.write_text(text + "\n", encoding="utf-8")
        tmp.replace(self.path)


def _passage_key(p: Passage) -> str:
    return hashlib.sha256(f"{p.path}\n{p.heading}\n{p.text}".encode()).hexdigest()[:16]


def cleared_index(full: VaultIndex, backend_factory: Any, hubs: list[TopicHub]) -> VaultIndex:
    """What the agents may see: cleared passages and no personal hubs, whichever model is used."""
    from engineering_hub.llm.profiles import guard_index
    from engineering_hub.vault import cloud_view

    guarded, _ = guard_index(full, backend_factory or object())
    view = cloud_view.active_view()
    seen = view.index(guarded) if view is not None else guarded
    personal = {
        full.ids[h.node_id][0] for h in hubs if h.kind == "personal" and h.node_id in full.ids
    }
    notes = {
        p: n for p, n in seen.notes.items()
        if p not in personal and "private" not in (t.lower() for t in n.tags)
    }
    return VaultIndex(seen.root, notes)


def name_pattern(names: list[str]) -> re.Pattern[str]:
    """Finds the names in a text, in any case, except one-word names like "Beacon".

    Those are ordinary words too: "a beacon on the roof" is not about the project.
    """
    plain = [re.escape(n) for n in names if re.fullmatch(r"[A-Z][a-z]+", n)]
    rest = [f"(?i:{re.escape(n)})" for n in names if not re.fullmatch(r"[A-Z][a-z]+", n)]
    return re.compile(r"(?<!\w)(?:" + "|".join([*rest, *plain]) + r")(?!\w)")


def find_hubs(index: VaultIndex, hubs: list[TopicHub], lib: Library, state: SuggestState,
              today: date, days: int = DEFAULT_DAYS) -> list[Hub]:
    """Hubs with journal passages that were not looked at yet, most new ones first."""
    names: dict[str, list[str]] = {}
    for h in hubs:  # one node can have several rows
        names.setdefault(h.node_id, []).extend([*h.journal_names, h.node])
    since = today - timedelta(days=days)
    journal = [
        p for p in lib.passages if p.kind == "journal" and p.day and since <= p.day <= today
    ]
    out: list[Hub] = []
    for node_id, called in names.items():
        owner = index.ids.get(node_id)
        if owner is None:
            continue
        note = index.notes[owner[0]]
        called = list(dict.fromkeys(n for n in [*called, *note.aliases] if n.strip()))
        rx, folded = name_pattern(called), {_fold(n) for n in called}
        found = [
            p for p in journal
            if rx.search(p.text) or rx.search(p.heading)
            or _fold(p.heading.rsplit(" › ", 1)[-1]) in folded  # a heading of just the name
        ]
        found.sort(key=lambda p: p.day or date.min, reverse=True)
        new = {_passage_key(p) for p in found} - state.seen(node_id)
        if new:
            # "resume" in someone else's passage says little, so lower-case words don't count.
            others = [n for k, v in names.items() if k != node_id for n in v
                      if n.strip() and not re.fullmatch(r"[a-z]+", n)]
            paths = {index.ids[k][0] for k in names if k != node_id and k in index.ids}
            out.append(Hub(note.display_title, called, note, found, new, rx,
                           name_pattern(others) if others else None, frozenset(paths)))
    out.sort(key=lambda h: (-len(h.new), h.title.lower()))
    return out


# --------------------------------------------------------------------------- context


@dataclass
class HubContext:
    text: str
    passages: dict[str, Passage]
    targets: dict[str, OrgNote]


def _link_targets(index: VaultIndex, hub: Hub, near: list[Passage]) -> dict[str, OrgNote]:
    """Notes the hub doesn't link to yet: those the passages come from, then the best known."""
    linked, _ = index.neighbours(hub.note.path)
    skip = {hub.note.path, *linked}
    usable = {
        p: n for p, n in index.notes.items()
        if n.node_id and p not in skip and n.kind not in ("journal", "agent")
    }
    order = [p.path for p in near if p.path in usable]
    order += sorted(usable, key=lambda p: (-len(index.in_links.get(p, ())), p))
    picked = list(dict.fromkeys(order))[:LINK_TARGETS]
    return {f"N{i}": usable[p] for i, p in enumerate(picked, 1)}


def _hub_view(hub: Hub, lib: Library, passages: list[Passage], room: int) -> str:
    """The hub's text, or for a long one the parts closest to *passages*.

    A model given pages of hub note quotes them back as news, and given only the
    first pages calls missing what comes later.
    """
    body = _note_text(hub.note)
    if len(body) <= room:
        return body
    parts = [p for p in lib.passages if p.path == hub.note.path]
    ranked: list[list[int]] = []  # per passage: the parts that share its words, best first
    for p in passages:
        query = lib.query_terms(Topic("part", p.heading, p.heading.rsplit(" › ", 1)[-1], p.text))
        scores = {h.pid: lib.bm25(h.pid, query)[0] for h in parts}
        ranked.append([i for i in sorted(scores, key=lambda i: -scores[i]) if scores[i] > 0])
    wanted = [i for row in zip_longest(*ranked) for i in row if i is not None]
    # Headings as they are in the note: any other label comes back as words to link.
    blocks = {p.pid: "\n".join([*(f"{'*' * n} {h}" for n, h in
                                  enumerate(p.heading.split(" › "), 1) if h), p.text])
              for p in parts}
    shown: set[int] = set()
    for pid in dict.fromkeys(wanted):  # every passage's best part before anyone's second
        if len(blocks[pid]) <= room:
            shown.add(pid)
            room -= len(blocks[pid]) + 2
    note = (f"(A long note: {len(shown)} of its {len(parts)} parts, those closest to the passages "
            "below. Don't call something missing because it isn't shown here.)")
    return "\n\n".join([note, *(blocks[p.pid] for p in parts if p.pid in shown)])


def build_context(index: VaultIndex, hub: Hub, lib: Library, made: list[str], today: date,
                  max_tokens: int) -> HubContext:
    budget = max_tokens * CHARS_PER_TOKEN
    # New passages first: they are why this hub is looked at now.
    named = sorted(hub.passages, key=lambda p: _passage_key(p) not in hub.new)[:NAMED_PASSAGES]
    topic = Topic("hub", hub.title, hub.title, _note_text(hub.note)[:2_000])
    hits = [h.passage for h in lib.search(topic, exclude_paths={hub.note.path},
                                          limit=MATCHED_PASSAGES)]
    # Left out, not replaced: the next best match is a weaker one.
    picked = {p.pid: p for p in [*named, *(p for p in hits if not hub.is_elsewhere(p))]}
    targets = _link_targets(index, hub, hits)

    outline = "\n".join(
        f"{'  ' * (h.level - 1)}- {h.title}" for h in hub.note.headings if h.title
    )[: int(budget * 0.1)]
    body = _hub_view(hub, lib, list(picked.values()), int(budget * HUB_SHARE))
    parts = [
        f"HUB NOTE ({hub.title}), also called {', '.join(hub.names)}",
        f"ITS OUTLINE:\n{outline or '(no headings)'}",
        f"ITS TEXT:\n{body}",
        "NOTES IT DOES NOT LINK TO:\n"
        + ("\n".join(f"[{k}] {n.display_title}" for k, n in targets.items()) or "(none)"),
    ]
    if made:
        parts.append("ALREADY SUGGESTED, don't repeat:\n" + "\n".join(f"- {m}" for m in made[-30:]))
    left = budget - sum(len(p) for p in parts)
    passages: dict[str, Passage] = {}
    listed: list[str] = []
    for p in picked.values():
        label = f"P{len(passages) + 1}"
        where = " › ".join(x for x in (p.note_title, p.heading) if x)
        block = f"[{label}] {where} ({_ago(p.day, today)})\n{p.text}"
        if len(block) > left:
            continue
        left -= len(block)
        passages[label] = p
        listed.append(block)
    parts.append("PASSAGES FROM OTHER NOTES:\n" + ("\n\n".join(listed) or "(none fit)"))
    return HubContext("\n\n".join(parts), passages, targets)


# --------------------------------------------------------------------------- the talk


_PROPOSE = f"""\
Read the hub note: the one place where this topic should build up over time.
Compare it with the passages from other notes, then propose what would help the
engineer develop the topic. There are four types:
- section: a part the hub lacks and the passages already have material for.
  TITLE is the heading. TEXT is a short first draft made from the passages, one
  "-" line per point.
- link: the hub talks about a note it doesn't link to. TITLE is that note's
  label, like N3. WHERE is the exact phrase in the hub to put the link on. The
  phrase must plainly be about that note's subject: never guess from a title.
- outdated: a line in the hub that a passage shows is no longer true. WHERE is
  the exact line or phrase from the hub. TEXT says what changed.
  Compare the dates: an older passage can't make a newer line out of date.
- idea: a direction, experiment or connection that isn't in the notes yet.
  TEXT describes it and its first small step.
Answer with one block per proposal and nothing else, an empty line between
blocks, each label on its own line:
TYPE: section
TITLE: <heading, label or short name>
WHERE: <exact words from the hub, for link and outdated>
WHY: <one or two sentences, citing passages like [P2]>
TEXT:
- <one point> [P2 "<the words it rests on>"]
At most {PER_PERSON}, the most useful first. Stay within your role. Copy WHERE word for
word. If nothing is worth changing, answer NOTHING.

In section and outdated, every line of TEXT must end with the words of the
passage it rests on, copied exactly, like this:
- The seal leaks at 200 Hz [P2 "leaks at 200 Hz"]
A plain [P2] is not enough there: a program compares the quotes with the passages
and deletes every line without a match. Don't shorten a quote with dots, and
leave out any point you can't back with a quote. What the hub says is not new.
"""

_SECOND = """\
Your coworkers proposed the changes below for the hub note. For each one that
isn't yours, say whether you agree. Doubt it when the passages don't support it,
the hub already covers it, it is technically wrong, or it isn't worth the
engineer's time. Answer with one line per proposal and nothing else:
S2: agree - <why, in one sentence>
S3: doubt - <what is wrong or missing, in one sentence>
"""


@dataclass
class Suggestion:
    type: str
    title: str
    why: str
    text: str = ""
    where: str = ""
    target: OrgNote | None = None
    by: Persona | None = None
    agree: list[tuple[str, str]] = field(default_factory=list)  # (who, why)
    doubt: list[tuple[str, str]] = field(default_factory=list)
    removed: int = 0  # points taken out because their quote was not in the notes

    @property
    def key(self) -> str:
        """What makes it the same suggestion next time."""
        return f"{self.type}: {self.title}" + (f" ({self.where})" if self.where else "")


def parse_proposals(raw: str) -> list[dict[str, str]]:
    blocks: list[dict[str, str]] = []
    label = ""
    raw = _BARE_TYPE_RE.sub(r"TYPE: \1\n", raw.replace("\r", ""))
    for line in raw.split("\n"):
        # TEXT is free text, so only a new TYPE ends it.
        if (m := _BLOCK_KEY_RE.match(line)) and (label != "TEXT" or m[1] == "TYPE"):
            label = m[1].upper()
            if label == "TYPE" or not blocks:
                blocks.append({})
            blocks[-1][label] = m[2].strip()
        elif label:
            blocks[-1][label] = f"{blocks[-1].get(label, '')}\n{line.rstrip()}"
    return [{k: v.strip() for k, v in b.items()} for b in blocks]


def _can_read(raw: str) -> bool:
    return bool(parse_proposals(raw) or re.search(r"\bnothing\b", raw, re.IGNORECASE))


def split_points(text: str) -> list[str]:
    """The points of a draft: one per list item or line, with what wraps onto later lines."""
    points: list[str] = []
    fresh = True
    for line in text.split("\n"):
        if not line.strip():
            fresh = True
        elif fresh or _ITEM_RE.match(line):
            points.append(line.rstrip())
            fresh = False
        else:
            points[-1] += " " + line.strip()
    return points


def _words(text: str) -> str:
    return " ".join(re.findall(r"[^\W_]+", text.lower()))


def find_quote(quote: str, label: str, passages: dict[str, str]) -> str | None:
    """The passage that has *quote* word for word: *label* if it does, else another one.

    Parts around "..." are looked up one by one.  Anything under three words is
    too short to show where a point comes from.
    """
    parts = [w for part in re.split(r"\.{3}|…", quote) if (w := _words(part))]
    if sum(len(p.split()) for p in parts) < 3:
        return None
    for name in dict.fromkeys([label, *passages]):
        have = f" {_words(passages.get(name, ''))} "
        if all(f" {p} " in have for p in parts):
            return name
    return None


def check_quotes(text: str, passages: dict[str, str]) -> tuple[str, int]:
    """*text* without the points no quote backs, and how many those were.

    Quotes become plain citations; one that sits in another passage than the
    model said gets that passage's label.
    """
    kept: list[str] = []
    removed = 0
    for point in split_points(text):
        found = [find_quote(m[2], m[1], passages) for m in QUOTE_RE.finditer(point)]
        if not found or None in found:
            removed += 1
            continue
        labels = iter(found)
        kept.append(QUOTE_RE.sub(lambda m: f"[{next(labels)}]", point))
    return "\n".join(kept), removed


def check_proposal(block: dict[str, str], hub: Hub, ctx: HubContext) -> Suggestion | str:
    """The proposal as a :class:`Suggestion`, or why it can't be used."""
    kind = re.sub(r"\W", "", block.get("TYPE", "")).lower()
    title = " ".join(to_org(block.get("TITLE", "")).replace("*", "").split()).strip("[]\"' ")
    where = " ".join(block.get("WHERE", "").split()).strip("\"'“”` ")
    why, text = block.get("WHY", ""), block.get("TEXT", "")
    if kind not in TYPES:
        return f"unknown type {kind or '(none)'}"
    if not title or not why:
        return "no title or no reason"
    if kind in ("section", "idea") and not text:
        return "no text"
    removed = 0
    passages = {k: p.text for k, p in ctx.passages.items()}
    if kind in ("section", "outdated"):
        text, removed = check_quotes(text, passages)
        if not text:
            return "no point has a quote that is in the notes"
    else:
        text = QUOTE_RE.sub(r"[\1]", text)
    found = Suggestion(kind, title, QUOTE_RE.sub(r"[\1]", why), text, removed=removed)
    if kind == "section" and _fold(title) in {_fold(h.title) for h in hub.note.headings}:
        return "the hub has that section"
    if kind in ("link", "outdated"):
        if not where or find_phrase(where, hub.note) is None:
            return "quotes words that are not in the hub"
        found.where = where
    if kind == "link":
        label = _TARGET_RE.search(title)
        target = ctx.targets.get(label[0]) if label else None
        if target is None:
            return "links to an unknown note"
        found.target, found.title = target, target.display_title
    return found


@dataclass
class Review:
    personas: list[Persona]
    suggestions: list[Suggestion]
    dropped: list[str]


def proposer_system(p: Persona) -> str:
    return (
        f"You are {p.name}, a coworker who helps an engineer keep their notes useful.\n\n"
        f"Your role: {p.role}\nYou look at: {'; '.join(p.focus)}\n\n{RULES}"
    )


def review_hub(hub: Hub, ctx: HubContext, personas: list[Persona], backend: Any,
               max_tokens: int, made: list[str], today: date) -> Review:
    """Proposals from each person, checked, then a second opinion from the others."""
    names = "; ".join(h.title for h in hub.note.headings[:15])
    job = Job(hub.title, f"What should be added to my note on this? It covers: {names}. "
              f"{_note_text(hub.note)[:800]}", hub.note, [])
    who = pick_personas(personas, job, backend, max_tokens)
    base = f"TODAY: {today:%Y-%m-%d %A}\n\n{ctx.text}"

    known = {_fold(m) for m in made}
    kept: list[Suggestion] = []
    dropped: list[str] = []
    for p in who:
        ask = f"{base}\n\n{_PROPOSE}"
        if kept:
            ask += "\nYOUR COWORKERS ALREADY PROPOSED, so propose other things:\n" + "\n".join(
                f"- {s.key}: {s.why}" for s in kept
            )
        got = _answer(backend, proposer_system(p), ask, max_tokens, _can_read)
        blocks = parse_proposals(got.text)
        if not got.readable:
            dropped.append(f"{p.short}: the answer could not be read{got.note}")
        elif got.cut_off:
            dropped.append(f"{p.short}: the answer ran out of room, the rest is missing")
        for block in blocks[:PER_PERSON]:
            s = check_proposal(block, hub, ctx)
            if isinstance(s, str):
                dropped.append(f"{p.short}: {s}")
                continue
            if _fold(s.key) in known:
                dropped.append(f"{p.short}: suggested before")
                continue
            known.add(_fold(s.key))
            s.by = p
            kept.append(s)

    for p in who:
        others = [(i, s) for i, s in enumerate(kept, 1) if s.by is not p]
        if not others:
            continue
        listed = "\n\n".join(
            f"S{i} ({s.by.short if s.by else '?'}) {s.type}: {s.title}\n"
            + (f"On: {s.where}\n" if s.where else "") + f"Why: {s.why}\n{s.text}".strip()
            for i, s in others
        )
        raw = _ask(backend, proposer_system(p),
                   f"{base}\n\n{_SECOND}\nPROPOSALS:\n{listed}", max_tokens)
        mine = dict(others)
        for line in raw.splitlines():
            if (m := _VERDICT_RE.match(line)) and (s := mine.pop(int(m[1]), None)):
                (s.agree if m[2].lower() == "agree" else s.doubt).append((p.short, m[3].strip()))
    return Review(who, kept, dropped)


# --------------------------------------------------------------------------- output


def _one_line(text: str, ctx: HubContext, cited: set[str] | None = None) -> str:
    return " ".join(to_org(text, ctx.passages, cited).split())


def _link(note: OrgNote) -> str:
    title = note.display_title.replace("[", "(").replace("]", ")")
    return f"[[id:{note.node_id}][{title}]]" if note.node_id else title


def _sources(cited: set[str], ctx: HubContext) -> list[str]:
    out = []
    for label in sorted(cited, key=lambda x: int(x[1:])):
        p = ctx.passages[label]
        title = " › ".join(x for x in (p.note_title, p.heading) if x)
        title = title.replace("[", "(").replace("]", ")")
        link = f"[[id:{p.node_id}][{title}]]" if p.node_id else title
        out.append(f"- {label}: {link}" + (f" ({p.day})" if p.day else ""))
    return out


def render_section(s: Suggestion, ctx: HubContext, now: datetime, model: str) -> str:
    """One new section as it goes under ``* Agent suggestions`` in the hub."""
    cited: set[str] = set()
    body = to_org(s.text, ctx.passages, cited)
    why = _one_line(s.why, ctx, cited)
    by = s.by.short if s.by else "an agent"
    return "\n".join([
        f"** {s.title}",
        f"[{now:%Y-%m-%d %a}] Suggested by {by} ({model or 'model'}). Move it to where it "
        "belongs to make it yours, or delete it.",
        "",
        f"Why: {why}",
        "",
        body,
        "",
        "Sources:",
        *_sources(cited, ctx),
    ])


def render_report(hub: Hub, review: Review, ctx: HubContext, now: datetime, model: str) -> str:
    people = " and ".join(p.short for p in review.personas)
    cited: set[str] = set()
    lines = [
        f"#+title: Hub suggestions: {hub.title}",
        f"#+created: [{now:%Y-%m-%d %a %H:%M}]",
        "",
        f"{people} read {_link(hub.note)} next to {len(ctx.passages)} passages from your other "
        f"notes ({model or 'model'}). These are opinions: check them before you use them.",
        "",
    ]
    for kind, heading in TYPES.items():
        group = [s for s in review.suggestions if s.type == kind]
        if not group:
            continue
        lines.append(f"* {heading}")
        for s in group:
            lines.append(f"** {s.title}")
            if s.where:
                lines.append(f"In the hub: \"{to_org(s.where)}\"")
            if s.target is not None:
                lines.append(f"Link to: {_link(s.target)}")
            lines.append(f"{s.by.short if s.by else 'Someone'}: {_one_line(s.why, ctx, cited)}")
            if s.text:
                lines += ["", to_org(s.text, ctx.passages, cited), ""]
            if s.removed:
                lines.append(f"- {s.removed} point(s) left out: no matching quote in your notes.")
            for verb, said in (("agrees", s.agree), ("has doubts", s.doubt)):
                lines += [f"- {name} {verb}: {_one_line(why, ctx, cited)}" for name, why in said]
        lines.append("")
    if cited:
        lines += ["* Sources", *_sources(cited, ctx), ""]
    if review.dropped:
        lines += [f"{len(review.dropped)} more left out by the checks: "
                  f"{'; '.join(review.dropped)}.", ""]
    return "\n".join(lines)


# --------------------------------------------------------------------------- run


@dataclass
class SuggestResult:
    items: list[ReviewItem] = field(default_factory=list)
    failed: int = 0


def run_suggest(
    roam_dir: Path,
    *,
    state_dir: Path,
    out_dir: Path,
    personas: list[Persona],
    backend_factory: Callable[[], Any] | None,
    model_label: str = "",
    hub: str = "",
    limit: int = DEFAULT_LIMIT,
    days: int = DEFAULT_DAYS,
    dry_run: bool = False,
    max_context_tokens: int = DEFAULT_MAX_CONTEXT_TOKENS,
    response_tokens: int = DEFAULT_RESPONSE_TOKENS,
    now: datetime | None = None,
    out: Printer = print,
) -> SuggestResult:
    """Look at the hubs with news; the caller puts ``items`` in the review queue.

    *hub* (a journal name or the node's title) picks one hub.
    """
    now = now or datetime.now()
    result = SuggestResult()
    root = Path(roam_dir).expanduser().resolve()
    full = VaultIndex.build(root)
    table = read_topic_hubs(root)
    index = cleared_index(full, backend_factory, table)
    state = SuggestState(Path(state_dir) / STATE_FILENAME)
    lib = Library(index)
    found = find_hubs(index, table, lib, state, now.date(), days)
    if hub:
        want = hub.strip().lower()
        found = [h for h in found if want in (n.lower() for n in [h.title, *h.names])]
    if not found:
        which = f" named {hub!r}" if hub else ""
        out(f"No hub{which} has new journal passages from the last {days} days.")
        return result
    waiting = {
        i.target for i in ReviewQueue.for_state_dir(state_dir).pending() if i.source == SOURCE
    }
    ready = []
    for h in found:
        if str(root / h.note.path) in waiting:
            out(f"{h.title}: waiting, earlier suggestions are still in the review queue")
        else:
            ready.append(h)
    if not personas:
        out("Error: no personas found")
        result.failed = 1
        return result

    for h in ready[:limit]:
        node_id = str(h.note.node_id)
        made = state.made(node_id)
        ctx = build_context(index, h, lib, made, now.date(), max_context_tokens)
        if dry_run:
            out(f"Would look at {h.title} ({model_label or 'configured model'}): "
                f"{len(h.new)} new passages, {len(ctx.passages)} in the prompt")
            continue
        if backend_factory is None:
            result.failed += 1
            out(f"{h.title}: not run, no model is available")
            continue
        try:
            review = review_hub(h, ctx, personas, backend_factory(), response_tokens, made,
                                now.date())
        except Exception as exc:  # backend errors vary by provider; tried again next run
            logger.debug("hub suggestions failed", exc_info=True)
            result.failed += 1
            out(f"{h.title}: failed, will try again next run: {exc}")
            continue
        state.record(node_id, h.new, [s.key for s in review.suggestions])
        state.save()
        if not review.suggestions:
            why = f" ({'; '.join(review.dropped)})" if review.dropped else ""
            out(f"{h.title}: nothing to suggest{why}")
            continue
        result.items += _queue_items(h, review, ctx, root, Path(out_dir), now, model_label)
        out(f"{h.title}: {len(review.suggestions)} suggestion(s) from "
            f"{', '.join(p.short for p in review.personas)}")
    if ready[limit:]:
        out(f"{len(ready[limit:])} more hub(s) left for the next run.")
    return result


def _queue_items(hub: Hub, review: Review, ctx: HubContext, root: Path, out_dir: Path,
                 now: datetime, model: str) -> list[ReviewItem]:
    report = render_report(hub, review, ctx, now, model)
    path = Path(out_dir).expanduser() / f"{now:%Y%m%d-%H%M%S}-{slugify(hub.title)}.org"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(report, encoding="utf-8")
    n = len(review.suggestions)
    items = [ReviewItem(
        kind=KIND_REPORT,
        source=SOURCE,
        title=f"Hub suggestions: {hub.title} ({n} from "
        f"{', '.join(p.short for p in review.personas)})",
        target=str(path),
        text=report,
    )]
    for s in review.suggestions:
        if s.type == "section" and not s.doubt:
            items.append(ReviewItem(
                kind=KIND_NOTE_APPEND,
                source=SOURCE,
                title=f"New section for {hub.title}: {s.title}",
                target=str(root / hub.note.path),
                heading=SECTION_HEADING,
                vault_root=str(root),
                text=render_section(s, ctx, now, model),
            ))
    return items
