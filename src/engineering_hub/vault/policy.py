"""The vault's editing rules as code, shared by the Writer and ``vault check``.

The rules come from the vault's agent guide (``CLAUDE.md``):

- never change or remove an existing ``:ID:``; never create a duplicate ID
- don't touch protected paths (attachments, Hub runtime state, scratch)
- in journals, keep the human's words: every line they wrote must still be
  there, in order (wrapping a phrase in a link is fine, the visible text is
  compared); agents add content only under a clearly labeled heading
- keep a journal's top-level sections in their order
- don't add ``id:`` links to IDs that don't exist
- new nodes have an ``:ID:`` and a ``#+title``

:meth:`Policy.check_changes` judges a change set (before/after text per path)
against the vault as it will be afterwards, and reports only problems the
change introduces: a vault with old duplicate IDs still accepts unrelated
changes.  :meth:`Policy.check_vault` reports everything (for health checks).

Standard library only, so CI can run it from a plain checkout.
"""

from __future__ import annotations

import difflib
import re
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from fnmatch import fnmatch
from pathlib import PurePosixPath
from typing import Any

from engineering_hub.vault.index import OrgNote, VaultIndex, parse_org_text
from engineering_hub.vault.librarian import AGENT_HEADINGS, _fold

ERROR = "error"
WARNING = "warning"

# Paths agents must never change (glob patterns, vault-relative).
DEFAULT_PROTECTED: tuple[str, ...] = (
    "attachments/*",
    "engineering-hub/memory.db*",
    "engineering-hub/scratch/*",
    "engineering-hub/.journaler/*",
    "engineering-hub/code_projects.local.yaml",
)
# A journal's top-level sections, in the order they must stay in.
JOURNAL_SECTIONS: tuple[str, ...] = (
    "today's notes",
    "tasks",
    "thoughts",
    "overnight agent tasks",
)
# Headings under which agents may add journal text, besides AGENT_HEADINGS.
_AGENT_LABEL_RE = re.compile(r"\b(agent|agents|claude|journaler|librarian)\b", re.I)
_ID_LINK_RE = re.compile(r"\[\[id:([^\]\[]+)\](?:\[[^\]\[]*\])?\]")
_LINK_RE = re.compile(r"\[\[([^\[\]]+)\](?:\[([^\[\]]*)\])?\]")
_HEADING_RE = re.compile(r"^(\*+)\s+(.*?)\s*$")
_DRAWER_RE = re.compile(r"^:[A-Za-z_][\w-]*:")
_NODE_FILENAME_RE = re.compile(r"^\d{8,14}-[a-z0-9_]+(?:-[a-z0-9_]+)*\.org$")
_NODE_FOLDERS = ("projects", "references")


@dataclass
class Finding:
    rule: str
    severity: str  # error | warning
    path: str
    message: str
    line: int | None = None  # 1-based, in the "after" text when there is one

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def format(self) -> str:
        where = f"{self.path}:{self.line}" if self.line else self.path
        return f"{self.severity.upper():7} {where}  [{self.rule}] {self.message}"

    def github(self) -> str:
        """A GitHub Actions workflow command, so the finding shows on the PR diff."""
        kind = "error" if self.severity == ERROR else "warning"
        loc = f"file={self.path}" + (f",line={self.line}" if self.line else "")
        msg = self.message.replace("%", "%25").replace("\n", "%0A")
        return f"::{kind} {loc},title=vault {self.rule}::{msg}"


@dataclass
class Change:
    """One file's before and after text (None: did not exist / deleted)."""

    path: str
    before: str | None
    after: str | None


class PolicyViolation(Exception):
    def __init__(self, findings: list[Finding]) -> None:
        self.findings = findings
        errors = [f for f in findings if f.severity == ERROR]
        super().__init__("; ".join(f.format() for f in errors) or "policy violation")


@dataclass
class Policy:
    protected: tuple[str, ...] = DEFAULT_PROTECTED
    journal_sections: tuple[str, ...] = JOURNAL_SECTIONS
    agent_headings: frozenset[str] = field(default_factory=lambda: AGENT_HEADINGS)

    # ----------------------------------------------------------- helpers

    def is_protected(self, path: str) -> bool:
        return any(fnmatch(path, pat) or path == pat.rstrip("/*") for pat in self.protected)

    @staticmethod
    def is_journal(path: str) -> bool:
        return path.split("/", 1)[0] in ("journal", "journals", "dailies", "daily")

    def is_agent_heading(self, title: str) -> bool:
        return _fold(title) in self.agent_headings or bool(_AGENT_LABEL_RE.search(title))

    # ------------------------------------------------------ change sets

    def check_changes(self, changes: list[Change], after_index: VaultIndex) -> list[Finding]:
        """Problems introduced by *changes*, judged against the vault afterwards.

        *after_index* is the whole vault with the changes applied (the working
        tree, or a scratch copy for a proposed write).
        """
        findings: list[Finding] = []
        org = [c for c in changes if c.path.endswith(".org")]
        for c in changes:
            if self.is_protected(c.path):
                findings.append(
                    Finding("protected-path", ERROR, c.path, "agents must not change this path")
                )
        findings += self._check_ids(org, after_index)
        for c in org:
            if c.after is None:
                continue
            after_note = parse_org_text(c.after, c.path)
            before_note = parse_org_text(c.before, c.path) if c.before is not None else None
            findings += self._check_links(c, after_note, before_note, after_index)
            if self.is_journal(c.path):
                if c.before is not None:
                    findings += self._check_journal_text(c)
                    findings += self._check_journal_sections(c, after_note, before_note)
                findings += self._check_journal_heading_links(c, before_note)
            elif c.before is None:
                findings += self._check_new_node(c, after_note)
            else:
                findings += self._check_large_deletion(c)
        return findings

    def _check_ids(self, changes: list[Change], after_index: VaultIndex) -> list[Finding]:
        out: list[Finding] = []
        changed = {c.path for c in changes}
        # ID -> files, before and after, for the whole vault.
        before_ids: dict[str, set[str]] = defaultdict(set)
        after_ids: dict[str, set[str]] = defaultdict(set)
        for note in after_index.notes.values():
            for i in _note_ids(note):
                after_ids[i].add(note.path)
                if note.path not in changed:
                    before_ids[i].add(note.path)
        for c in changes:
            if c.before is not None:
                for i in _note_ids(parse_org_text(c.before, c.path)):
                    before_ids[i].add(c.path)

        for c in changes:
            before_note = parse_org_text(c.before, c.path) if c.before is not None else None
            after_note = parse_org_text(c.after, c.path) if c.after is not None else None
            mine_before = set(_note_ids(before_note)) if before_note else set()
            mine_after = set(_note_ids(after_note)) if after_note else set()
            for i in sorted(mine_before - mine_after):
                if not after_ids.get(i):
                    line = None
                    msg = f"ID {i} was removed; other notes and org-roam depend on it"
                    if c.after is None:
                        msg = f"deleting this note removes ID {i}"
                    out.append(Finding("id-removed", ERROR, c.path, msg, line))
            for i in sorted(mine_after):
                if len(after_ids[i]) > 1 and len(before_ids.get(i, ())) <= 1:
                    others = ", ".join(sorted(after_ids[i] - {c.path}))
                    out.append(
                        Finding(
                            "duplicate-id",
                            ERROR,
                            c.path,
                            f"ID {i} is also used by {others}",
                            _line_of(c.after, i),
                        )
                    )
        return out

    def _check_links(
        self,
        c: Change,
        after_note: OrgNote,
        before_note: OrgNote | None,
        after_index: VaultIndex,
    ) -> list[Finding]:
        out = []
        known_dead = set()
        if c.before is not None:
            known_dead = {m.group(1) for m in _ID_LINK_RE.finditer(c.before)}
        for i, line in enumerate(after_note.lines):
            for m in _ID_LINK_RE.finditer(line):
                target = m.group(1).strip()
                if target in after_index.ids or target in known_dead:
                    continue
                out.append(
                    Finding("dead-link", ERROR, c.path, f"link to unknown ID {target}", i + 1)
                )
        return out

    def _human_lines(self, text: str) -> list[tuple[int, str]]:
        """(line index, normalized text) of lines outside agent-labeled headings."""
        out = []
        stack: list[tuple[int, bool]] = []  # (level, is_agent)
        for i, raw in enumerate(text.splitlines()):
            m = _HEADING_RE.match(raw)
            if m:
                level = len(m.group(1))
                while stack and stack[-1][0] >= level:
                    stack.pop()
                parent_agent = any(a for _, a in stack)
                is_agent = parent_agent or self.is_agent_heading(_visible(m.group(2)))
                stack.append((level, is_agent))
                if is_agent:
                    continue
            elif any(a for _, a in stack):
                continue
            norm = _normalize(raw)
            if norm:
                out.append((i, norm))
        return out

    def _check_journal_text(self, c: Change) -> list[Finding]:
        """The human's lines must survive, in order; additions go under agent headings."""
        assert c.before is not None and c.after is not None
        before = self._human_lines(c.before)
        after = self._human_lines(c.after)
        out: list[Finding] = []
        sm = difflib.SequenceMatcher(
            a=[t for _, t in before], b=[t for _, t in after], autojunk=False
        )
        for op, a0, a1, b0, b1 in sm.get_opcodes():
            if op == "equal":
                continue
            # Inside a changed block, pair each old line with its most similar new
            # line: a close match is a rewording, the rest are removals/additions.
            pairs: dict[int, int] = {}
            free = set(range(b0, b1))
            for k in range(a0, a1):
                best, best_ratio = None, 0.6
                for m in sorted(free):
                    r = difflib.SequenceMatcher(a=before[k][1], b=after[m][1]).ratio()
                    if r > best_ratio:
                        best, best_ratio = m, r
                if best is not None:
                    pairs[k] = best
                    free.discard(best)
            for k in range(a0, a1):
                bi, btext = before[k]
                if k in pairs:
                    ai, atext = after[pairs[k]]
                    msg = f"the human's line was changed: {_clip(btext)!r} -> {_clip(atext)!r}"
                    line = ai + 1
                else:
                    msg = f"the human's line was removed or moved: {_clip(btext)!r}"
                    line = _nearest_after_line(after, b0)
                out.append(
                    Finding("journal-text", ERROR, c.path, f"{msg} (was line {bi + 1})", line)
                )
            for m in sorted(free):
                ai, atext = after[m]
                # Property drawers may be added (e.g. an :ID: so a heading can be linked).
                if _DRAWER_RE.match(atext):
                    continue
                out.append(
                    Finding(
                        "journal-addition",
                        ERROR,
                        c.path,
                        "agents add journal text only under a labeled heading "
                        f"(for example '** Agent summary'): {_clip(atext)!r}",
                        ai + 1,
                    )
                )
        return out

    def _check_journal_sections(
        self, c: Change, after_note: OrgNote, before_note: OrgNote | None
    ) -> list[Finding]:
        def order(note: OrgNote | None) -> list[str]:
            if note is None:
                return []
            tops = [_fold(h.title) for h in note.headings if h.level == 1]
            return [t for t in tops if t in self.journal_sections]

        before, after = order(before_note), order(after_note)
        if [t for t in after if t in before] != before:
            return [
                Finding(
                    "journal-sections",
                    ERROR,
                    c.path,
                    "top-level journal sections were removed or reordered "
                    f"(before: {', '.join(before)}; after: {', '.join(after)})",
                )
            ]
        return []

    def _check_journal_heading_links(
        self, c: Change, before_note: OrgNote | None
    ) -> list[Finding]:
        """Links inside journal headings break the topic finder (it reads them as text)."""
        assert c.after is not None
        before_lines = set(before_note.lines) if before_note else set()
        out = []
        for i, line in enumerate(c.after.splitlines()):
            if line.startswith("*") and _HEADING_RE.match(line) and _LINK_RE.search(line):
                if line not in before_lines:
                    out.append(
                        Finding(
                            "journal-heading-link",
                            WARNING,
                            c.path,
                            "link added inside a journal heading; link the text below it instead",
                            i + 1,
                        )
                    )
        return out

    def _check_new_node(self, c: Change, note: OrgNote) -> list[Finding]:
        out = []
        if not note.node_id:
            out.append(Finding("new-node", ERROR, c.path, "new note has no file-level :ID:", 1))
        if not note.title:
            out.append(Finding("new-node", ERROR, c.path, "new note has no #+title", 1))
        parts = PurePosixPath(c.path).parts
        if parts[0] in _NODE_FOLDERS and not _NODE_FILENAME_RE.match(parts[-1]):
            out.append(
                Finding(
                    "filename",
                    WARNING,
                    c.path,
                    "node files are named YYYYMMDD-snake_case_title.org",
                )
            )
        return out

    def _check_large_deletion(self, c: Change) -> list[Finding]:
        assert c.before is not None and c.after is not None
        b = [ln for ln in c.before.splitlines() if ln.strip()]
        a = set(c.after.splitlines())
        gone = sum(1 for ln in b if ln not in a)
        if len(b) >= 10 and gone / len(b) > 0.5:
            return [
                Finding(
                    "large-deletion",
                    WARNING,
                    c.path,
                    f"{gone} of {len(b)} lines removed or rewritten; check this was intended",
                )
            ]
        return []

    # ------------------------------------------------------------ vault

    def check_vault(self, index: VaultIndex) -> list[Finding]:
        """Every standing problem: duplicate IDs and dead id: links."""
        out: list[Finding] = []
        owners: dict[str, set[str]] = defaultdict(set)
        for note in index.notes.values():
            for i in _note_ids(note):
                owners[i].add(note.path)
        for i, paths in sorted(owners.items()):
            if len(paths) > 1:
                for p in sorted(paths):
                    out.append(
                        Finding(
                            "duplicate-id",
                            ERROR,
                            p,
                            f"ID {i} is also used by {', '.join(sorted(paths - {p}))}",
                        )
                    )
        for note in index.notes.values():
            for lk in note.links:
                if lk.kind == "id" and lk.status == "dead_id":
                    out.append(
                        Finding(
                            "dead-link", ERROR, note.path, f"link to unknown ID {lk.target}",
                            lk.line + 1,
                        )
                    )
        return out


# ------------------------------------------------------------------ helpers


def _note_ids(note: OrgNote | None) -> list[str]:
    if note is None:
        return []
    ids = [note.node_id] if note.node_id else []
    ids += [h.node_id for h in note.headings if h.node_id]
    return ids


def _visible(text: str) -> str:
    return _LINK_RE.sub(lambda m: m.group(2) or m.group(1), text)


def _normalize(line: str) -> str:
    """A line as the human reads it: links as their text, whitespace collapsed."""
    return " ".join(_visible(line).split())


def _clip(text: str, n: int = 80) -> str:
    return text if len(text) <= n else text[: n - 1] + "…"


def _line_of(text: str | None, needle: str) -> int | None:
    if text is None:
        return None
    for i, line in enumerate(text.splitlines()):
        if needle in line:
            return i + 1
    return None


def _nearest_after_line(after: list[tuple[int, str]], j: int) -> int | None:
    if not after:
        return None
    return after[min(j, len(after) - 1)][0] + 1


def has_errors(findings: list[Finding]) -> bool:
    return any(f.severity == ERROR for f in findings)
