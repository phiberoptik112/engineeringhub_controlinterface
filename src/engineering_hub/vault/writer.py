"""The one way agents change the vault: policy-checked, atomic writes.

:class:`VaultWriter` offers the edits agents need, and every one is judged by
:class:`~engineering_hub.vault.policy.Policy` against the vault as it would be
afterwards before anything touches disk:

- :meth:`~VaultWriter.create_node`  a new note from the vault's node template
- :meth:`~VaultWriter.append_under` text under a heading (created if missing)
- :meth:`~VaultWriter.add_link`     wrap an existing phrase in an ``id:`` link
- :meth:`~VaultWriter.write_text`   any other edit, still policy-checked

A violation raises :class:`~engineering_hub.vault.policy.PolicyViolation` and
nothing is written.  ``dry_run=True`` returns the diff without writing.

:class:`VaultChangeSet` does the same on a new git branch in a temporary
worktree, then commits (with an ``Agent:`` trailer), re-checks the whole
change set and optionally pushes and opens a pull request: the way to propose
changes rather than make them.  Standard library only (plus ``git``/``gh``).
"""

from __future__ import annotations

import difflib
import os
import re
import shutil
import subprocess
import tempfile
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from engineering_hub.vault.index import (
    DEFAULT_EXCLUDE_DIRS,
    VaultIndex,
    parse_org_text,
)
from engineering_hub.vault.policy import (
    Change,
    Finding,
    Policy,
    PolicyViolation,
    has_errors,
)

_FOLDER_CATEGORY = {"projects": "Project", "references": "Reference", "journal": "Journal"}
_LINK_RE = re.compile(r"\[\[[^\[\]]+\](?:\[[^\[\]]*\])?\]")
_HEADING_RE = re.compile(r"^(\*+)\s+(.*?)\s*$")
_SKIP_LINE_RE = re.compile(r"^\s*(?::[A-Za-z_][\w-]*:|#\+)")
_BLOCK_BEGIN_RE = re.compile(r"^\s*#\+begin_", re.I)
_BLOCK_END_RE = re.compile(r"^\s*#\+end_", re.I)


@dataclass
class WriteResult:
    path: str
    diff: str
    written: bool
    node_id: str | None = None
    findings: list[Finding] = field(default_factory=list)


def slugify(title: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_")
    return s[:60].rstrip("_") or "note"


def _fold(s: str) -> str:
    return " ".join(s.split()).lower()


class VaultWriter:
    """Policy-checked edits to the vault at *root*."""

    def __init__(
        self,
        root: Path,
        *,
        policy: Policy | None = None,
        actor: str = "agent",
        dry_run: bool = False,
        exclude_dirs: frozenset[str] | set[str] = DEFAULT_EXCLUDE_DIRS,
    ) -> None:
        self.root = Path(root).expanduser().resolve()
        self.policy = policy or Policy()
        self.actor = actor
        self.dry_run = dry_run
        self.exclude_dirs = frozenset(exclude_dirs)
        self.history: list[WriteResult] = []

    # --------------------------------------------------------------- core

    def _rel(self, path: str | Path) -> str:
        p = Path(path)
        if p.is_absolute():
            p = p.resolve().relative_to(self.root)
        rel = p.as_posix()
        if rel.startswith("../") or rel == "..":
            raise ValueError(f"{path} is outside the vault")
        return rel

    def read(self, path: str | Path) -> str | None:
        f = self.root / self._rel(path)
        return f.read_text(encoding="utf-8") if f.is_file() else None

    def write_text(self, path: str | Path, text: str, *, node_id: str | None = None) -> WriteResult:
        """Replace a file's text after the policy accepts the change."""
        rel = self._rel(path)
        before = self.read(rel)
        if text and not text.endswith("\n"):
            text += "\n"
        index = VaultIndex.build(self.root, exclude_dirs=self.exclude_dirs)
        notes = dict(index.notes)
        if rel.endswith(".org"):
            notes[rel] = parse_org_text(text, rel, self.root / rel)
        after_index = VaultIndex(index.root, notes)
        findings = self.policy.check_changes([Change(rel, before, text)], after_index)
        diff = "".join(
            difflib.unified_diff(
                (before or "").splitlines(keepends=True),
                text.splitlines(keepends=True),
                fromfile=f"a/{rel}" if before is not None else "/dev/null",
                tofile=f"b/{rel}",
            )
        )
        if has_errors(findings):
            raise PolicyViolation(findings)
        result = WriteResult(rel, diff, written=False, node_id=node_id, findings=findings)
        if not self.dry_run and text != before:
            target = self.root / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(dir=target.parent, prefix=".vault-writer-")
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    fh.write(text)
                os.replace(tmp, target)
            except BaseException:
                Path(tmp).unlink(missing_ok=True)
                raise
            result.written = True
        self.history.append(result)
        return result

    # ------------------------------------------------------------- create

    def create_node(
        self,
        title: str,
        body: str = "",
        *,
        folder: str = "references",
        category: str | None = None,
        tags: list[str] | tuple[str, ...] = (),
        aliases: list[str] | tuple[str, ...] = (),
        node_id: str | None = None,
        created: datetime | None = None,
        filename: str | None = None,
    ) -> WriteResult:
        """A new note from the vault's node template (``CLAUDE.md``)."""
        created = created or datetime.now()
        node_id = node_id or str(uuid.uuid4())
        folder = folder.strip("/")
        name = filename or f"{created:%Y%m%d}-{slugify(title)}.org"
        rel = f"{folder}/{name}" if folder else name
        if (self.root / rel).exists():
            raise FileExistsError(f"{rel} already exists")
        alias_txt = " ".join(f'"{a}"' if " " in a else a for a in aliases)
        lines = [":PROPERTIES:", f":ID:       {node_id}"]
        if alias_txt:
            lines.append(f":ROAM_ALIASES: {alias_txt}")
        lines += [
            ":END:",
            f"#+title: {title}",
            f"#+category: {category or _FOLDER_CATEGORY.get(folder.split('/')[0], 'Reference')}",
            f"#+created: [{created:%Y-%m-%d %a %H:%M}]",
        ]
        if tags:
            lines.append("#+filetags: :" + ":".join(t.strip(":") for t in tags) + ":")
        text = "\n".join(lines) + "\n\n" + body.strip("\n") + ("\n" if body.strip() else "")
        return self.write_text(rel, text, node_id=node_id)

    # ------------------------------------------------------------- append

    def append_under(
        self,
        path: str | Path,
        heading: str,
        text: str,
        *,
        parent: str | None = None,
    ) -> WriteResult:
        """Add *text* at the end of *heading*'s section, creating the heading if needed.

        A missing heading is created at the end of *parent*'s section (one level
        deeper) or, without a parent, as a top-level heading at the end of the
        file.  In journals, use an agent-labeled heading such as
        ``"Agent summary"``: the policy refuses agent text elsewhere.
        """
        rel = self._rel(path)
        before = self.read(rel)
        if before is None:
            raise FileNotFoundError(rel)
        lines = before.splitlines()
        body = [ln.rstrip() for ln in text.strip("\n").splitlines()]
        heads = _headings(lines)

        target = _find_heading(heads, heading)
        if target is not None:
            _, start, end = target
            insert_at = _last_content(lines, start, end) + 1
            new = lines[:insert_at] + body + lines[insert_at:]
        else:
            if parent is not None:
                p = _find_heading(heads, parent)
                if p is None:
                    raise LookupError(f"no heading {parent!r} in {rel}")
                level, pstart, pend = p
                insert_at = _last_content(lines, pstart, pend) + 1
                block = ["*" * (level + 1) + " " + heading, *body]
            else:
                insert_at = _last_content(lines, 0, len(lines)) + 1
                block = ["* " + heading, *body]
            new = lines[:insert_at] + block + lines[insert_at:]
        return self.write_text(rel, "\n".join(new) + "\n")

    # --------------------------------------------------------------- link

    def add_link(
        self,
        path: str | Path,
        phrase: str,
        target_id: str,
        *,
        line: int | None = None,
    ) -> WriteResult:
        """Wrap the first plain occurrence of *phrase* in ``[[id:target][phrase]]``.

        The matched text is kept as the description (case and all).  Headings,
        property drawers, keywords, blocks and existing links are skipped.
        *line* (1-based) restricts the search to one line.
        """
        rel = self._rel(path)
        before = self.read(rel)
        if before is None:
            raise FileNotFoundError(rel)
        index = VaultIndex.build(self.root, exclude_dirs=self.exclude_dirs)
        if target_id not in index.ids:
            raise LookupError(f"no node with ID {target_id}")
        pat = re.compile(r"(?<![\w/])" + re.escape(phrase).replace(r"\ ", r"\s+") + r"(?![\w/])",
                         re.IGNORECASE)
        lines = before.splitlines()
        in_block = False
        for i, ln in enumerate(lines):
            if _BLOCK_BEGIN_RE.match(ln):
                in_block = True
            if in_block:
                if _BLOCK_END_RE.match(ln):
                    in_block = False
                continue
            if line is not None and i != line - 1:
                continue
            if _HEADING_RE.match(ln) or _SKIP_LINE_RE.match(ln):
                continue
            taken = [m.span() for m in _LINK_RE.finditer(ln)]
            for m in pat.finditer(ln):
                if any(a <= m.start() < b for a, b in taken):
                    continue
                lines[i] = f"{ln[: m.start()]}[[id:{target_id}][{m.group(0)}]]{ln[m.end():]}"
                return self.write_text(rel, "\n".join(lines) + "\n")
        where = f" on line {line}" if line else ""
        raise LookupError(f"no unlinked {phrase!r}{where} in {rel}")


# ------------------------------------------------------------------ helpers


def _headings(lines: list[str]) -> list[tuple[int, str, int, int]]:
    """(level, title, start, end) for each heading; end is exclusive (subtree)."""
    found = [
        (len(m.group(1)), m.group(2), i)
        for i, ln in enumerate(lines)
        if (m := _HEADING_RE.match(ln))
    ]
    out = []
    for k, (level, title, start) in enumerate(found):
        end = next((s for lv, _, s in found[k + 1 :] if lv <= level), len(lines))
        out.append((level, title, start, end))
    return out


def _find_heading(
    heads: list[tuple[int, str, int, int]], title: str
) -> tuple[int, int, int] | None:
    want = _fold(title)
    for level, t, start, end in heads:
        plain = re.sub(r"\s+:[\w@#%:-]+:\s*$", "", t)  # trailing :tags:
        if _fold(plain) == want:
            return level, start, end
    return None


def _last_content(lines: list[str], start: int, end: int) -> int:
    """Index of the last non-blank line in [start, end) (start if none)."""
    for i in range(end - 1, start - 1, -1):
        if lines[i].strip():
            return i
    return start


# ---------------------------------------------------------------- change set


class GitError(RuntimeError):
    pass


def _git(cwd: Path, *args: str) -> str:
    proc = subprocess.run(["git", "-C", str(cwd), *args], capture_output=True, text=True)
    if proc.returncode != 0:
        raise GitError(f"git {' '.join(args)}: {proc.stderr.strip()}")
    return proc.stdout


@dataclass
class ChangeSetResult:
    branch: str
    commit: str | None = None
    files: list[str] = field(default_factory=list)
    findings: list[Finding] = field(default_factory=list)
    pushed: bool = False
    pr_url: str | None = None


class VaultChangeSet:
    """Make policy-checked edits on a new branch, commit, and optionally open a PR.

    ::

        with VaultChangeSet(root, "agent/link-pass", actor="librarian",
                            message="Add links to Dec 14-21") as w:
            w.add_link("journal/2026-12-16.org", "Sesame", SESAME_ID)
        print(cs.result.pr_url)

    The user's working tree is never touched: edits happen in a temporary git
    worktree.  If the block raises, or the final check finds an error, the
    branch is deleted and nothing is pushed.
    """

    def __init__(
        self,
        root: Path,
        branch: str,
        *,
        actor: str,
        message: str,
        base: str = "main",
        remote: str = "origin",
        push: bool = False,
        open_pr: bool = False,
        pr_body: str = "",
        policy: Policy | None = None,
    ) -> None:
        self.root = Path(root).expanduser().resolve()
        self.branch = branch
        self.actor = actor
        self.message = message
        self.base = base
        self.remote = remote
        self.push = push or open_pr
        self.open_pr = open_pr
        self.pr_body = pr_body
        self.policy = policy or Policy()
        self.result = ChangeSetResult(branch)
        self._tmp: Path | None = None

    def __enter__(self) -> VaultWriter:
        self._tmp = Path(tempfile.mkdtemp(prefix="vault-changeset-"))
        wt = self._tmp / "wt"
        _git(self.root, "worktree", "add", "-q", "-b", self.branch, str(wt), self.base)
        self.worktree = wt
        return VaultWriter(wt, policy=self.policy, actor=self.actor)

    def __exit__(self, exc_type, exc, tb) -> bool:
        assert self._tmp is not None
        wt = self.worktree
        ok = False
        try:
            if exc_type is None:
                ok = self._finish(wt)
        finally:
            subprocess.run(
                ["git", "-C", str(self.root), "worktree", "remove", "--force", str(wt)],
                capture_output=True,
            )
            shutil.rmtree(self._tmp, ignore_errors=True)
            if not ok:
                subprocess.run(
                    ["git", "-C", str(self.root), "branch", "-D", self.branch],
                    capture_output=True,
                )
        return False

    def _finish(self, wt: Path) -> bool:
        from engineering_hub.vault.check import changes_since

        _git(wt, "add", "-A")
        files = [f for f in _git(wt, "diff", "--cached", "--name-only").splitlines() if f]
        if not files:
            return False
        # The whole change set, judged together against the branch's final state.
        _, changes = changes_since(wt, self.base)
        findings = self.policy.check_changes(changes, VaultIndex.build(wt))
        self.result.findings = findings
        if has_errors(findings):
            raise PolicyViolation(findings)
        msg = f"{self.message}\n\nAgent: {self.actor}\n"
        _git(wt, "commit", "-q", "-m", msg)
        self.result.commit = _git(wt, "rev-parse", "HEAD").strip()
        self.result.files = files
        if self.push:
            _git(wt, "push", "-q", "-u", self.remote, self.branch)
            self.result.pushed = True
        if self.open_pr:
            body = (self.pr_body.strip() + "\n\n" if self.pr_body.strip() else "") + (
                f"Proposed by `{self.actor}` through the Engineering Hub vault writer; "
                "checked with `vault check`."
            )
            proc = subprocess.run(
                ["gh", "pr", "create", "--base", self.base, "--head", self.branch,
                 "--title", self.message.splitlines()[0], "--body", body],
                cwd=wt, capture_output=True, text=True,
            )
            if proc.returncode != 0:
                raise GitError(f"gh pr create: {proc.stderr.strip()}")
            self.result.pr_url = proc.stdout.strip().splitlines()[-1]
        return True
