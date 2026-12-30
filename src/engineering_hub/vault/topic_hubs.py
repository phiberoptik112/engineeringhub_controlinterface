"""The vault's Topic hubs table: which journal names map to which home node.

The org-roam vault keeps a ``## Topic hubs`` table in its ``CLAUDE.md``::

    | Journal name | Node | ID | Kind |
    |---|---|---|---|
    | LVT | LVT_alert_system_consulting | `09c1...` | work |

Agents use it to file journal passages under a long-lived node instead of
leaving recurring threads scattered across daily entries.  ``Kind`` uses the
same vocabulary as the Journaler's ``topics.yaml`` (work / project / life /
personal / meta).  The column is optional so older tables still parse.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

HUBS_HEADING = "## Topic hubs"

_ID_LINE = re.compile(r"^\s*:ID:\s+(\S+)\s*$", re.MULTILINE)


@dataclass(frozen=True)
class TopicHub:
    """One row of the vault's Topic hubs table."""

    journal_names: tuple[str, ...]
    node: str
    node_id: str
    kind: str = ""

    def label(self) -> str:
        return self.journal_names[0] if self.journal_names else self.node


def vault_root_for(journal_dir: Path) -> Path:
    """The vault root: ``ENGINEERING_HUB_VAULT_ROOT`` or the journal dir's parent."""
    env = os.environ.get("ENGINEERING_HUB_VAULT_ROOT")
    if env:
        return Path(env).expanduser()
    return Path(journal_dir).expanduser().parent


def _split_outside_parens(text: str) -> list[str]:
    """Split on commas that are not inside parentheses."""
    parts: list[str] = []
    depth = 0
    current: list[str] = []
    for ch in text:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth = max(0, depth - 1)
        if ch == "," and depth == 0:
            parts.append("".join(current))
            current = []
            continue
        current.append(ch)
    parts.append("".join(current))
    return [p.strip() for p in parts if p.strip()]


def _cells(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


def parse_topic_hubs(markdown: str) -> list[TopicHub]:
    """Parse the first table under ``## Topic hubs`` in *markdown*."""
    lines = markdown.splitlines()
    try:
        start = next(i for i, ln in enumerate(lines) if ln.strip() == HUBS_HEADING)
    except StopIteration:
        return []

    header: list[str] | None = None
    hubs: list[TopicHub] = []
    for line in lines[start + 1 :]:
        stripped = line.strip()
        if stripped.startswith("## "):
            break
        if not stripped.startswith("|"):
            if header is not None:
                break  # table ended
            continue
        cells = _cells(stripped)
        if header is None:
            header = [c.lower() for c in cells]
            continue
        if all(set(c) <= set("-: ") for c in cells):
            continue  # separator row
        row = dict(zip(header, cells))
        node_id = row.get("id", "").strip("` ")
        node = row.get("node", "")
        if not node_id or not node:
            continue
        hubs.append(
            TopicHub(
                journal_names=tuple(_split_outside_parens(row.get("journal name", ""))),
                node=node,
                node_id=node_id,
                kind=row.get("kind", "").strip().lower(),
            )
        )
    return hubs


def read_topic_hubs(vault_root: Path, filename: str = "CLAUDE.md") -> list[TopicHub]:
    """Read the Topic hubs table from the vault; empty if the file is missing."""
    path = Path(vault_root) / filename
    try:
        return parse_topic_hubs(path.read_text(encoding="utf-8"))
    except OSError:
        return []


def format_topic_hubs_markdown(hubs: list[TopicHub]) -> str:
    """One line per hub, for an agent prompt."""
    if not hubs:
        return "(No Topic hubs table found in the vault.)"
    lines = []
    for hub in hubs:
        kind = f" [{hub.kind}]" if hub.kind else ""
        names = ", ".join(hub.journal_names) or hub.node
        lines.append(f"- **{hub.node}**{kind} id:{hub.node_id} — journal names: {names}")
    return "\n".join(lines)


def resolve_node_path(vault_root: Path, node_id: str) -> Path | None:
    """Find the file holding *node_id*: ``INDEX.md`` first, then a scan of ``*.org``.

    Only file-level nodes are useful here; a heading node resolves to its file.
    """
    root = Path(vault_root)
    index = root / "INDEX.md"
    try:
        for line in index.read_text(encoding="utf-8").splitlines():
            if line.startswith(f"| {node_id} |"):
                cells = _cells(line)
                if len(cells) >= 3 and cells[2]:
                    candidate = root / cells[2]
                    if candidate.is_file():
                        return candidate
                break
    except OSError:
        pass

    skip = {"attachments", ".git"}
    for path in root.rglob("*.org"):
        if skip.intersection(path.relative_to(root).parts):
            continue
        try:
            head = path.read_text(encoding="utf-8", errors="replace")[:2000]
        except OSError:
            continue
        if any(m.group(1) == node_id for m in _ID_LINE.finditer(head)):
            return path
    return None
