"""Vault context for the career-coach agent.

``career-coach`` is a reasoning agent with no tool loop, so it can't search the
vault itself.  This module preloads what it needs: the head of each career hub
node (found through the vault's Topic hubs table) and recent journal passages
that talk about the job search, wherever in the entry they were written.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

from engineering_hub.notes.weekly_reader import OrgJournalReader
from engineering_hub.vault.cloud_view import CloudView
from engineering_hub.vault.topic_hubs import (
    TopicHub,
    read_topic_hubs,
    resolve_node_path,
    vault_root_for,
)

logger = logging.getLogger(__name__)

# Words that mark a passage as being about career or the job search.
CAREER_PATTERN = re.compile(
    r"\b(jobs?|career|resume|r[ée]sum[ée]|cv|interview\w*|recruiter\w*|hiring|"
    r"offer letter|job offer|cover letter|cold (?:email|outreach|call)|referral|"
    r"linkedin|applied|applying|rejected|rejection)\b",
    re.IGNORECASE,
)

_PROPERTIES = re.compile(r"^\s*:PROPERTIES:.*?^\s*:END:\s*\n?", re.DOTALL | re.MULTILINE)
_KEYWORDS = re.compile(r"^\s*#\+\w+:.*\n?", re.MULTILINE)

DEFAULT_LOOKBACK_DAYS = 21
HUB_MAX_CHARS = 5000
JOURNAL_MAX_CHARS = 5000


def career_hubs(hubs: list[TopicHub]) -> list[TopicHub]:
    """Hubs of kind ``life`` whose names say they are about career or jobs."""
    out = []
    for hub in hubs:
        if hub.kind and hub.kind != "life":
            continue
        names = " ".join((hub.node, *hub.journal_names))
        if CAREER_PATTERN.search(names.replace("_", " ")) or "jobsearch" in names.lower():
            out.append(hub)
    return out


def _hub_excerpt(
    path: Path, max_chars: int, view: CloudView | None = None, root: Path | None = None
) -> str:
    text = path.read_text(encoding="utf-8", errors="replace")
    if view is not None:
        text = view.text(path, root or path.parent, text)
    text = _KEYWORDS.sub("", _PROPERTIES.sub("", text)).strip()
    if len(text) > max_chars:
        text = text[:max_chars].rstrip() + "\n[…truncated; latest entries are at the top]"
    return text


def journal_career_passages(
    journal_dir: Path,
    days: int = DEFAULT_LOOKBACK_DAYS,
    max_chars: int = JOURNAL_MAX_CHARS,
    view: CloudView | None = None,
) -> list[str]:
    """Career paragraphs from the last *days* journals, newest first."""
    reader = OrgJournalReader(journal_dir, view=view)
    passages: list[str] = []
    used = 0
    for entry in reversed(reader.collect_week(days=days)):
        for heading, body in entry.sections.items():
            subheading = ""
            for para in re.split(r"\n\s*\n|\n(?=#{4,} )", body):
                para = para.strip()
                if para.startswith("####"):
                    first, _, rest = para.partition("\n")
                    subheading = first.lstrip("#").strip()
                    para = rest.strip()
                if not para or not CAREER_PATTERN.search(para):
                    continue
                where = f"{heading} / {subheading}" if subheading else heading
                item = f"- {entry.date.isoformat()} ({where}): {para}"
                if used + len(item) > max_chars:
                    return passages
                passages.append(item)
                used += len(item)
    return passages


def build_career_context(
    journal_dir: Path | None,
    days: int = DEFAULT_LOOKBACK_DAYS,
    view: CloudView | None = None,
) -> str:
    """Markdown block for the career-coach user message; empty if nothing found.

    *view* limits it to passages cleared for a cloud model.
    """
    if journal_dir is None:
        return ""
    journal_dir = Path(journal_dir).expanduser()
    vault_root = vault_root_for(journal_dir)

    parts: list[str] = []
    try:
        for hub in career_hubs(read_topic_hubs(vault_root)):
            path = resolve_node_path(vault_root, hub.node_id)
            if path is None:
                continue
            parts += [
                f"### Hub note: {hub.node} (`{path.relative_to(vault_root)}`)",
                "",
                _hub_excerpt(path, HUB_MAX_CHARS, view, vault_root),
                "",
            ]
    except Exception as exc:  # context is best-effort; never block the task
        logger.warning("Could not load career hub notes: %s", exc)

    try:
        if journal_dir.is_dir():
            passages = journal_career_passages(journal_dir, days=days, view=view)
            if passages:
                heading = f"### Journal mentions (last {days} days, newest first)"
                parts += [heading, "", *passages, ""]
    except Exception as exc:
        logger.warning("Could not scan journals for career context: %s", exc)

    if not parts:
        return ""
    return "\n".join(
        [
            "## Career context from the vault",
            "",
            "_Loaded automatically from the user's org-roam vault. Journal text is "
            "personal: use it to understand the situation, and don't quote it back "
            "at length._",
            "",
            *parts,
        ]
    ).rstrip()
