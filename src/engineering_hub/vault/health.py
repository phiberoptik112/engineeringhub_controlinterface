"""Vault health metrics computed from a :class:`VaultIndex`.

Read-only.  ``compute_health`` returns a plain dataclass that serialises to
JSON (for nightly snapshots and trend lines) and renders to Markdown for the
terminal or a weekly health note.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from engineering_hub.vault.index import VaultIndex

# len(text) // 3, matching journaler.context_manager.estimate_tokens
CHARS_PER_TOKEN = 3


@dataclass
class VaultHealth:
    """Snapshot of vault structure and link quality."""

    generated_at: str
    root: str
    notes: int
    notes_by_kind: dict[str, int]
    file_ids: int
    heading_ids: int
    duplicate_ids: list[dict[str, str]]
    duplicate_titles: dict[str, list[str]]
    link_kinds: dict[str, int]
    link_status: dict[str, int]
    edges: int
    edges_per_note: float
    orphans: int
    orphan_pct: float
    orphans_by_kind: dict[str, int]
    components: int
    largest_component: int
    hubs: list[dict[str, Any]]
    projects_without_inlinks: list[str]
    dead_id_links: list[dict[str, Any]]
    unresolved_roam_links: dict[str, int]
    absolute_file_links: int
    notes_without_id: list[str]
    notes_without_title: list[str]
    notes_without_tags_by_kind: dict[str, int]
    malformed_filetags: list[str]
    legacy_roam_tags: list[str]
    markdown_heading_lines: int
    large_notes: list[dict[str, Any]]
    unlinked_mentions: int
    unlinked_mentions_by_target: list[dict[str, Any]]
    journal_link_rate_by_month: dict[str, dict[str, int]]
    hubs_without_aliases: list[str]
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=False)


def compute_health(
    index: VaultIndex,
    *,
    large_note_tokens: int = 10_000,
    top_n: int = 10,
    include_mentions: bool = True,
) -> VaultHealth:
    """Compute health metrics for *index*."""
    notes = index.notes
    n = len(notes) or 1

    by_kind = Counter(note.kind for note in notes.values())
    orphans = [p for p in notes if index.degree(p) == 0]
    orphans_by_kind = Counter(notes[p].kind for p in orphans)

    comps = index.components()

    hubs = sorted(notes, key=lambda p: len(index.in_links.get(p, ())), reverse=True)
    hub_rows = [
        {
            "path": p,
            "title": notes[p].display_title,
            "in_links": len(index.in_links.get(p, ())),
            "out_links": len(index.out_links.get(p, ())),
            "aliases": list(notes[p].aliases),
        }
        for p in hubs[:top_n]
        if index.in_links.get(p)
    ]

    all_links = [link for note in notes.values() for link in note.links]
    link_kinds = Counter(link.kind for link in all_links)
    link_status = Counter(link.status for link in all_links)

    dead = [
        {"src": l.src, "line": l.line + 1, "target": l.target, "description": l.description}
        for l in all_links
        if l.status == "dead_id"
    ]
    unresolved = Counter(l.target for l in all_links if l.status == "unresolved_roam")

    dup_titles: dict[str, list[str]] = {}
    for key, paths in index.title_index.items():
        real = [p for p in paths if (notes[p].title or "").strip().lower() == key]
        if len(real) > 1:
            dup_titles[key] = real

    no_tags = Counter(note.kind for note in notes.values() if not note.tags)

    large = sorted(
        (
            {
                "path": p,
                "approx_tokens": len(note.text) // CHARS_PER_TOKEN,
                "headings": len(note.headings),
                "heading_ids": sum(1 for h in note.headings if h.node_id),
            }
            for p, note in notes.items()
            if len(note.text) // CHARS_PER_TOKEN >= large_note_tokens
        ),
        key=lambda r: -r["approx_tokens"],
    )

    mentions = index.unlinked_mentions() if include_mentions else []
    by_target = Counter(m.target for m in mentions)
    mention_rows = [
        {"target": t, "title": notes[t].display_title, "notes_mentioning": c}
        for t, c in by_target.most_common(top_n)
    ]

    month_rate: dict[str, dict[str, int]] = defaultdict(lambda: {"journals": 0, "linking": 0})
    for p, note in notes.items():
        d = note.journal_date
        if d is None:
            continue
        key = d.strftime("%Y-%m")
        month_rate[key]["journals"] += 1
        if index.out_links.get(p):
            month_rate[key]["linking"] += 1

    hubs_no_alias = [
        p
        for p in notes
        if notes[p].kind not in ("journal", "agent")
        and not notes[p].aliases
        and (len(index.in_links.get(p, ())) >= 3 or by_target.get(p, 0) >= 3)
    ]

    edges = len(index.edges)
    return VaultHealth(
        generated_at=datetime.now().isoformat(timespec="seconds"),
        root=str(index.root),
        notes=len(notes),
        notes_by_kind=dict(by_kind),
        file_ids=sum(1 for note in notes.values() if note.node_id),
        heading_ids=sum(1 for note in notes.values() for h in note.headings if h.node_id),
        duplicate_ids=[{"id": i, "path": a, "first_seen": b} for i, a, b in index.duplicate_ids],
        duplicate_titles=dup_titles,
        link_kinds=dict(link_kinds),
        link_status=dict(link_status),
        edges=edges,
        edges_per_note=round(edges / n, 3),
        orphans=len(orphans),
        orphan_pct=round(100.0 * len(orphans) / n, 1),
        orphans_by_kind=dict(orphans_by_kind),
        components=len(comps),
        largest_component=len(comps[0]) if comps else 0,
        hubs=hub_rows,
        projects_without_inlinks=sorted(
            p for p, note in notes.items() if note.kind == "project" and not index.in_links.get(p)
        ),
        dead_id_links=dead,
        unresolved_roam_links=dict(unresolved.most_common()),
        absolute_file_links=link_status.get("absolute_file", 0),
        notes_without_id=sorted(p for p, note in notes.items() if not note.node_id),
        notes_without_title=sorted(p for p, note in notes.items() if not note.title),
        notes_without_tags_by_kind=dict(no_tags),
        malformed_filetags=sorted(p for p, note in notes.items() if note.filetags_malformed),
        legacy_roam_tags=sorted(p for p, note in notes.items() if note.legacy_roam_tags),
        markdown_heading_lines=sum(note.markdown_heading_lines for note in notes.values()),
        large_notes=large,
        unlinked_mentions=len(mentions),
        unlinked_mentions_by_target=mention_rows,
        journal_link_rate_by_month=dict(sorted(month_rate.items())),
        hubs_without_aliases=sorted(hubs_no_alias),
    )


def save_snapshot(health: VaultHealth, snapshot_dir: Path) -> Path:
    """Write ``YYYY-MM-DD.json`` under *snapshot_dir* (overwrites same-day file)."""
    snapshot_dir = Path(snapshot_dir).expanduser()
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    path = snapshot_dir / f"{health.generated_at[:10]}.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(health.to_json() + "\n", encoding="utf-8")
    tmp.replace(path)
    return path


def _table(headers: list[str], rows: list[list[Any]]) -> list[str]:
    out = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return out


def render_health_markdown(h: VaultHealth, max_items: int = 10) -> str:
    """Human-readable report."""
    lines: list[str] = [f"# Vault health ({h.generated_at[:16].replace('T', ' ')})", ""]
    lines.append(
        f"{h.notes} notes, {h.edges} note-to-note links ({h.edges_per_note} per note), "
        f"{h.orphans} orphans ({h.orphan_pct}%), {h.components} components "
        f"(largest {h.largest_component})."
    )
    lines.append("")

    lines.append("## Notes by kind")
    lines += _table(
        ["Kind", "Notes", "Orphans", "Without tags"],
        [
            [k, c, h.orphans_by_kind.get(k, 0), h.notes_without_tags_by_kind.get(k, 0)]
            for k, c in sorted(h.notes_by_kind.items(), key=lambda kv: -kv[1])
        ],
    )
    lines.append("")

    lines.append("## Links")
    lines += _table(
        ["Kind", "Count"], [[k, c] for k, c in sorted(h.link_kinds.items(), key=lambda kv: -kv[1])]
    )
    lines.append("")
    statuses = sorted(h.link_status.items(), key=lambda kv: -kv[1])
    status_bits = ", ".join(f"{k}: {v}" for k, v in statuses)
    lines.append(f"Link status: {status_bits}.")
    lines.append("")

    if h.hubs:
        lines.append("## Hubs (most linked-to)")
        lines += _table(
            ["Note", "In", "Out", "Aliases"],
            [
                [r["title"], r["in_links"], r["out_links"], ", ".join(r["aliases"]) or "-"]
                for r in h.hubs
            ],
        )
        lines.append("")

    if h.unlinked_mentions_by_target:
        lines.append(f"## Unlinked mentions ({h.unlinked_mentions} note pairs)")
        lines += _table(
            ["Mentioned note", "Notes mentioning it without a link"],
            [[r["title"], r["notes_mentioning"]] for r in h.unlinked_mentions_by_target],
        )
        lines.append("")

    if h.journal_link_rate_by_month:
        lines.append("## Journal days with at least one note link")
        lines += _table(
            ["Month", "Journals", "Linking"],
            [[m, v["journals"], v["linking"]] for m, v in h.journal_link_rate_by_month.items()],
        )
        lines.append("")

    problems: list[str] = []

    def _list(label: str, items: list[Any]) -> None:
        if not items:
            return
        shown = ", ".join(str(i) for i in items[:max_items])
        more = f" (+{len(items) - max_items} more)" if len(items) > max_items else ""
        problems.append(f"- **{label} ({len(items)}):** {shown}{more}")

    _list("Duplicate IDs", [f"{d['path']} = {d['first_seen']}" for d in h.duplicate_ids])
    _list("Duplicate titles", [f"{t}: {', '.join(p)}" for t, p in h.duplicate_titles.items()])
    _list("Dead id links", [f"{d['src']}:{d['line']}" for d in h.dead_id_links])
    _list("Unresolved roam links", [f"{t} ({c})" for t, c in h.unresolved_roam_links.items()])
    _list("Notes without an ID", h.notes_without_id)
    _list("Notes without a title", h.notes_without_title)
    _list("Malformed filetags", h.malformed_filetags)
    _list("Legacy #+roam_tags", h.legacy_roam_tags)
    _list("Projects with no in-links", h.projects_without_inlinks)
    _list("Hubs without ROAM_ALIASES", h.hubs_without_aliases)
    _list(
        "Large notes (review by heading)",
        [f"{r['path']} (~{r['approx_tokens']} tokens)" for r in h.large_notes],
    )
    if h.absolute_file_links:
        problems.append(f"- **Absolute file: links:** {h.absolute_file_links}")
    if h.markdown_heading_lines:
        problems.append(
            f"- **Markdown-style heading lines:** {h.markdown_heading_lines} "
            "(Org treats `# ...` lines as comments)"
        )
    if problems:
        lines.append("## Issues")
        lines += problems
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"
