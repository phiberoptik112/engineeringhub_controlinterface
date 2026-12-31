"""Assembles context for the weekly reviewer agent.

Besides the week's journals, agent work and outputs, the reviewer gets the
vault's Topic hubs, the Journaler's topic registry (``topics.yaml``) and the
previous review's Topic Ledger, so threads (technical, career or personal)
carry from one week to the next instead of being rediscovered each time.
"""

import logging
import re
from datetime import date, datetime, timedelta
from pathlib import Path

from engineering_hub.config.settings import Settings
from engineering_hub.memory import MemoryService
from engineering_hub.notes.weekly_reader import OrgJournalReader

logger = logging.getLogger(__name__)

# The section of a review that the next review reads back.
LEDGER_HEADING = "## Topic Ledger"
# Cap on previous-review text when it has no ledger (older reviews).
PREVIOUS_REVIEW_MAX_CHARS = 6000
_REVIEW_NAME = re.compile(r"^weekly-(\d{4})-W(\d{2})\.md$")


class WeeklyReviewBuilder:
    """Builds the context string for the weekly reviewer agent."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        from engineering_hub.vault.cloud_view import active_view, provider_is_local

        # None when the reviewer runs on this machine or local labels are off.
        self.view = None if provider_is_local(settings) else active_view(settings)

    def build_context(
        self,
        days: int = 7,
        focus: str | None = None,
        output_path: Path | None = None,
    ) -> str:
        """Assemble journal entries, agent work, output files, topic hubs,
        the topic registry and the previous review into one context string.

        *output_path* is where this review will be written; an older review at
        that same path is not treated as "previous".

        Returns the full context string ready to pass to AgentWorker.
        """
        journal_block = self._read_journal_entries(days)
        memory_block = self._read_agent_work(days)
        output_files_block = self._scan_output_files(days)
        hubs_block = self._read_topic_hubs()
        registry_block = self._read_topic_registry()
        previous_block = self._read_previous_review(
            output_path or self.default_output_path()
        )

        period_start = (date.today() - timedelta(days=days - 1)).isoformat()
        period_end = date.today().isoformat()

        parts = [
            f"Review period: {period_start} through {period_end} ({days} days)",
            "",
            "<journal_content>",
            journal_block,
            "</journal_content>",
            "",
            "<agent_work>",
            memory_block,
            "</agent_work>",
            "",
            "<output_files>",
            output_files_block,
            "</output_files>",
            "",
            "<topic_hubs>",
            hubs_block,
            "</topic_hubs>",
            "",
            "<topic_registry>",
            registry_block,
            "</topic_registry>",
            "",
            "<previous_review>",
            previous_block,
            "</previous_review>",
        ]
        if self.view is not None:
            parts += [
                "",
                "Private passages were withheld on the user's machine and appear as gaps. "
                "Do not guess at them or list them as missing entries.",
            ]
        if focus:
            parts += ["", f"USER FOCUS: {focus}"]

        return "\n".join(parts)

    def default_output_path(self) -> Path:
        iso_year, iso_week, _ = date.today().isocalendar()
        return (
            self.settings.output_dir
            / "reviews"
            / f"weekly-{iso_year}-W{iso_week:02d}.md"
        )

    def _read_topic_hubs(self) -> str:
        from engineering_hub.vault.topic_hubs import (
            format_topic_hubs_markdown,
            read_topic_hubs,
            vault_root_for,
        )

        try:
            hubs = read_topic_hubs(vault_root_for(self.settings.org_journal_dir))
        except Exception as exc:
            logger.warning(f"Could not read vault topic hubs: {exc}")
            return "(Could not read the vault's Topic hubs table.)"
        return format_topic_hubs_markdown(hubs)

    def _read_topic_registry(self) -> str:
        """Confirmed and proposed topics from the Journaler's ``topics.yaml``."""
        from engineering_hub.journaler.topic_taxonomy import load_taxonomy

        try:
            taxonomy = load_taxonomy(self.settings.journaler_state_dir)
        except Exception as exc:
            logger.warning(f"Could not read topic registry: {exc}")
            return "(Topic registry unavailable.)"

        live = [t for t in taxonomy.topics if t.status in ("confirmed", "proposed")]
        if self.view is not None:
            # Topic names can be personal by themselves; an unknown kind may be too.
            live = [t for t in live if t.kind and t.kind != "personal"]
        if not live:
            return "(No topics in the registry yet.)"

        by_id = taxonomy.by_id()
        lines: list[str] = []
        for topic in sorted(live, key=lambda t: (t.status != "confirmed", t.kind, t.name.lower())):
            bits = [f"[{topic.kind or 'unknown'}]", topic.status]
            parent = by_id.get(topic.parent or "")
            if parent:
                bits.append(f"parent: {parent.name}")
            if topic.aliases:
                bits.append("aliases: " + ", ".join(topic.aliases))
            dates = sorted(r.date for r in topic.journal_refs if r.date)
            if dates:
                bits.append(f"last seen {dates[-1]} ({len(dates)} refs)")
            lines.append(f"- **{topic.name}** " + "; ".join(bits))
        return "\n".join(lines)

    def _read_previous_review(self, current_path: Path) -> str:
        """The Topic Ledger of the most recent earlier weekly review.

        Falls back to the head of the review when it predates the ledger.
        """
        reviews_dir = self.settings.output_dir / "reviews"
        if not reviews_dir.is_dir():
            return "(No previous weekly review.)"

        current_key = self._review_key(current_path.name)
        candidates = []
        for path in reviews_dir.glob("weekly-*.md"):
            key = self._review_key(path.name)
            if key is None or path.resolve() == current_path.resolve():
                continue
            if current_key is not None and key >= current_key:
                continue
            candidates.append((key, path))
        if not candidates:
            return "(No previous weekly review.)"

        prev_key, path = max(candidates)
        age = self._weeks_between(prev_key, current_key)
        stale = (
            f" — {age} weeks ago; threads from it are not last week's"
            if age is not None and age > 2
            else ""
        )
        try:
            text = path.read_text(encoding="utf-8")
        except OSError as exc:
            logger.warning(f"Could not read previous review {path}: {exc}")
            return "(Previous weekly review unreadable.)"

        ledger = extract_ledger(text)
        if ledger:
            return f"Source: {path.name} (Topic Ledger){stale}\n\n{ledger}"
        head = text[:PREVIOUS_REVIEW_MAX_CHARS].rstrip()
        note = "" if len(text) <= PREVIOUS_REVIEW_MAX_CHARS else "\n\n[…truncated]"
        return (
            f"Source: {path.name} (no Topic Ledger; review text follows){stale}"
            f"\n\n{head}{note}"
        )

    @staticmethod
    def _weeks_between(
        earlier: tuple[int, int], later: tuple[int, int] | None
    ) -> int | None:
        if later is None:
            return None
        start = date.fromisocalendar(earlier[0], earlier[1], 1)
        end = date.fromisocalendar(later[0], later[1], 1)
        return (end - start).days // 7

    @staticmethod
    def _review_key(name: str) -> tuple[int, int] | None:
        m = _REVIEW_NAME.match(name)
        return (int(m.group(1)), int(m.group(2))) if m else None

    def _read_journal_entries(self, days: int) -> str:
        journal_dir = self.settings.org_journal_dir
        if not journal_dir.exists():
            return "(No journal directory found.)"

        reader = OrgJournalReader(journal_dir, view=self.view)
        entries = reader.collect_week(days=days)
        if not entries:
            return "(No journal entries found for this period.)"

        return reader.format_context(entries)

    def _read_agent_work(self, days: int) -> str:
        try:
            svc = MemoryService.from_workspace(
                workspace_dir=self.settings.workspace_dir,
                ollama_host=self.settings.ollama_host,
                ollama_model=self.settings.ollama_embed_model,
                enabled=self.settings.memory_enabled,
            )
            cutoff = (date.today() - timedelta(days=days)).isoformat()
            recent_rows = svc.browse_recent(limit=100)
            week_rows = [
                r for r in recent_rows
                if (r.get("created_at") or "") >= cutoff
                and r.get("source") in ("task_output", "agent_message")
            ]
            svc.db.close()

            if not week_rows:
                return "(No agent work entries found for this period.)"

            lines: list[str] = []
            for r in week_rows:
                day = (r.get("created_at") or "")[:10]
                agent = f"@{r['agent']}" if r.get("agent") else "agent"
                source_label = (
                    "Output" if r["source"] == "task_output" else "Message"
                )
                proj = (
                    f" · project {r['project_id']}"
                    if r.get("project_id") else ""
                )
                lines.append(f"**{source_label} · {agent}{proj} · {day}**")
                lines.append(r["content"][:600].strip())
                lines.append("")
            return "\n".join(lines).rstrip()

        except Exception as exc:
            logger.warning(f"Could not read memory: {exc}")
            return "(Memory service unavailable.)"

    def _scan_output_files(self, days: int) -> str:
        try:
            cutoff_ts = datetime.combine(
                date.today() - timedelta(days=days),
                datetime.min.time(),
            ).timestamp()
            output_dir = self.settings.output_dir
            if not output_dir.exists():
                return "(outputs/ directory not found.)"

            recent: list[str] = []
            for f in sorted(
                output_dir.rglob("*.md"),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            ):
                if f.stat().st_mtime >= cutoff_ts:
                    rel = f.relative_to(output_dir)
                    mtime = datetime.fromtimestamp(
                        f.stat().st_mtime
                    ).strftime("%Y-%m-%d %H:%M")
                    recent.append(f"- `outputs/{rel}` (modified {mtime})")

            return (
                "\n".join(recent)
                if recent
                else "(No output files modified during this period.)"
            )
        except Exception as exc:
            logger.warning(f"Could not scan outputs: {exc}")
            return "(Could not scan outputs directory.)"


def extract_ledger(review_text: str) -> str:
    """Return the ``## Topic Ledger`` section of a review (without its heading)."""
    lines = review_text.splitlines()
    try:
        start = next(i for i, ln in enumerate(lines) if ln.strip() == LEDGER_HEADING)
    except StopIteration:
        return ""
    body: list[str] = []
    for line in lines[start + 1 :]:
        if line.startswith("## "):
            break
        body.append(line)
    return "\n".join(body).strip()
