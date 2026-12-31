"""Reader for org-roam daily journal files used in weekly review aggregation."""

import re
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from engineering_hub.vault.cloud_view import CloudView


# Matches the top-level :PROPERTIES: ... :END: block at the start of a file
_PROPERTIES_BLOCK = re.compile(r"^:PROPERTIES:.*?:END:\s*\n", re.DOTALL)

# Matches #+keyword: value lines (org-mode file-level metadata)
_KEYWORD_LINE = re.compile(r"^\s*#\+[A-Za-z_]+:.*\n", re.MULTILINE)

# Matches a top-level org heading:  * Heading Text
_TOP_HEADING = re.compile(r"^\* (.+)$", re.MULTILINE)

# Matches a sub-heading (** or deeper):  ** Topic
_SUB_HEADING = re.compile(r"^(\*{2,})\s+(.+?)\s*$", re.MULTILINE)

# Property drawers under headings (e.g. a heading that is its own org-roam node)
_ANY_PROPERTIES_BLOCK = re.compile(r"^\s*:PROPERTIES:.*?^\s*:END:\s*\n?", re.DOTALL | re.MULTILINE)

# Section name for text written above the first top-level heading.  Daily
# entries often open with the day's most important reflection there.
PREAMBLE_SECTION = "Preamble (above first heading)"


@dataclass
class OrgDayEntry:
    """Parsed content of a single org-roam journal file."""

    date: date
    title: str
    sections: dict[str, str] = field(default_factory=dict)

    @property
    def weekday_name(self) -> str:
        return self.date.strftime("%A")

    def is_empty(self) -> bool:
        """True when every section is blank after stripping whitespace."""
        return all(not v.strip() for v in self.sections.values())


class OrgJournalReader:
    """Reads org-roam daily journal files from a directory for weekly review."""

    def __init__(self, journal_dir: Path, view: "CloudView | None" = None) -> None:
        self.journal_dir = journal_dir
        # Set when the text is going to a cloud model: only cleared passages stay.
        self.view = view

    def collect_week(self, days: int = 7) -> list[OrgDayEntry]:
        """Return parsed entries for the last *days* days (most recent last).

        Only files that actually exist are included; missing days are skipped.
        """
        today = date.today()
        entries: list[OrgDayEntry] = []

        for offset in range(days - 1, -1, -1):
            day = today - timedelta(days=offset)
            path = self.journal_dir / f"{day.isoformat()}.org"
            if path.exists():
                entry = self._parse_file(path, day)
                entries.append(entry)

        return entries

    def format_context(self, entries: list[OrgDayEntry]) -> str:
        """Render a list of OrgDayEntry objects as a structured context block.

        Returns a plain string (not XML-wrapped — caller wraps in <journal_content>).
        """
        if not entries:
            return "(No journal entries found for this period.)"

        lines: list[str] = []
        for entry in entries:
            lines.append(f"## {entry.date.isoformat()} {entry.weekday_name}")
            lines.append("")

            if not entry.sections:
                lines.append("*(no content)*")
                lines.append("")
                continue

            for heading, body in entry.sections.items():
                body_stripped = _ANY_PROPERTIES_BLOCK.sub("", body).strip()
                lines.append(f"### {heading}")
                if body_stripped:
                    lines.append(body_stripped)
                else:
                    lines.append("*(empty)*")
                lines.append("")

        return "\n".join(lines).rstrip()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _parse_file(self, path: Path, day: date) -> OrgDayEntry:
        """Parse a single .org journal file into an OrgDayEntry."""
        raw = path.read_text(encoding="utf-8")
        if self.view is not None:
            raw = self.view.text(path, self.journal_dir.parent, raw)

        # Strip :PROPERTIES: ... :END: block
        raw = _PROPERTIES_BLOCK.sub("", raw, count=1)

        # Strip #+keyword lines and extract title while we're at it
        title = f"Journal Entry {day.isoformat()}"
        for match in _KEYWORD_LINE.finditer(raw):
            line = match.group(0).strip()
            if line.lower().startswith("#+title:"):
                title = line.split(":", 1)[1].strip()
        raw = _KEYWORD_LINE.sub("", raw)

        sections = self._split_sections(raw)
        return OrgDayEntry(date=day, title=title, sections=sections)

    def _split_sections(self, text: str) -> dict[str, str]:
        """Split org text on top-level `* Heading` markers.

        Returns an ordered dict of {heading: body_text}.  Non-blank text above
        the first heading is kept as :data:`PREAMBLE_SECTION`.  Sub-headings
        (``**`` and deeper) become markdown ``####`` lines so topic boundaries
        inside a section survive.  Bodies keep one output line per input line:
        ``OrgTaskParser`` maps section lines back to file lines.
        """
        headings = list(_TOP_HEADING.finditer(text))

        sections: dict[str, str] = {}
        preamble = text[: headings[0].start()] if headings else text
        if preamble.strip():
            sections[PREAMBLE_SECTION] = self._render_body(preamble)

        for i, match in enumerate(headings):
            heading = match.group(1).strip()
            body_start = match.end()
            body_end = headings[i + 1].start() if i + 1 < len(headings) else len(text)
            sections[heading] = self._render_body(text[body_start:body_end])

        return sections

    @staticmethod
    def _render_body(body: str) -> str:
        """Turn ``** Topic`` into ``#### Topic`` (``*** Sub`` into ``##### Sub``)."""

        def _sub(m: re.Match[str]) -> str:
            depth = min(len(m.group(1)), 4)  # ** -> ####, *** -> #####, deeper capped
            return "#" * (depth + 2) + " " + m.group(2)

        return _SUB_HEADING.sub(_sub, body)
