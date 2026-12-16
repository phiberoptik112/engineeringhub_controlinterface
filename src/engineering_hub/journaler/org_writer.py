"""Org-roam write utilities for the Journaler daemon.

Provides safe, format-aware functions for common write operations on org-roam
files.  All functions return ``(ok, message)`` so callers can display status
without raising.

Supported operations
--------------------
- ``append_to_heading``     — add body text under a named heading
- ``append_to_today_journal`` — append under a heading in today's daily journal
- ``upsert_section_in_today_journal`` — replace or create a heading section in today's journal
- ``read_section_body``     — read the body under a named heading
- ``assert_org_path_under_roam`` — verify a path is a writable ``.org`` under roam root
- ``add_todo_to_journal``   — insert a ``- [ ]`` item in today's daily journal
- ``mark_done_in_journal``  — flip a matching ``- [ ]`` to ``- [X]``
- ``create_org_node``       — create a new org-roam node with UUID and frontmatter
- ``find_org_by_title``     — locate files by ``#+title:`` (case-insensitive)

Format conventions produced
---------------------------
Node file::

    :PROPERTIES:
    :ID:       <uuid4>
    :END:
    #+title: My Note Title
    #+filetags: :engineering:project-42:
    #+created: [2026-04-02 Wed 08:30]

    * First heading

    Body text.

Daily journal items follow the Engineering Hub ``- [ ] @agent: description``
convention understood by the Orchestrator's task parser.
"""

from __future__ import annotations

import re
import uuid
from datetime import datetime
from pathlib import Path

# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

_HEADING_RE = re.compile(r"^(\*+)\s+", re.MULTILINE)
_TODO_ITEM_RE = re.compile(r"^(\s*[-*]\s+)\[ \]\s+(.+)$", re.MULTILINE)


def _org_timestamp(dt: datetime | None = None) -> str:
    """Return an inactive org timestamp string: ``[YYYY-MM-DD Day HH:MM]``."""
    if dt is None:
        dt = datetime.now()
    day_abbr = dt.strftime("%a")
    return dt.strftime(f"[%Y-%m-%d {day_abbr} %H:%M]")


def _org_active_timestamp(dt: datetime | None = None) -> str:
    """Return an active org timestamp string: ``<YYYY-MM-DD Day HH:MM>``."""
    if dt is None:
        dt = datetime.now()
    day_abbr = dt.strftime("%a")
    return dt.strftime(f"<%Y-%m-%d {day_abbr} %H:%M>")


def _today_journal_path(journal_dir: Path) -> Path:
    """Return the path for today's daily journal file."""
    today = datetime.now().strftime("%Y-%m-%d")
    return journal_dir / f"{today}.org"


def _create_journal_file(path: Path) -> bool:
    """Create a minimal daily journal file if it does not exist.

    Returns:
        True if the file was newly created, False if it already existed.
    """
    path = path.expanduser().resolve()
    if path.exists():
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    today = path.stem

    content = (
        f":PROPERTIES:\n"
        f":ID:       {uuid.uuid4()}\n"
        f":END:\n"
        f"#+title: {today}\n"
        f"#+filetags: :journal:\n"
        f"#+created: {_org_timestamp()}\n"
        f"\n"
        f"* Overnight Agent Tasks\n\n"
        f"* Notes\n\n"
    )
    path.write_text(content, encoding="utf-8")
    return True


def _single_line(text: str) -> str:
    """Collapse whitespace so generated org headings and entries stay valid."""
    return " ".join(text.split()).strip()


def _org_tag(text: str) -> str:
    """Return an org-safe tag derived from arbitrary text."""
    tag = re.sub(r"\W+", "_", text.lower()).strip("_")
    return tag[:60] or "unknown"


def _append_under_top_heading(raw: str, heading: str, entry: str) -> str:
    """Return org text with *entry* appended under ``* <heading>``."""
    heading_pattern = re.compile(
        r"^(\*+)\s+" + re.escape(heading) + r"\s*$", re.MULTILINE
    )
    match = heading_pattern.search(raw)
    if not match:
        return raw.rstrip("\n") + f"\n\n* {heading}\n{entry}\n"

    star_count = len(match.group(1))
    rest_start = match.end()
    next_heading = re.compile(r"^\*{1," + str(star_count) + r"}\s+", re.MULTILINE)
    next_match = next_heading.search(raw, rest_start)
    insert_end = next_match.start() if next_match else len(raw)
    return raw[:insert_end].rstrip("\n") + f"\n{entry}\n" + raw[insert_end:]


def _monthly_timesheet_slug(project_id: str | None, project_heading: str) -> str:
    """Return a stable filename slug for a monthly timesheet note."""
    if project_id:
        return f"project-{project_id}"
    return _org_tag(project_heading)


def _monthly_timesheet_path(
    journal_dir: Path,
    now: datetime,
    project_id: str | None,
    project_heading: str,
) -> Path:
    """Return the per-project monthly working note under ``timesheets/``."""
    return monthly_timesheet_path_for_month(
        journal_dir,
        now.strftime("%Y-%m"),
        project_id,
        project_heading,
    )


def monthly_timesheet_path_for_month(
    journal_dir: Path,
    month: str,
    project_id: str | None,
    project_heading: str,
) -> Path:
    """Return ``timesheets/YYYY-MM-<slug>.org`` for a project/month."""
    slug = _monthly_timesheet_slug(project_id, project_heading)
    timesheets_dir = journal_dir.expanduser().resolve().parent / "timesheets"
    return timesheets_dir / f"{month}-{slug}.org"


def _create_monthly_timesheet_file(
    path: Path,
    month: str,
    project_heading: str,
    project_id: str | None = None,
    now: datetime | None = None,
) -> bool:
    """Create a monthly timesheet working note if missing."""
    path = path.expanduser().resolve()
    if path.exists():
        return False

    path.parent.mkdir(parents=True, exist_ok=True)
    tags = ["timesheet", "monthly"]
    if project_id:
        tags.append(f"project_{project_id}")
    else:
        tags.append(f"project_{_org_tag(project_heading)}")
    tags_str = f":{':'.join(tags)}:"

    props = [
        ":PROPERTIES:",
        f":ID:       {uuid.uuid4()}",
        ":PURPOSE:  monthly-timesheet-working",
        f":MONTH:    {month}",
    ]
    if project_id:
        props.append(f":PROJECT_ID: {project_id}")
    props.extend([":END:"])

    content = (
        "\n".join(props)
        + f"\n#+title: {month} Timesheet — {project_heading}\n"
        + f"#+filetags: {tags_str}\n"
        + f"#+created: {_org_timestamp(now)}\n"
        + "\n"
        + "* Hours\n\n"
        + "* Notes\n\n"
        + "* Review\n\n"
    )
    path.write_text(content, encoding="utf-8")
    return True


def _append_to_timesheet_project(
    raw: str,
    project_heading: str,
    entry: str,
    heading_tags: list[str] | None = None,
) -> str:
    """Return journal text with *entry* appended under the project subheading."""
    timesheet_match = re.search(r"^(\*+)\s+Timesheet\s*$", raw, re.MULTILINE)
    tags = [tag for tag in (heading_tags or []) if tag]
    tags_suffix = f" :{':'.join(tags)}:" if tags else ""

    if not timesheet_match:
        return (
            raw.rstrip("\n")
            + f"\n\n* Timesheet\n** {project_heading}{tags_suffix}\n{entry}\n"
        )

    timesheet_level = len(timesheet_match.group(1))
    timesheet_body_start = timesheet_match.end()
    next_top = re.compile(r"^\*{1," + str(timesheet_level) + r"}\s+", re.MULTILINE)
    next_top_match = next_top.search(raw, timesheet_body_start)
    timesheet_end = next_top_match.start() if next_top_match else len(raw)

    section = raw[timesheet_body_start:timesheet_end]
    project_pattern = re.compile(
        r"^(\*{" + str(timesheet_level + 1) + r"})\s+"
        + re.escape(project_heading)
        + r"(?:\s+:[\w:]+:)?\s*$",
        re.MULTILINE,
    )
    project_match = project_pattern.search(section)

    if not project_match:
        insertion = f"\n** {project_heading}{tags_suffix}\n{entry}\n"
        return raw[:timesheet_end].rstrip("\n") + insertion + raw[timesheet_end:]

    project_level = len(project_match.group(1))
    project_body_start = timesheet_body_start + project_match.end()
    next_project = re.compile(r"^\*{1," + str(project_level) + r"}\s+", re.MULTILINE)
    next_project_match = next_project.search(raw, project_body_start)
    project_end = (
        min(next_project_match.start(), timesheet_end)
        if next_project_match
        else timesheet_end
    )

    return raw[:project_end].rstrip("\n") + f"\n{entry}\n" + raw[project_end:]


def _timesheet_reference_path(journal_dir: Path) -> Path:
    """Return the org-roam note used as the agent-searchable timesheet ledger."""
    return journal_dir.expanduser().resolve().parent / "timesheets" / "timesheet-reference.org"


def _create_timesheet_reference_file(path: Path, now: datetime | None = None) -> bool:
    """Create the shared org-roam timesheet reference note if missing."""
    path = path.expanduser().resolve()
    if path.exists():
        return False

    path.parent.mkdir(parents=True, exist_ok=True)
    content = (
        f":PROPERTIES:\n"
        f":ID:       {uuid.uuid4()}\n"
        f":PURPOSE:  agent-searchable-timesheet-reference\n"
        f":END:\n"
        f"#+title: Timesheet Reference\n"
        f"#+filetags: :timesheet:agent-context:worklog:\n"
        f"#+created: {_org_timestamp(now)}\n"
        f"\n"
        f"* Timesheet\n\n"
    )
    path.write_text(content, encoding="utf-8")
    return True


# ---------------------------------------------------------------------------
# Pure text transforms (shared with the director's review queue)
# ---------------------------------------------------------------------------


def _find_section(raw: str, heading: str) -> tuple[int, int] | None:
    """Return ``(body_start, body_end)`` for the first ``* <heading>``, or None."""
    heading_pattern = re.compile(
        r"^(\*+)\s+" + re.escape(heading) + r"\s*$", re.MULTILINE
    )
    match = heading_pattern.search(raw)
    if not match:
        return None
    star_count = len(match.group(1))
    rest_start = match.end()
    next_heading = re.compile(r"^\*{1," + str(star_count) + r"}\s+", re.MULTILINE)
    next_match = next_heading.search(raw, rest_start)
    return rest_start, (next_match.start() if next_match else len(raw))


def append_under_heading_text(
    raw: str,
    heading: str,
    text: str,
    create_heading_if_missing: bool = True,
) -> str | None:
    """Return *raw* with *text* appended at the end of ``* <heading>``'s section.

    Returns None when the heading is missing and ``create_heading_if_missing``
    is False.  Does no I/O; :func:`append_to_heading` is the file wrapper.
    """
    text_block = "\n" + text.strip() + "\n"
    span = _find_section(raw, heading)
    if span is not None:
        rest_start, insert_pos = span
        section = raw[rest_start:insert_pos].rstrip("\n")
        return raw[:rest_start] + section + text_block + raw[insert_pos:]
    if create_heading_if_missing:
        return raw.rstrip("\n") + f"\n\n* {heading}\n{text_block}"
    return None


def upsert_section_text(raw: str, heading: str, text: str) -> tuple[str, bool]:
    """Return ``(new_raw, existed)`` with ``* <heading>``'s body replaced by *text*.

    The heading is created at the end when missing.  Does no I/O;
    :func:`upsert_section_in_heading` is the file wrapper.
    """
    text_block = "\n" + text.strip() + "\n"
    span = _find_section(raw, heading)
    if span is not None:
        rest_start, insert_end = span
        return raw[:rest_start] + text_block + raw[insert_end:], True
    return raw.rstrip("\n") + f"\n\n* {heading}\n{text_block}", False


def ensure_journal_file(path: Path) -> bool:
    """Create a minimal daily journal file at *path* if missing (True if created)."""
    return _create_journal_file(path)


def today_journal_path(journal_dir: Path) -> Path:
    """Return today's ``YYYY-MM-DD.org`` path under *journal_dir* (resolved)."""
    return _today_journal_path(journal_dir.expanduser().resolve())


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def assert_org_path_under_roam(
    path: Path,
    org_roam_dir: Path,
) -> tuple[bool, Path | str]:
    """Verify *path* is an existing ``.org`` file under *org_roam_dir*.

    Both paths are expanded and resolved. Used by journaler ``/open`` so
    edits cannot escape the roam tree.

    Returns:
        ``(True, resolved_path)`` on success, or ``(False, error_message)``.
    """
    roam_root = org_roam_dir.expanduser().resolve()
    candidate = path.expanduser().resolve()
    if not candidate.exists():
        return False, f"File not found: {candidate}"
    if not candidate.is_file():
        return False, f"Not a file: {candidate}"
    if candidate.suffix.lower() != ".org":
        return False, f"Not an org file: {candidate.name}"
    try:
        if not candidate.is_relative_to(roam_root):
            return False, f"Path must be under org-roam root {roam_root}"
    except ValueError:
        return False, f"Path must be under org-roam root {roam_root}"
    return True, candidate


def append_to_heading(
    path: Path,
    heading: str,
    text: str,
    create_heading_if_missing: bool = True,
) -> tuple[bool, str]:
    """Append ``text`` under a named heading in an existing org file.

    Searches for the first ``* <heading>`` (any depth, case-sensitive) and
    appends ``text`` immediately before the next same-or-higher heading, or
    at the end of the section.  If the heading is not found and
    ``create_heading_if_missing`` is True, appends a new top-level heading.

    Args:
        path: Path to the ``.org`` file to modify.
        heading: Heading title text (without leading ``*`` stars).
        text: Content to append.  Leading/trailing whitespace is stripped;
            a single blank line is inserted before the text.
        create_heading_if_missing: Whether to add the heading if absent.

    Returns:
        ``(ok, message)``
    """
    path = path.expanduser().resolve()
    if not path.exists():
        return False, f"File not found: {path}"
    if not path.is_file():
        return False, f"Not a file: {path}"

    try:
        raw = path.read_text(encoding="utf-8")
    except OSError as exc:
        return False, f"Could not read {path.name}: {exc}"

    new_raw = append_under_heading_text(
        raw, heading, text, create_heading_if_missing=create_heading_if_missing
    )
    if new_raw is None:
        return False, f"Heading '* {heading}' not found in {path.name}"

    try:
        path.write_text(new_raw, encoding="utf-8")
    except OSError as exc:
        return False, f"Could not write {path.name}: {exc}"

    return True, f"Appended to '* {heading}' in {path.name}"


def add_todo_to_journal(
    journal_dir: Path,
    description: str,
    section_heading: str = "Overnight Agent Tasks",
) -> tuple[bool, str]:
    """Add a ``- [ ] <description>`` item to today's daily journal.

    The item is appended under ``section_heading``.  The journal file is
    created with minimal frontmatter if it does not yet exist.

    Args:
        journal_dir: Directory containing ``YYYY-MM-DD.org`` daily files.
        description: Task description text.
        section_heading: Heading under which to insert the item.

    Returns:
        ``(ok, message)``
    """
    journal_dir = journal_dir.expanduser().resolve()
    today_path = _today_journal_path(journal_dir)
    _create_journal_file(today_path)

    item_text = f"- [ ] {description.strip()}"
    ok, msg = append_to_heading(
        today_path,
        section_heading,
        item_text,
        create_heading_if_missing=True,
    )
    if ok:
        return True, f"Added task to {today_path.name} under '* {section_heading}'"
    return ok, msg


def upsert_section_in_heading(
    path: Path,
    heading: str,
    text: str,
) -> tuple[bool, str]:
    """Replace the body under ``* <heading>`` or create the section if absent.

    Unlike :func:`append_to_heading`, an existing section body is fully replaced
    rather than appended to.  Used for idempotent writes such as daily briefings.

    Returns:
        ``(ok, message)``
    """
    path = path.expanduser().resolve()
    if not path.exists():
        return False, f"File not found: {path}"
    if not path.is_file():
        return False, f"Not a file: {path}"

    try:
        raw = path.read_text(encoding="utf-8")
    except OSError as exc:
        return False, f"Could not read {path.name}: {exc}"

    new_raw, existed = upsert_section_text(raw, heading, text)
    if existed:
        message = f"Updated '* {heading}' in {path.name}"
    else:
        message = f"Created '* {heading}' in {path.name}"

    try:
        path.write_text(new_raw, encoding="utf-8")
    except OSError as exc:
        return False, f"Could not write {path.name}: {exc}"

    return True, message


def upsert_section_in_today_journal(
    journal_dir: Path,
    heading: str,
    text: str,
) -> tuple[bool, str]:
    """Replace or create ``heading`` in today's daily journal.

    Resolves today's ``YYYY-MM-DD.org`` file under *journal_dir*, creating it
    with minimal frontmatter if missing, then delegates to
    :func:`upsert_section_in_heading`.

    Returns:
        ``(ok, message)``
    """
    journal_dir = journal_dir.expanduser().resolve()
    today_path = _today_journal_path(journal_dir)
    _create_journal_file(today_path)
    return upsert_section_in_heading(today_path, heading, text)


def append_to_today_journal(
    journal_dir: Path,
    heading: str,
    text: str,
    *,
    create_heading_if_missing: bool = True,
) -> tuple[bool, str]:
    """Append ``text`` under ``heading`` in today's daily journal.

    Resolves today's ``YYYY-MM-DD.org`` file under *journal_dir*, creating it
    with minimal frontmatter if missing, then delegates to
    :func:`append_to_heading`.  Used by the Task-Integrator to write inline
    ``* Agent Conversation`` blocks and queued ``@agent:`` lines.

    Returns:
        ``(ok, message)``
    """
    journal_dir = journal_dir.expanduser().resolve()
    today_path = _today_journal_path(journal_dir)
    _create_journal_file(today_path)
    return append_to_heading(
        today_path,
        heading,
        text,
        create_heading_if_missing=create_heading_if_missing,
    )


def read_section_body(path: Path, heading: str) -> str:
    """Return the body text under the first ``* <heading>`` in an org file.

    The body spans from just after the heading line to the next heading of the
    same or higher level (or end of file).  Returns an empty string if the file
    or heading is not found.
    """
    path = path.expanduser().resolve()
    if not path.is_file():
        return ""
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError:
        return ""

    heading_pattern = re.compile(
        r"^(\*+)\s+" + re.escape(heading) + r"\s*$", re.MULTILINE
    )
    match = heading_pattern.search(raw)
    if not match:
        return ""
    star_count = len(match.group(1))
    rest_start = match.end()
    next_heading = re.compile(r"^\*{1," + str(star_count) + r"}\s+", re.MULTILINE)
    next_match = next_heading.search(raw, rest_start)
    end = next_match.start() if next_match else len(raw)
    return raw[rest_start:end].strip("\n")


def append_timesheet_entry(
    journal_dir: Path,
    project: str,
    hours: float,
    description: str,
    project_id: str | None = None,
    now: datetime | None = None,
) -> tuple[bool, str]:
    """Append a structured timesheet entry to today's daily journal.

    Entries are grouped as ``* Timesheet`` → ``** <project>`` so daily hours
    stay readable while preserving project-specific sections.
    """
    journal_dir = journal_dir.expanduser().resolve()
    today_path = _today_journal_path(journal_dir)
    _create_journal_file(today_path)

    project_heading = _single_line(project)
    desc = _single_line(description)
    if not project_heading:
        return False, "Project is required"
    if not desc:
        return False, "Description is required"
    if hours <= 0:
        return False, "Hours must be greater than 0"

    project_label = project_heading
    if project_id:
        project_label = f"[[django://project/{project_id}][{project_heading}]]"

    entry = f"- {_org_timestamp(now)} {hours:.2f}h :: {desc}"
    journal_link = f"[[file:{today_path}][{today_path.name}]]"
    reference_entry = entry + f"\n  - Daily journal: {journal_link}"
    if project_id:
        reference_entry += f"\n  - Project link: {project_label}"

    try:
        raw = today_path.read_text(encoding="utf-8")
    except OSError as exc:
        return False, f"Could not read {today_path.name}: {exc}"

    new_raw = _append_to_timesheet_project(raw, project_label, entry)

    try:
        today_path.write_text(new_raw, encoding="utf-8")
    except OSError as exc:
        return False, f"Could not write {today_path.name}: {exc}"

    reference_path = _timesheet_reference_path(journal_dir)
    try:
        _create_timesheet_reference_file(reference_path, now=now)
        reference_raw = reference_path.read_text(encoding="utf-8")
        project_tag = f"project_{project_id}" if project_id else f"project_{_org_tag(project_heading)}"
        reference_raw = _append_to_timesheet_project(
            reference_raw,
            project_label,
            reference_entry,
            heading_tags=["project", project_tag],
        )
        reference_path.write_text(reference_raw, encoding="utf-8")
    except OSError as exc:
        return False, f"Could not update timesheet reference: {exc}"

    monthly_path = _monthly_timesheet_path(
        journal_dir, now or datetime.now(), project_id, project_heading
    )
    try:
        month = (now or datetime.now()).strftime("%Y-%m")
        _create_monthly_timesheet_file(
            monthly_path,
            month=month,
            project_heading=project_heading,
            project_id=project_id,
            now=now,
        )
        monthly_raw = monthly_path.read_text(encoding="utf-8")
        monthly_entry = entry + f"\n  - Daily journal: {journal_link}"
        monthly_raw = _append_under_top_heading(monthly_raw, "Hours", monthly_entry)
        monthly_path.write_text(monthly_raw, encoding="utf-8")
    except OSError as exc:
        return False, f"Could not update monthly timesheet: {exc}"

    return (
        True,
        f"Logged {hours:.2f}h to {project_heading} in {today_path}\n"
        f"Updated timesheet reference: {reference_path}\n"
        f"Updated monthly timesheet: {monthly_path}",
    )


def mark_done_in_journal(
    journal_dir: Path,
    description_fragment: str,
    section_heading: str | None = None,
) -> tuple[bool, str]:
    """Mark the first matching ``- [ ]`` item as ``- [X]`` in today's journal.

    Searches today's daily journal for a checkbox item whose text contains
    ``description_fragment`` (case-insensitive).  When found, replaces
    ``[ ]`` with ``[X]`` and appends a ``CLOSED:`` timestamp on the same line.

    Args:
        journal_dir: Directory containing daily journal files.
        description_fragment: Substring to match against the item text.
        section_heading: If provided, restricts the search to the named heading
            section.  If None, searches the whole file.

    Returns:
        ``(ok, message)``
    """
    journal_dir = journal_dir.expanduser().resolve()
    today_path = _today_journal_path(journal_dir)

    if not today_path.exists():
        return False, f"Today's journal not found: {today_path.name}"

    try:
        raw = today_path.read_text(encoding="utf-8")
    except OSError as exc:
        return False, f"Could not read {today_path.name}: {exc}"

    fragment_lower = description_fragment.lower()
    closed_ts = f"CLOSED: {_org_timestamp()}"

    def _replace_first(text: str) -> tuple[str, bool]:
        for m in _TODO_ITEM_RE.finditer(text):
            if fragment_lower in m.group(2).lower():
                replacement = f"{m.group(1)}[X] {m.group(2)} {closed_ts}"
                return text[: m.start()] + replacement + text[m.end() :], True
        return text, False

    if section_heading:
        heading_pattern = re.compile(
            r"^(\*+)\s+" + re.escape(section_heading) + r"\s*$", re.MULTILINE
        )
        hm = heading_pattern.search(raw)
        if not hm:
            return False, f"Heading '* {section_heading}' not found in {today_path.name}"
        star_count = len(hm.group(1))
        rest_start = hm.end()
        next_heading = re.compile(r"^\*{1," + str(star_count) + r"}\s+", re.MULTILINE)
        nm = next_heading.search(raw, rest_start)
        section_end = nm.start() if nm else len(raw)
        section_text, changed = _replace_first(raw[rest_start:section_end])
        new_raw = raw[:rest_start] + section_text + raw[section_end:]
    else:
        new_raw, changed = _replace_first(raw)

    if not changed:
        return False, f"No unchecked item matching '{description_fragment}' found in {today_path.name}"

    try:
        today_path.write_text(new_raw, encoding="utf-8")
    except OSError as exc:
        return False, f"Could not write {today_path.name}: {exc}"

    return True, f"Marked done in {today_path.name}: '{description_fragment}'"


def create_org_node(
    roam_dir: Path,
    title: str,
    filetags: list[str] | None = None,
    body: str = "",
) -> tuple[bool, str]:
    """Create a new org-roam node file with proper frontmatter.

    The file is placed directly under ``roam_dir`` and named using the current
    datetime prefix (``YYYYMMDDHHMMSS-<slug>.org``) matching the org-roam
    naming convention.  A UUID `:ID:` property is generated automatically.

    Args:
        roam_dir: Target directory for the new file.
        title: Node title (used in ``#+title:`` and the filename slug).
        filetags: Optional list of tag strings (without colons).
        body: Optional body content appended after the frontmatter.

    Returns:
        ``(ok, message)`` where message includes the new file path on success.
    """
    roam_dir = roam_dir.expanduser().resolve()
    if not roam_dir.exists():
        return False, f"Directory not found: {roam_dir}"

    node_id = str(uuid.uuid4())
    now = datetime.now()
    date_prefix = now.strftime("%Y%m%d%H%M%S")
    day_abbr = now.strftime("%a")
    created_ts = now.strftime(f"[%Y-%m-%d {day_abbr} %H:%M]")

    slug = "".join(
        c if c.isalnum() or c == "-" else "-" for c in title.lower()
    ).strip("-")
    slug = "-".join(filter(None, slug.split("-")))[:60]
    filename = f"{date_prefix}-{slug}.org"
    file_path = roam_dir / filename

    tags_str = ""
    if filetags:
        inner = ":".join(t.strip().lstrip(":").rstrip(":") for t in filetags if t.strip())
        tags_str = f":{inner}:" if inner else ""

    lines = [
        ":PROPERTIES:",
        f":ID:       {node_id}",
        ":END:",
        f"#+title: {title}",
    ]
    if tags_str:
        lines.append(f"#+filetags: {tags_str}")
    lines.append(f"#+created: {created_ts}")
    lines.append("")

    if body.strip():
        lines.append(body.strip())
        lines.append("")

    content = "\n".join(lines)

    try:
        file_path.write_text(content, encoding="utf-8")
    except OSError as exc:
        return False, f"Could not write {filename}: {exc}"

    return True, f"Created org-roam node: {file_path}"


def find_org_by_title(
    roam_dir: Path,
    title_fragment: str,
    recursive: bool = True,
) -> tuple[bool, list[Path]]:
    """Search org files for a case-insensitive ``#+title:`` match.

    Reads only the first 50 lines of each file so the scan stays fast even
    for large org-roam corpora.

    Args:
        roam_dir: Root directory to search.
        title_fragment: Substring to match against ``#+title:`` values.
        recursive: If True (default), search subdirectories.

    Returns:
        ``(ok, [matching_paths])`` — ok is False only on directory errors.
    """
    roam_dir = roam_dir.expanduser().resolve()
    if not roam_dir.exists():
        return False, []

    pattern = "**/*.org" if recursive else "*.org"
    fragment_lower = title_fragment.lower()
    title_re = re.compile(r"^\s*#\+title:\s*(.+)$", re.IGNORECASE)

    matches: list[Path] = []
    for org_file in sorted(roam_dir.glob(pattern)):
        try:
            with org_file.open(encoding="utf-8", errors="replace") as fh:
                for i, line in enumerate(fh):
                    if i > 50:
                        break
                    m = title_re.match(line)
                    if m and fragment_lower in m.group(1).lower():
                        matches.append(org_file)
                        break
        except OSError:
            continue

    return True, matches
