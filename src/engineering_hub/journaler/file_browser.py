"""Interactive curses-based browsers for `/load_browse`, `/edit_browse`, `/agent_browse`, and `/model_browse`.

Launches fullscreen TUIs that let the user navigate the org-roam
directory tree or agent skills with arrow keys, select items, and
confirm with Enter.
"""

from __future__ import annotations

import curses
import os
import textwrap
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Callable

if TYPE_CHECKING:
    from engineering_hub.journaler.delegator import SkillDef

_FAST_SCROLL_LINES = 5
_SEARCH_RESULT_LIMIT = 200


@dataclass
class BrowseEntry:
    """A single row in the file browser listing."""

    name: str
    path: Path
    is_dir: bool
    size: int = 0
    created_at: float | None = None
    selected: bool = False


@dataclass
class CommandEntry:
    """A single slash command shown in the command palette."""

    name: str
    args_hint: str
    description: str
    category: str


# ---------------------------------------------------------------------------
# Public entry points
# ---------------------------------------------------------------------------

def browse_org_roam(
    root: Path,
    extensions: frozenset[str],
) -> list[Path]:
    """Open an interactive file browser rooted at *root*.

    Returns a list of selected file paths (empty on cancel).
    Uses ``curses.wrapper`` to handle terminal setup/teardown.
    """
    root = root.expanduser().resolve()
    if not root.is_dir():
        return []

    try:
        return curses.wrapper(_browse_inner, root, extensions, False, Path.home())
    except Exception:
        return []


def browse_load_files(
    org_root: Path,
    extensions: frozenset[str],
) -> list[Path]:
    """Choose org-roam or the system, then open the file picker.

    Used by ``/load_browse``. System browse starts at the home directory
    and can walk up to the filesystem root. Returns selected paths, or
    an empty list on cancel.
    """
    org_root = org_root.expanduser().resolve()
    if not org_root.is_dir():
        return []

    try:
        return curses.wrapper(_browse_load_files_inner, org_root, extensions)
    except Exception:
        return []


def browse_org_file(root: Path) -> Path | None:
    """Browse org-roam for a single ``.org`` file (for ``/edit_browse``).

    Returns the selected path, or ``None`` on cancel.
    """
    root = root.expanduser().resolve()
    if not root.is_dir():
        return None

    try:
        result = curses.wrapper(
            _browse_inner, root, frozenset({".org"}), True,
        )
        return result[0] if result else None
    except Exception:
        return None


def browse_skills(skills: list[SkillDef]) -> SkillDef | None:
    """Open an interactive skill picker.

    Returns the selected ``SkillDef``, or ``None`` on cancel.
    """
    if not skills:
        return None
    try:
        return curses.wrapper(_browse_skills_inner, skills)
    except Exception:
        return None


def browse_models(catalog: list) -> object | None:
    """Open an interactive MLX model picker (used by ``/model_browse``).

    Returns the selected :class:`~engineering_hub.journaler.model_catalog.ModelCatalogEntry`,
    or ``None`` on cancel.
    """
    if not catalog:
        return None
    try:
        return curses.wrapper(_browse_models_inner, catalog)
    except Exception:
        return None


def browse_commands(commands: list[CommandEntry]) -> str | None:
    """Open the command palette overlay.

    Returns the selected command text (e.g. ``/load ``), or ``None`` on cancel.
    The returned string is intended to be pre-filled into the readline input
    buffer so the user can edit and submit it.
    """
    if not commands:
        return None
    try:
        return curses.wrapper(_browse_commands_inner, commands)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _format_size(size: int) -> str:
    if size < 1024:
        return f"{size}B"
    if size < 1024 * 1024:
        return f"{size / 1024:.1f}K"
    return f"{size / (1024 * 1024):.1f}M"


def _format_created_at(created_at: float | None) -> str:
    if created_at is None:
        return "-"
    return datetime.fromtimestamp(created_at).strftime("%Y-%m-%d")


def _created_at_from_stat(stat_result: os.stat_result) -> float:
    return float(getattr(stat_result, "st_birthtime", stat_result.st_ctime))


def _display_path(path: Path, root: Path) -> str:
    """Shortened display path relative to root, using ~ prefix."""
    try:
        rel = path.relative_to(root)
        return f"~/{rel}" if str(rel) != "." else "~"
    except ValueError:
        return str(path)


def _display_system_path(path: Path) -> str:
    """Show ``~/…`` under home and an absolute path above it."""
    home = Path.home().resolve()
    resolved = path.resolve()
    try:
        rel = resolved.relative_to(home)
    except ValueError:
        return str(resolved)
    return "~" if str(rel) == "." else f"~/{rel}"


def _clamp_to_floor(path: Path, floor: Path) -> Path:
    """Keep *path* at or under *floor*."""
    resolved = path.resolve()
    floor_resolved = floor.resolve()
    if resolved == floor_resolved or resolved.is_relative_to(floor_resolved):
        return resolved
    return floor_resolved


def _file_entry(path: Path, name: str | None = None) -> BrowseEntry:
    try:
        stat_result = path.stat()
        size = stat_result.st_size
        created_at = _created_at_from_stat(stat_result)
    except OSError:
        size = 0
        created_at = None
    return BrowseEntry(
        name=name or path.name,
        path=path,
        is_dir=False,
        size=size,
        created_at=created_at,
    )


def _directory_entry(path: Path, name: str | None = None) -> BrowseEntry:
    try:
        created_at = _created_at_from_stat(path.stat())
    except OSError:
        created_at = None
    return BrowseEntry(
        name=name or f"{path.name}/",
        path=path,
        is_dir=True,
        created_at=created_at,
    )


def _matches_search(query: str, path: Path, search_root: Path) -> bool:
    terms = [term for term in query.lower().split() if term]
    if not terms:
        return False
    try:
        label = str(path.relative_to(search_root))
    except ValueError:
        label = str(path)
    haystack = f"{path.name} {label}".lower()
    return all(term in haystack for term in terms)


def _search_loadable_files(
    search_root: Path,
    query: str,
    extensions: frozenset[str],
    limit: int = _SEARCH_RESULT_LIMIT,
) -> list[BrowseEntry]:
    """Search *search_root* for supported files whose name/path matches *query*."""
    search_root = search_root.expanduser().resolve()
    if not query.strip() or not search_root.is_dir() or limit <= 0:
        return []

    results: list[BrowseEntry] = []
    stack = [search_root]
    while stack and len(results) < limit:
        current = stack.pop()
        try:
            with os.scandir(current) as iterator:
                children = sorted(list(iterator), key=lambda entry: entry.name.lower())
        except OSError:
            continue

        dirs: list[Path] = []
        for child in children:
            child_path = Path(child.path)
            try:
                if child.is_dir(follow_symlinks=False):
                    dirs.append(child_path)
                elif child.is_file(follow_symlinks=False):
                    if extensions and child_path.suffix.lower() not in extensions:
                        continue
                    if _matches_search(query, child_path, search_root):
                        try:
                            display_name = str(child_path.relative_to(search_root))
                        except ValueError:
                            display_name = str(child_path)
                        results.append(_file_entry(child_path, display_name))
                        if len(results) >= limit:
                            break
            except OSError:
                continue

        stack.extend(reversed(dirs))

    return results


def _scan_directory(
    path: Path,
    floor: Path,
    extensions: frozenset[str],
) -> list[BrowseEntry]:
    """List directory contents: directories first (sorted), then filtered files (sorted).

    ``../`` is included when *path* is strictly below *floor*.
    """
    entries: list[BrowseEntry] = []

    if path.resolve() != floor.resolve():
        entries.append(_directory_entry(path.parent, "../"))

    try:
        children = sorted(path.iterdir(), key=lambda p: p.name.lower())
    except OSError:
        return entries

    dirs = []
    files = []
    for child in children:
        try:
            if child.is_dir():
                dirs.append(_directory_entry(child))
            elif child.is_file():
                if not extensions or child.suffix.lower() in extensions:
                    files.append(_file_entry(child))
        except OSError:
            continue

    entries.extend(dirs)
    entries.extend(files)
    return entries


# -- Curses color pair IDs ---------------------------------------------------
_CP_DIR = 1
_CP_FILE = 2
_CP_SELECTED = 3
_CP_HEADER = 4
_CP_FOOTER = 5
_CP_CURSOR = 6
_CP_DESC = 7


def _init_colors() -> None:
    curses.start_color()
    curses.use_default_colors()
    curses.init_pair(_CP_DIR, curses.COLOR_BLUE, -1)
    curses.init_pair(_CP_FILE, -1, -1)
    curses.init_pair(_CP_SELECTED, curses.COLOR_GREEN, -1)
    curses.init_pair(_CP_HEADER, curses.COLOR_CYAN, -1)
    curses.init_pair(_CP_FOOTER, curses.COLOR_YELLOW, -1)
    curses.init_pair(_CP_CURSOR, curses.COLOR_BLACK, curses.COLOR_WHITE)
    curses.init_pair(_CP_DESC, curses.COLOR_WHITE, -1)


# ---------------------------------------------------------------------------
# File browser (used by /load_browse and /edit_browse)
# ---------------------------------------------------------------------------

_LOAD_SCOPES = (
    ("org", "Browse org-roam"),
    ("system", "Browse system"),
)


def _choose_load_scope(stdscr: curses.window) -> str | None:
    """Pick org-roam or system browse. ``None`` cancels."""
    _init_colors()
    curses.curs_set(0)
    stdscr.keypad(True)
    cursor = 0

    while True:
        stdscr.erase()
        max_y, max_x = stdscr.getmaxyx()
        header = " Load browse: choose a location"
        stdscr.attron(curses.color_pair(_CP_HEADER) | curses.A_BOLD)
        stdscr.addnstr(0, 0, "─" * max_x, max_x)
        stdscr.addnstr(0, 0, header, max_x - 1)
        stdscr.attroff(curses.color_pair(_CP_HEADER) | curses.A_BOLD)
        stdscr.addnstr(1, 0, "─" * max_x, max_x)

        for index, (_key, label) in enumerate(_LOAD_SCOPES):
            row = 3 + index
            if row >= max_y - 2:
                break
            marker = ">" if index == cursor else " "
            line = f" {marker} {label}"
            attr = curses.color_pair(_CP_CURSOR) | curses.A_BOLD if index == cursor else curses.color_pair(_CP_FILE)
            try:
                stdscr.addnstr(row, 0, line.ljust(max_x), max_x - 1, attr)
            except curses.error:
                pass

        footer = " ↑↓ navigate  Enter select  Esc cancel"
        footer_y = max_y - 2
        if footer_y > 3:
            try:
                stdscr.addnstr(footer_y, 0, "─" * max_x, max_x)
                stdscr.attron(curses.color_pair(_CP_FOOTER))
                stdscr.addnstr(footer_y + 1, 0, footer, max_x - 1)
                stdscr.attroff(curses.color_pair(_CP_FOOTER))
            except curses.error:
                pass

        stdscr.refresh()
        key = stdscr.getch()
        if key in (27, ord("q")):
            return None
        if key in (curses.KEY_UP, ord("k")) and cursor > 0:
            cursor -= 1
        elif key in (curses.KEY_DOWN, ord("j")) and cursor < len(_LOAD_SCOPES) - 1:
            cursor += 1
        elif key in (curses.KEY_ENTER, 10, 13):
            return _LOAD_SCOPES[cursor][0]


def _browse_load_files_inner(
    stdscr: curses.window,
    org_root: Path,
    extensions: frozenset[str],
) -> list[Path]:
    scope = _choose_load_scope(stdscr)
    if scope is None:
        return []
    if scope == "system":
        home = Path.home().resolve()
        if not home.is_dir():
            return []
        floor = Path(home.anchor).resolve()
        return _browse_inner(
            stdscr,
            home,
            extensions,
            False,
            None,
            floor=floor,
            system_paths=True,
        )
    return _browse_inner(
        stdscr,
        org_root,
        extensions,
        False,
        Path.home(),
        floor=org_root,
    )


def _browse_inner(
    stdscr: curses.window,
    root: Path,
    extensions: frozenset[str],
    single_select: bool,
    search_root: Path | None = None,
    floor: Path | None = None,
    *,
    system_paths: bool = False,
) -> list[Path]:
    _init_colors()
    curses.curs_set(0)
    stdscr.keypad(True)

    floor_dir = (floor or root).resolve()
    current_dir = root.resolve()
    cursor = 0
    scroll_offset = 0
    entries = _scan_directory(current_dir, floor_dir, extensions)
    selected: set[Path] = set()
    search_text = ""
    search_active = False
    search_results_active = False
    status_message = ""

    while True:
        stdscr.erase()
        max_y, max_x = stdscr.getmaxyx()

        search_enabled = not single_select and search_root is not None
        header_lines = 3 if search_enabled else 2
        footer_lines = 3
        list_height = max(1, max_y - header_lines - footer_lines)

        # -- Header -----------------------------------------------------------
        if search_results_active:
            header_text = (
                f" Search: ~/{search_text} "
                f"({len(entries)} result{'s' if len(entries) != 1 else ''})"
            )
        else:
            shown = (
                _display_system_path(current_dir)
                if system_paths
                else _display_path(current_dir, root)
            )
            header_text = f" Browse: {shown}"
        stdscr.attron(curses.color_pair(_CP_HEADER) | curses.A_BOLD)
        stdscr.addnstr(0, 0, "─" * max_x, max_x)
        stdscr.addnstr(0, 0, header_text, max_x - 1)
        stdscr.attroff(curses.color_pair(_CP_HEADER) | curses.A_BOLD)

        if not single_select and selected:
            sel_text = f"  [{len(selected)} selected]"
            col = min(len(header_text) + 1, max_x - len(sel_text) - 1)
            if col > 0:
                stdscr.attron(curses.color_pair(_CP_SELECTED) | curses.A_BOLD)
                stdscr.addnstr(0, col, sel_text, max_x - col - 1)
                stdscr.attroff(curses.color_pair(_CP_SELECTED) | curses.A_BOLD)

        if search_enabled:
            prompt = "/" if search_active else "press / to search home"
            search_line = f" Search: {prompt}{search_text if search_active else ''}"
            if search_results_active and not search_active:
                search_line += "  (Left returns to browser)"
            stdscr.addnstr(1, 0, search_line[: max_x - 1], max_x - 1)
            stdscr.addnstr(2, 0, "─" * max_x, max_x)
        else:
            stdscr.addnstr(1, 0, "─" * max_x, max_x)

        # -- Clamp cursor and scroll -----------------------------------------
        if not entries:
            stdscr.attron(curses.A_DIM)
            empty_text = "(no matching files)" if search_results_active else "(empty directory)"
            stdscr.addnstr(header_lines, 2, empty_text, max_x - 3)
            stdscr.attroff(curses.A_DIM)
        else:
            cursor = max(0, min(cursor, len(entries) - 1))
            if cursor < scroll_offset:
                scroll_offset = cursor
            if cursor >= scroll_offset + list_height:
                scroll_offset = cursor - list_height + 1

            # -- Draw entries -------------------------------------------------
            for i in range(list_height):
                idx = scroll_offset + i
                if idx >= len(entries):
                    break
                entry = entries[idx]
                row = header_lines + i
                if row >= max_y - footer_lines:
                    break

                is_cursor = idx == cursor
                is_sel = entry.path.resolve() in selected

                marker = ">" if is_cursor else " "
                sel_mark = " "
                if not single_select:
                    sel_mark = "*" if is_sel else " "
                size_str = "-" if entry.is_dir else _format_size(entry.size)
                created_str = _format_created_at(entry.created_at)
                meta_str = f" {size_str:>8} {created_str:>10}"

                name_budget = max_x - 6 - len(meta_str)
                display_name = entry.name
                if len(display_name) > name_budget > 3:
                    display_name = display_name[: name_budget - 1] + "…"

                line = f" {marker} {sel_mark} {display_name}"
                pad = max(0, max_x - len(line) - len(meta_str) - 1)
                line += " " * pad + meta_str

                if is_cursor:
                    attr = curses.color_pair(_CP_CURSOR) | curses.A_BOLD
                elif is_sel:
                    attr = curses.color_pair(_CP_SELECTED) | curses.A_BOLD
                elif entry.is_dir:
                    attr = curses.color_pair(_CP_DIR) | curses.A_BOLD
                else:
                    attr = curses.color_pair(_CP_FILE)

                try:
                    stdscr.addnstr(row, 0, line.ljust(max_x), max_x - 1, attr)
                except curses.error:
                    pass

            # Scroll indicators
            if scroll_offset > 0:
                try:
                    stdscr.addnstr(header_lines, max_x - 2, "▲", 1, curses.A_DIM)
                except curses.error:
                    pass
            if scroll_offset + list_height < len(entries):
                try:
                    stdscr.addnstr(
                        header_lines + list_height - 1, max_x - 2, "▼", 1, curses.A_DIM
                    )
                except curses.error:
                    pass

        # -- Footer -----------------------------------------------------------
        footer_y = max_y - footer_lines
        if footer_y > header_lines:
            try:
                stdscr.addnstr(footer_y, 0, "─" * max_x, max_x)
            except curses.error:
                pass
            stdscr.attron(curses.color_pair(_CP_FOOTER))
            if single_select:
                controls = " ↑↓ navigate  Shift+↑↓ fast  Enter select  ← back  Esc cancel"
            elif search_active:
                controls = " type search  Backspace erase  Enter search  Esc close search"
            elif search_results_active:
                controls = (
                    " ↑↓ navigate results  Space select  Enter load"
                    "  ← browser  / search  Esc cancel"
                )
            elif search_enabled:
                controls = (
                    " ↑↓ navigate  Shift+↑↓ fast  Enter open/load"
                    "  Space select  / search  ← back  Esc cancel"
                )
            else:
                controls = (
                    " ↑↓ navigate  Shift+↑↓ fast  Enter open/load"
                    "  Space select  ← back  Esc cancel"
                )
            try:
                stdscr.addnstr(footer_y + 1, 0, controls, max_x - 1)
            except curses.error:
                pass
            if not single_select and selected:
                confirm_msg = f" Enter with selection → load {len(selected)} file(s)"
                try:
                    stdscr.addnstr(footer_y + 2, 0, confirm_msg, max_x - 1)
                except curses.error:
                    pass
            elif status_message:
                try:
                    stdscr.addnstr(footer_y + 2, 0, status_message, max_x - 1)
                except curses.error:
                    pass
            stdscr.attroff(curses.color_pair(_CP_FOOTER))

        stdscr.refresh()

        # -- Input handling ---------------------------------------------------
        key = stdscr.getch()

        if search_active:
            if key == 27:
                search_active = False
            elif key in (curses.KEY_ENTER, 10, 13):
                query = search_text.strip()
                if query and search_root is not None:
                    entries = _search_loadable_files(search_root, query, extensions)
                    search_results_active = True
                    status_message = (
                        f"Found {len(entries)} loadable file"
                        f"{'s' if len(entries) != 1 else ''} under {search_root}"
                    )
                    cursor = 0
                    scroll_offset = 0
                search_active = False
            elif key in (curses.KEY_BACKSPACE, 127, 8):
                search_text = search_text[:-1]
            elif 32 <= key <= 126:
                search_text += chr(key)
            continue

        if key in (27, ord("q")):  # Esc or q → cancel
            return []

        if key == curses.KEY_UP or key == ord("k"):
            if cursor > 0:
                cursor -= 1

        elif key == curses.KEY_DOWN or key == ord("j"):
            if entries and cursor < len(entries) - 1:
                cursor += 1

        elif key == curses.KEY_SR:  # Shift+Up
            cursor = max(0, cursor - _FAST_SCROLL_LINES)

        elif key == curses.KEY_SF:  # Shift+Down
            if entries:
                cursor = min(len(entries) - 1, cursor + _FAST_SCROLL_LINES)

        elif key == curses.KEY_LEFT or key == curses.KEY_BACKSPACE or key == 127:
            if search_results_active:
                entries = _scan_directory(current_dir, floor_dir, extensions)
                search_results_active = False
                status_message = ""
                cursor = 0
                scroll_offset = 0
            elif current_dir.resolve() != floor_dir.resolve():
                current_dir = _clamp_to_floor(current_dir.parent, floor_dir)
                entries = _scan_directory(current_dir, floor_dir, extensions)
                cursor = 0
                scroll_offset = 0

        elif key == curses.KEY_RIGHT:
            if entries and entries[cursor].is_dir and not search_results_active:
                current_dir = _clamp_to_floor(entries[cursor].path, floor_dir)
                entries = _scan_directory(current_dir, floor_dir, extensions)
                cursor = 0
                scroll_offset = 0

        elif key == ord("/") and not single_select and search_root is not None:
            search_text = ""
            search_active = True
            status_message = f"Searching under {search_root}"

        elif key == ord(" ") and not single_select:
            if entries and not entries[cursor].is_dir:
                resolved = entries[cursor].path.resolve()
                if resolved in selected:
                    selected.discard(resolved)
                    entries[cursor].selected = False
                else:
                    selected.add(resolved)
                    entries[cursor].selected = True
                if cursor < len(entries) - 1:
                    cursor += 1

        elif key in (curses.KEY_ENTER, 10, 13):
            if not entries:
                continue
            entry = entries[cursor]
            if entry.is_dir:
                if search_results_active:
                    continue
                current_dir = _clamp_to_floor(entry.path, floor_dir)
                entries = _scan_directory(current_dir, floor_dir, extensions)
                cursor = 0
                scroll_offset = 0
            else:
                if single_select:
                    return [entry.path.resolve()]
                if selected:
                    return sorted(selected)
                return [entry.path.resolve()]

        elif key == curses.KEY_PPAGE:  # Page Up
            cursor = max(0, cursor - list_height)

        elif key == curses.KEY_NPAGE:  # Page Down
            if entries:
                cursor = min(len(entries) - 1, cursor + list_height)

        elif key == curses.KEY_HOME:
            cursor = 0

        elif key == curses.KEY_END:
            if entries:
                cursor = len(entries) - 1

    return []


# ---------------------------------------------------------------------------
# Skill picker (used by /agent_browse)
# ---------------------------------------------------------------------------

def _browse_skills_inner(
    stdscr: curses.window,
    skills: list[SkillDef],
) -> SkillDef | None:
    _init_colors()
    curses.curs_set(0)
    stdscr.keypad(True)

    cursor = 0
    scroll_offset = 0

    while True:
        stdscr.erase()
        max_y, max_x = stdscr.getmaxyx()

        header_lines = 2
        footer_lines = 2
        list_height = max(1, max_y - header_lines - footer_lines)

        # -- Header -----------------------------------------------------------
        header_text = " Browse: Agent Skills"
        stdscr.attron(curses.color_pair(_CP_HEADER) | curses.A_BOLD)
        stdscr.addnstr(0, 0, "─" * max_x, max_x)
        stdscr.addnstr(0, 0, header_text, max_x - 1)
        stdscr.attroff(curses.color_pair(_CP_HEADER) | curses.A_BOLD)
        stdscr.addnstr(1, 0, "─" * max_x, max_x)

        # -- Build display blocks for each skill -----------------------------
        # Each skill occupies multiple lines; we track which "visual row"
        # maps to which skill index.
        blocks: list[tuple[int, list[str]]] = []  # (skill_idx, lines)
        for si, skill in enumerate(skills):
            lines: list[str] = []
            lines.append(f"  {skill.display_name}")
            desc = skill.description.strip()
            desc_first = desc.splitlines()[0] if desc else ""
            if desc_first:
                wrapped = textwrap.wrap(desc_first, width=max(20, max_x - 8))
                for wl in wrapped:
                    lines.append(f"      {wl}")
            if skill.invocation_examples:
                lines.append(f"      Use: {skill.invocation_examples[0]}")
            lines.append("")  # blank separator
            blocks.append((si, lines))

        # Flatten into visual rows: (skill_idx, line_text, is_name_line)
        visual_rows: list[tuple[int, str, bool]] = []
        for si, block_lines in blocks:
            for li, text in enumerate(block_lines):
                visual_rows.append((si, text, li == 0))

        # Determine the first visual row for each skill (for scroll targeting)
        skill_start_row: dict[int, int] = {}
        for vr_idx, (si, _, is_name) in enumerate(visual_rows):
            if is_name and si not in skill_start_row:
                skill_start_row[si] = vr_idx

        # Clamp cursor
        cursor = max(0, min(cursor, len(skills) - 1))
        target_vr = skill_start_row.get(cursor, 0)
        if target_vr < scroll_offset:
            scroll_offset = target_vr
        if target_vr >= scroll_offset + list_height:
            scroll_offset = target_vr - list_height + 1
        scroll_offset = max(0, scroll_offset)

        # -- Draw visible rows -----------------------------------------------
        for i in range(list_height):
            vr_idx = scroll_offset + i
            if vr_idx >= len(visual_rows):
                break
            si, text, is_name = visual_rows[vr_idx]
            row = header_lines + i
            if row >= max_y - footer_lines:
                break

            is_active = si == cursor

            if is_name and is_active:
                marker_line = f" > {text.lstrip()}"
            elif is_name:
                marker_line = f"   {text.lstrip()}"
            else:
                marker_line = text

            if is_active:
                if is_name:
                    attr = curses.color_pair(_CP_CURSOR) | curses.A_BOLD
                else:
                    attr = curses.color_pair(_CP_CURSOR)
            else:
                if is_name:
                    attr = curses.color_pair(_CP_FILE) | curses.A_BOLD
                else:
                    attr = curses.A_DIM

            try:
                padded = marker_line.ljust(max_x)
                stdscr.addnstr(row, 0, padded, max_x - 1, attr)
            except curses.error:
                pass

        # Scroll indicators
        if scroll_offset > 0:
            try:
                stdscr.addnstr(header_lines, max_x - 2, "▲", 1, curses.A_DIM)
            except curses.error:
                pass
        if scroll_offset + list_height < len(visual_rows):
            try:
                stdscr.addnstr(
                    header_lines + list_height - 1, max_x - 2, "▼", 1, curses.A_DIM
                )
            except curses.error:
                pass

        # -- Footer -----------------------------------------------------------
        footer_y = max_y - footer_lines
        if footer_y > header_lines:
            try:
                stdscr.addnstr(footer_y, 0, "─" * max_x, max_x)
            except curses.error:
                pass
            stdscr.attron(curses.color_pair(_CP_FOOTER))
            controls = " ↑↓ navigate  Shift+↑↓ fast  Enter select  Esc cancel"
            try:
                stdscr.addnstr(footer_y + 1, 0, controls, max_x - 1)
            except curses.error:
                pass
            stdscr.attroff(curses.color_pair(_CP_FOOTER))

        stdscr.refresh()

        # -- Input handling ---------------------------------------------------
        key = stdscr.getch()

        if key in (27, ord("q")):
            return None

        if key == curses.KEY_UP or key == ord("k"):
            if cursor > 0:
                cursor -= 1

        elif key == curses.KEY_DOWN or key == ord("j"):
            if cursor < len(skills) - 1:
                cursor += 1

        elif key == curses.KEY_SR:  # Shift+Up
            cursor = max(0, cursor - _FAST_SCROLL_LINES)

        elif key == curses.KEY_SF:  # Shift+Down
            cursor = min(len(skills) - 1, cursor + _FAST_SCROLL_LINES)

        elif key in (curses.KEY_ENTER, 10, 13):
            return skills[cursor]

        elif key == curses.KEY_HOME:
            cursor = 0

        elif key == curses.KEY_END:
            cursor = len(skills) - 1


# ---------------------------------------------------------------------------
# Model picker (used by /model_browse)
# ---------------------------------------------------------------------------


def _browse_models_inner(
    stdscr: curses.window,
    catalog: list,
) -> object | None:
    from engineering_hub.journaler.model_catalog import format_catalog_entry_line

    _init_colors()
    curses.curs_set(0)
    stdscr.keypad(True)

    cursor = 0
    scroll_offset = 0
    filter_text = ""
    filter_mode = False

    while True:
        stdscr.erase()
        max_y, max_x = stdscr.getmaxyx()

        query = filter_text.lower()
        if query:
            visible = [
                (i, e)
                for i, e in enumerate(catalog)
                if query in e.label.lower()
                or query in e.load_value.lower()
                or (e.profile_name and query in e.profile_name.lower())
            ]
        else:
            visible = list(enumerate(catalog))

        header_lines = 2
        footer_lines = 2
        list_height = max(1, max_y - header_lines - footer_lines)

        header_text = " Browse: MLX Models"
        if filter_text:
            header_text += f"  filter: {filter_text}"
        stdscr.attron(curses.color_pair(_CP_HEADER) | curses.A_BOLD)
        stdscr.addnstr(0, 0, "─" * max_x, max_x)
        stdscr.addnstr(0, 0, header_text, max_x - 1)
        stdscr.attroff(curses.color_pair(_CP_HEADER) | curses.A_BOLD)
        stdscr.addnstr(1, 0, "─" * max_x, max_x)

        if not visible:
            try:
                stdscr.addnstr(header_lines, 0, "  (no matching models)", max_x - 1, curses.A_DIM)
            except curses.error:
                pass
        else:
            cursor = max(0, min(cursor, len(visible) - 1))
            if cursor < scroll_offset:
                scroll_offset = cursor
            if cursor >= scroll_offset + list_height:
                scroll_offset = cursor - list_height + 1
            scroll_offset = max(0, scroll_offset)

            for i in range(list_height):
                vi = scroll_offset + i
                if vi >= len(visible):
                    break
                _, entry = visible[vi]
                row = header_lines + i
                if row >= max_y - footer_lines:
                    break
                is_active = vi == cursor
                line = format_catalog_entry_line(entry, width=max(20, max_x - 6))
                if is_active:
                    marker = f" > {line}"
                    attr = curses.color_pair(_CP_CURSOR) | curses.A_BOLD
                else:
                    marker = f"   {line}"
                    attr = curses.color_pair(_CP_FILE)
                try:
                    stdscr.addnstr(row, 0, marker.ljust(max_x), max_x - 1, attr)
                except curses.error:
                    pass

        footer_y = max_y - footer_lines
        if footer_y > header_lines:
            try:
                stdscr.addnstr(footer_y, 0, "─" * max_x, max_x)
            except curses.error:
                pass
            stdscr.attron(curses.color_pair(_CP_FOOTER))
            controls = " ↑↓ nav  / filter  Enter load  Esc cancel"
            try:
                stdscr.addnstr(footer_y + 1, 0, controls, max_x - 1)
            except curses.error:
                pass
            stdscr.attroff(curses.color_pair(_CP_FOOTER))

        stdscr.refresh()

        if filter_mode:
            curses.echo()
            curses.curs_set(1)
            try:
                stdscr.addnstr(header_lines, 0, " filter: ", max_x - 1)
                stdscr.refresh()
                filter_text = ""
                win = curses.newwin(1, max_x - 10, header_lines, 9)
                curses.curs_set(1)
                raw = win.getstr().decode("utf-8", errors="replace").strip()
                filter_text = raw
            except Exception:
                pass
            finally:
                curses.noecho()
                curses.curs_set(0)
            filter_mode = False
            cursor = 0
            scroll_offset = 0
            continue

        key = stdscr.getch()

        if key in (27, ord("q")):
            return None

        if key == ord("/"):
            filter_mode = True
            continue

        if not visible:
            continue

        if key == curses.KEY_UP or key == ord("k"):
            if cursor > 0:
                cursor -= 1
        elif key == curses.KEY_DOWN or key == ord("j"):
            if cursor < len(visible) - 1:
                cursor += 1
        elif key == curses.KEY_SR:
            cursor = max(0, cursor - _FAST_SCROLL_LINES)
        elif key == curses.KEY_SF:
            cursor = min(len(visible) - 1, cursor + _FAST_SCROLL_LINES)
        elif key in (curses.KEY_ENTER, 10, 13):
            return visible[cursor][1]
        elif key == curses.KEY_HOME:
            cursor = 0
        elif key == curses.KEY_END:
            cursor = len(visible) - 1


# ---------------------------------------------------------------------------
# Command palette (used by Ctrl+P / browse_commands)
# ---------------------------------------------------------------------------

_CP_CATEGORY = 8


def _fuzzy_match(query: str, text: str) -> bool:
    """Return True if all chars of *query* appear in *text* as a subsequence."""
    if not query:
        return True
    text_lower = text.lower()
    query_lower = query.lower()
    pos = 0
    for ch in query_lower:
        idx = text_lower.find(ch, pos)
        if idx == -1:
            return False
        pos = idx + 1
    return True


def _browse_commands_inner(
    stdscr: curses.window,
    commands: list[CommandEntry],
) -> str | None:
    curses.start_color()
    curses.use_default_colors()
    curses.init_pair(_CP_DIR, curses.COLOR_BLUE, -1)
    curses.init_pair(_CP_FILE, -1, -1)
    curses.init_pair(_CP_SELECTED, curses.COLOR_GREEN, -1)
    curses.init_pair(_CP_HEADER, curses.COLOR_CYAN, -1)
    curses.init_pair(_CP_FOOTER, curses.COLOR_YELLOW, -1)
    curses.init_pair(_CP_CURSOR, curses.COLOR_BLACK, curses.COLOR_WHITE)
    curses.init_pair(_CP_DESC, curses.COLOR_WHITE, -1)
    curses.init_pair(_CP_CATEGORY, curses.COLOR_CYAN, -1)
    curses.curs_set(0)
    stdscr.keypad(True)

    filter_text = ""
    cursor = 0
    scroll_offset = 0

    while True:
        stdscr.erase()
        max_y, max_x = stdscr.getmaxyx()

        header_lines = 2
        footer_lines = 2
        list_height = max(1, max_y - header_lines - footer_lines)

        # -- Apply fuzzy filter -----------------------------------------------
        if filter_text:
            filtered = [
                e for e in commands
                if _fuzzy_match(filter_text, e.name + " " + e.description)
            ]
        else:
            filtered = list(commands)

        # -- Build visual rows: category headers + command rows ---------------
        # visual_rows: list of (entry | None, display_text, is_category_header)
        visual_rows: list[tuple[CommandEntry | None, str, bool]] = []
        last_category: str | None = None
        for entry in filtered:
            if not filter_text and entry.category != last_category:
                visual_rows.append((None, f" {entry.category.upper()}", True))
                last_category = entry.category
            visual_rows.append((entry, "", False))

        # Command index list (for cursor tracking)
        cmd_indices = [i for i, (e, _, _) in enumerate(visual_rows) if e is not None]
        n_cmds = len(cmd_indices)

        cursor = max(0, min(cursor, n_cmds - 1)) if n_cmds else 0

        # Determine the visual row index of the cursor
        cursor_vr = cmd_indices[cursor] if cmd_indices else 0

        # Scroll to keep cursor visible
        if cursor_vr < scroll_offset:
            scroll_offset = cursor_vr
        if cursor_vr >= scroll_offset + list_height:
            scroll_offset = cursor_vr - list_height + 1
        scroll_offset = max(0, scroll_offset)

        # -- Header -----------------------------------------------------------
        filter_display = filter_text or ""
        filter_box = f"[filter: {filter_display:<16}]"
        header_left = " Command Palette  "
        header_text = header_left + filter_box
        stdscr.attron(curses.color_pair(_CP_HEADER) | curses.A_BOLD)
        stdscr.addnstr(0, 0, "─" * max_x, max_x)
        stdscr.addnstr(0, 0, header_text[:max_x - 1], max_x - 1)
        stdscr.attroff(curses.color_pair(_CP_HEADER) | curses.A_BOLD)
        stdscr.addnstr(1, 0, "─" * max_x, max_x)

        # -- Draw visible rows ------------------------------------------------
        if not visual_rows:
            stdscr.attron(curses.A_DIM)
            try:
                stdscr.addnstr(header_lines + 1, 2, "(no matching commands)", max_x - 3)
            except curses.error:
                pass
            stdscr.attroff(curses.A_DIM)
        else:
            for i in range(list_height):
                vr_idx = scroll_offset + i
                if vr_idx >= len(visual_rows):
                    break
                entry, _, is_cat = visual_rows[vr_idx]
                row = header_lines + i
                if row >= max_y - footer_lines:
                    break

                if is_cat:
                    try:
                        stdscr.addnstr(
                            row, 0,
                            visual_rows[vr_idx][1].ljust(max_x),
                            max_x - 1,
                            curses.color_pair(_CP_CATEGORY) | curses.A_BOLD | curses.A_DIM,
                        )
                    except curses.error:
                        pass
                    continue

                assert entry is not None
                # Find this entry's position in cmd_indices to check if cursor
                cmd_pos = next(
                    (ci for ci, vi in enumerate(cmd_indices) if vi == vr_idx), -1
                )
                is_active = cmd_pos == cursor

                # Build the display line
                name_col = f" {entry.name:<18}"
                args_col = f"{entry.args_hint:<16}" if entry.args_hint else " " * 16
                desc_budget = max(0, max_x - len(name_col) - len(args_col) - 4)
                desc = entry.description
                if len(desc) > desc_budget > 3:
                    desc = desc[: desc_budget - 1] + "…"

                marker = ">" if is_active else " "
                line = f" {marker}{name_col}{args_col}  {desc}"

                attr: int
                if is_active:
                    attr = curses.color_pair(_CP_CURSOR) | curses.A_BOLD
                else:
                    attr = curses.color_pair(_CP_FILE)

                try:
                    stdscr.addnstr(row, 0, line.ljust(max_x), max_x - 1, attr)
                except curses.error:
                    pass

            # Scroll indicators
            if scroll_offset > 0:
                try:
                    stdscr.addnstr(header_lines, max_x - 2, "▲", 1, curses.A_DIM)
                except curses.error:
                    pass
            if scroll_offset + list_height < len(visual_rows):
                try:
                    stdscr.addnstr(
                        header_lines + list_height - 1, max_x - 2, "▼", 1, curses.A_DIM,
                    )
                except curses.error:
                    pass

        # -- Footer -----------------------------------------------------------
        footer_y = max_y - footer_lines
        if footer_y > header_lines:
            try:
                stdscr.addnstr(footer_y, 0, "─" * max_x, max_x)
            except curses.error:
                pass
            stdscr.attron(curses.color_pair(_CP_FOOTER))
            controls = " ↑↓ navigate  type to filter  Backspace erase  Enter select  Esc cancel"
            try:
                stdscr.addnstr(footer_y + 1, 0, controls, max_x - 1)
            except curses.error:
                pass
            stdscr.attroff(curses.color_pair(_CP_FOOTER))

        stdscr.refresh()

        # -- Input handling ---------------------------------------------------
        key = stdscr.getch()

        if key == 27:  # Esc → cancel
            return None

        if key == curses.KEY_UP or key == ord("k"):
            if cursor > 0:
                cursor -= 1

        elif key == curses.KEY_DOWN or key == ord("j"):
            if cursor < n_cmds - 1:
                cursor += 1

        elif key == curses.KEY_SR:  # Shift+Up
            cursor = max(0, cursor - _FAST_SCROLL_LINES)

        elif key == curses.KEY_SF:  # Shift+Down
            cursor = min(max(0, n_cmds - 1), cursor + _FAST_SCROLL_LINES)

        elif key == curses.KEY_PPAGE:
            cursor = max(0, cursor - list_height)

        elif key == curses.KEY_NPAGE:
            cursor = min(max(0, n_cmds - 1), cursor + list_height)

        elif key == curses.KEY_HOME:
            cursor = 0

        elif key == curses.KEY_END:
            cursor = max(0, n_cmds - 1)

        elif key in (curses.KEY_ENTER, 10, 13):
            if not cmd_indices:
                continue
            entry, _, _ = visual_rows[cmd_indices[cursor]]
            if entry is None:
                continue
            return entry.name + (" " if entry.args_hint else "")

        elif key in (curses.KEY_BACKSPACE, 127, 8):  # Backspace / DEL
            if filter_text:
                filter_text = filter_text[:-1]
                cursor = 0
                scroll_offset = 0

        elif 32 <= key <= 126:  # Printable ASCII
            filter_text += chr(key)
            cursor = 0
            scroll_offset = 0


# ---------------------------------------------------------------------------
# Model picker (used by /model_browse)
# ---------------------------------------------------------------------------


def _browse_models_inner(
    stdscr: curses.window,
    catalog: list,
) -> object | None:
    from engineering_hub.journaler.model_catalog import format_catalog_entry_line

    _init_colors()
    curses.curs_set(0)
    stdscr.keypad(True)

    cursor = 0
    scroll_offset = 0
    filter_text = ""
    filter_mode = False

    while True:
        stdscr.erase()
        max_y, max_x = stdscr.getmaxyx()

        query = filter_text.lower()
        if query:
            visible = [
                (i, e)
                for i, e in enumerate(catalog)
                if query in e.label.lower()
                or query in e.load_value.lower()
                or (e.profile_name and query in e.profile_name.lower())
            ]
        else:
            visible = list(enumerate(catalog))

        header_lines = 2
        footer_lines = 2
        list_height = max(1, max_y - header_lines - footer_lines)

        header_text = " Browse: MLX Models"
        if filter_text:
            header_text += f"  filter: {filter_text}"
        stdscr.attron(curses.color_pair(_CP_HEADER) | curses.A_BOLD)
        stdscr.addnstr(0, 0, "─" * max_x, max_x)
        stdscr.addnstr(0, 0, header_text, max_x - 1)
        stdscr.attroff(curses.color_pair(_CP_HEADER) | curses.A_BOLD)
        stdscr.addnstr(1, 0, "─" * max_x, max_x)

        if not visible:
            try:
                stdscr.addnstr(header_lines, 0, "  (no matching models)", max_x - 1, curses.A_DIM)
            except curses.error:
                pass
        else:
            cursor = max(0, min(cursor, len(visible) - 1))
            if cursor < scroll_offset:
                scroll_offset = cursor
            if cursor >= scroll_offset + list_height:
                scroll_offset = cursor - list_height + 1
            scroll_offset = max(0, scroll_offset)

            for i in range(list_height):
                vi = scroll_offset + i
                if vi >= len(visible):
                    break
                _, entry = visible[vi]
                row = header_lines + i
                if row >= max_y - footer_lines:
                    break
                is_active = vi == cursor
                line = format_catalog_entry_line(entry, width=max(20, max_x - 6))
                if is_active:
                    marker = f" > {line}"
                    attr = curses.color_pair(_CP_CURSOR) | curses.A_BOLD
                else:
                    marker = f"   {line}"
                    attr = curses.color_pair(_CP_FILE)
                try:
                    stdscr.addnstr(row, 0, marker.ljust(max_x), max_x - 1, attr)
                except curses.error:
                    pass

        footer_y = max_y - footer_lines
        if footer_y > header_lines:
            try:
                stdscr.addnstr(footer_y, 0, "─" * max_x, max_x)
            except curses.error:
                pass
            stdscr.attron(curses.color_pair(_CP_FOOTER))
            controls = " ↑↓ nav  / filter  Enter load  Esc cancel"
            try:
                stdscr.addnstr(footer_y + 1, 0, controls, max_x - 1)
            except curses.error:
                pass
            stdscr.attroff(curses.color_pair(_CP_FOOTER))

        stdscr.refresh()

        if filter_mode:
            curses.echo()
            curses.curs_set(1)
            try:
                stdscr.addnstr(header_lines, 0, " filter: ", max_x - 1)
                stdscr.refresh()
                filter_text = ""
                win = curses.newwin(1, max_x - 10, header_lines, 9)
                curses.curs_set(1)
                raw = win.getstr().decode("utf-8", errors="replace").strip()
                filter_text = raw
            except Exception:
                pass
            finally:
                curses.noecho()
                curses.curs_set(0)
            filter_mode = False
            cursor = 0
            scroll_offset = 0
            continue

        key = stdscr.getch()

        if key in (27, ord("q")):
            return None

        if key == ord("/"):
            filter_mode = True
            continue

        if not visible:
            continue

        if key == curses.KEY_UP or key == ord("k"):
            if cursor > 0:
                cursor -= 1
        elif key == curses.KEY_DOWN or key == ord("j"):
            if cursor < len(visible) - 1:
                cursor += 1
        elif key == curses.KEY_SR:
            cursor = max(0, cursor - _FAST_SCROLL_LINES)
        elif key == curses.KEY_SF:
            cursor = min(len(visible) - 1, cursor + _FAST_SCROLL_LINES)
        elif key in (curses.KEY_ENTER, 10, 13):
            return visible[cursor][1]
        elif key == curses.KEY_HOME:
            cursor = 0
        elif key == curses.KEY_END:
            cursor = len(visible) - 1


# ---------------------------------------------------------------------------
# Capture template browser (used by /capture_browse)
# ---------------------------------------------------------------------------

def browse_capture_templates(
    templates: list,
) -> object | None:
    """Open an interactive capture template picker.

    *templates* is a list of ``CaptureTemplate`` instances. Returns the
    selected template, or ``None`` on cancel.
    """
    if not templates:
        return None
    try:
        return curses.wrapper(_browse_captures_inner, templates)
    except Exception:
        return None


def _browse_captures_inner(
    stdscr: curses.window,
    templates: list,
) -> object | None:
    _init_colors()
    curses.curs_set(0)
    stdscr.keypad(True)

    cursor = 0
    scroll_offset = 0

    while True:
        stdscr.erase()
        max_y, max_x = stdscr.getmaxyx()

        header_lines = 2
        footer_lines = 2
        preview_width = max(20, max_x // 2)
        list_width = max_x - preview_width - 1
        list_height = max(1, max_y - header_lines - footer_lines)

        # -- Header -----------------------------------------------------------
        header_text = " Browse: Capture Templates"
        stdscr.attron(curses.color_pair(_CP_HEADER) | curses.A_BOLD)
        stdscr.addnstr(0, 0, "─" * max_x, max_x)
        stdscr.addnstr(0, 0, header_text, max_x - 1)
        stdscr.attroff(curses.color_pair(_CP_HEADER) | curses.A_BOLD)
        stdscr.addnstr(1, 0, "─" * max_x, max_x)

        # -- Build display blocks for each template --------------------------
        blocks: list[tuple[int, list[str]]] = []
        for ti, tpl in enumerate(templates):
            lines: list[str] = []
            key_label = f"[{tpl.key}]" if tpl.key else ""
            lines.append(f"  {tpl.display_name} {key_label}")
            desc_first = tpl.description.strip().splitlines()[0] if tpl.description.strip() else ""
            if desc_first:
                wrapped = textwrap.wrap(desc_first, width=max(20, list_width - 8))
                for wl in wrapped:
                    lines.append(f"      {wl}")
            lines.append("")
            blocks.append((ti, lines))

        # Flatten into visual rows
        visual_rows: list[tuple[int, str, bool]] = []
        for ti, block_lines in blocks:
            for li, text in enumerate(block_lines):
                visual_rows.append((ti, text, li == 0))

        tpl_start_row: dict[int, int] = {}
        for vr_idx, (ti, _, is_name) in enumerate(visual_rows):
            if is_name and ti not in tpl_start_row:
                tpl_start_row[ti] = vr_idx

        # Clamp cursor
        cursor = max(0, min(cursor, len(templates) - 1))
        target_vr = tpl_start_row.get(cursor, 0)
        if target_vr < scroll_offset:
            scroll_offset = target_vr
        if target_vr >= scroll_offset + list_height:
            scroll_offset = target_vr - list_height + 1
        scroll_offset = max(0, scroll_offset)

        # -- Draw left pane (template list) -----------------------------------
        for i in range(list_height):
            vr_idx = scroll_offset + i
            if vr_idx >= len(visual_rows):
                break
            ti, text, is_name = visual_rows[vr_idx]
            row = header_lines + i
            if row >= max_y - footer_lines:
                break

            is_active = ti == cursor

            if is_name and is_active:
                marker_line = f" > {text.lstrip()}"
            elif is_name:
                marker_line = f"   {text.lstrip()}"
            else:
                marker_line = text

            if is_active:
                attr = curses.color_pair(_CP_CURSOR) | (curses.A_BOLD if is_name else 0)
            else:
                attr = (curses.color_pair(_CP_FILE) | curses.A_BOLD) if is_name else curses.A_DIM

            try:
                padded = marker_line[:list_width].ljust(list_width)
                stdscr.addnstr(row, 0, padded, list_width, attr)
            except curses.error:
                pass

        # -- Draw separator ---------------------------------------------------
        sep_col = list_width
        for row in range(header_lines, max_y - footer_lines):
            try:
                stdscr.addch(row, sep_col, curses.ACS_VLINE, curses.A_DIM)
            except curses.error:
                pass

        # -- Draw right pane (preview) ----------------------------------------
        if templates and 0 <= cursor < len(templates):
            tpl = templates[cursor]
            preview_col = sep_col + 2
            pw = max(1, max_x - preview_col - 1)
            preview_lines: list[tuple[str, int]] = []

            preview_lines.append((f"Name: {tpl.display_name}", curses.A_BOLD))
            preview_lines.append((f"Key:  {tpl.key}", 0))
            preview_lines.append((f"Type: {tpl.template_type.value if hasattr(tpl.template_type, 'value') else tpl.template_type}", 0))
            if tpl.target_dir:
                preview_lines.append((f"Dir:  {tpl.target_dir}", 0))
            preview_lines.append(("", 0))

            if tpl.filetags:
                preview_lines.append((f"Tags: {', '.join(tpl.filetags)}", curses.color_pair(_CP_SELECTED)))

            if tpl.fields:
                preview_lines.append(("", 0))
                preview_lines.append(("Fields:", curses.A_BOLD))
                for f in tpl.fields:
                    default_hint = f" [{f.default}]" if f.default else ""
                    ftype = f.type.value if hasattr(f.type, "value") else f.type
                    preview_lines.append((f"  {f.name} ({ftype}){default_hint}", 0))

            if tpl.headings:
                preview_lines.append(("", 0))
                preview_lines.append(("Headings:", curses.A_BOLD))
                for h in tpl.headings:
                    preview_lines.append((f"  {'*' * h.level} {h.title}", 0))

            if tpl.agent_dispatch:
                preview_lines.append(("", 0))
                preview_lines.append(("Agent Dispatch:", curses.A_BOLD))
                ad = tpl.agent_dispatch
                trigger = ad.on.value if hasattr(ad.on, "value") else ad.on
                preview_lines.append((f"  @{ad.agent_type} ({trigger})", curses.color_pair(_CP_FOOTER)))

            for pi, (text, attr) in enumerate(preview_lines):
                row = header_lines + pi
                if row >= max_y - footer_lines:
                    break
                try:
                    stdscr.addnstr(row, preview_col, text[:pw], pw, attr)
                except curses.error:
                    pass

        # -- Footer -----------------------------------------------------------
        footer_y = max_y - footer_lines
        if footer_y > header_lines:
            try:
                stdscr.addnstr(footer_y, 0, "─" * max_x, max_x)
            except curses.error:
                pass
            stdscr.attron(curses.color_pair(_CP_FOOTER))
            controls = " ↑↓ navigate  Shift+↑↓ fast  Enter apply  Esc cancel"
            try:
                stdscr.addnstr(footer_y + 1, 0, controls, max_x - 1)
            except curses.error:
                pass
            stdscr.attroff(curses.color_pair(_CP_FOOTER))

        stdscr.refresh()

        # -- Input handling ---------------------------------------------------
        key = stdscr.getch()

        if key in (27, ord("q")):
            return None

        if key == curses.KEY_UP or key == ord("k"):
            if cursor > 0:
                cursor -= 1
        elif key == curses.KEY_DOWN or key == ord("j"):
            if cursor < len(templates) - 1:
                cursor += 1
        elif key == curses.KEY_SR:
            cursor = max(0, cursor - _FAST_SCROLL_LINES)
        elif key == curses.KEY_SF:
            cursor = min(len(templates) - 1, cursor + _FAST_SCROLL_LINES)
        elif key in (curses.KEY_ENTER, 10, 13):
            return templates[cursor]
        elif key == curses.KEY_HOME:
            cursor = 0
        elif key == curses.KEY_END:
            cursor = len(templates) - 1


# ---------------------------------------------------------------------------
# Conversation picker (used by /convo)
# ---------------------------------------------------------------------------

_NEW_CONVERSATION = "__new__"


def _relative_time_short(iso_ts: str) -> str:
    try:
        ts = datetime.fromisoformat(iso_ts.replace("Z", "+00:00"))
    except ValueError:
        return iso_ts[:10] if iso_ts else ""
    delta = datetime.now() - ts.replace(tzinfo=None)
    secs = int(delta.total_seconds())
    if secs < 3600:
        return f"{max(1, secs // 60)}m ago"
    if secs < 86400:
        return f"{secs // 3600}h ago"
    if secs < 172800:
        return "yesterday"
    return f"{secs // 86400}d ago"


def _group_conversations(
    conversations: list,
    resolve_project: Callable[[int], str] | None,
) -> list[tuple[str, list]]:
    """Return (group_label, convs) sorted by updated_at within group."""
    from engineering_hub.journaler.conversation_store import Conversation

    by_project: dict[str, list[Conversation]] = {}
    by_topic: dict[str, list[Conversation]] = {}
    ungrouped: list[Conversation] = []

    for conv in conversations:
        if not isinstance(conv, Conversation):
            continue
        if conv.project_id is not None:
            label = f"Project {conv.project_id}"
            if resolve_project is not None:
                try:
                    label = resolve_project(conv.project_id)
                except Exception:
                    pass
            by_project.setdefault(label, []).append(conv)
        elif conv.topic:
            by_topic.setdefault(f"Topic: {conv.topic}", []).append(conv)
        else:
            ungrouped.append(conv)

    groups: list[tuple[str, list]] = []
    for label in sorted(by_project.keys()):
        convs = sorted(by_project[label], key=lambda c: c.updated_at, reverse=True)
        groups.append((label, convs))
    for label in sorted(by_topic.keys()):
        convs = sorted(by_topic[label], key=lambda c: c.updated_at, reverse=True)
        groups.append((label, convs))
    if ungrouped:
        convs = sorted(ungrouped, key=lambda c: c.updated_at, reverse=True)
        groups.append(("Ungrouped", convs))
    return groups


def browse_conversations(
    conversations: list,
    resolve_project: Callable[[int], str] | None = None,
) -> object | None:
    """Open conversation picker. Returns Conversation, NEW sentinel str, or None."""
    from engineering_hub.journaler.conversation_store import Conversation

    rows: list[tuple[str, Conversation | str | None, bool]] = []
    rows.append(("+ New conversation", _NEW_CONVERSATION, False))
    for group_label, convs in _group_conversations(conversations, resolve_project):
        rows.append((group_label, None, True))
        for conv in convs:
            rel = _relative_time_short(conv.updated_at)
            line = f"  {conv.title}  {conv.turn_count} turns  {rel}"
            rows.append((line, conv, False))

    try:
        return curses.wrapper(_browse_conversations_inner, rows)
    except Exception:
        return None


def _browse_conversations_inner(
    stdscr: curses.window,
    rows: list[tuple[str, object | None, bool]],
) -> object | None:
    from engineering_hub.journaler.conversation_store import Conversation

    _init_colors()
    curses.curs_set(0)
    stdscr.keypad(True)

    selectable = [i for i, (_, entry, is_header) in enumerate(rows) if not is_header]
    cursor = 0
    scroll_offset = 0

    while True:
        stdscr.erase()
        max_y, max_x = stdscr.getmaxyx()
        header_lines = 2
        footer_lines = 2
        list_height = max(1, max_y - header_lines - footer_lines)

        stdscr.attron(curses.color_pair(_CP_HEADER) | curses.A_BOLD)
        stdscr.addnstr(0, 0, " Browse: Conversations", max_x - 1)
        stdscr.attroff(curses.color_pair(_CP_HEADER) | curses.A_BOLD)
        stdscr.addnstr(1, 0, "─" * max_x, max_x)

        if not selectable:
            stdscr.addnstr(header_lines + 1, 2, "(no conversations)", max_x - 3)
        else:
            cursor = max(0, min(cursor, len(selectable) - 1))
            target_row = selectable[cursor]
            if target_row < scroll_offset:
                scroll_offset = target_row
            if target_row >= scroll_offset + list_height:
                scroll_offset = target_row - list_height + 1

            for i in range(list_height):
                vr = scroll_offset + i
                if vr >= len(rows):
                    break
                text, entry, is_header = rows[vr]
                row_y = header_lines + i
                if row_y >= max_y - footer_lines:
                    break
                is_active = vr == selectable[cursor]
                if is_header:
                    attr = curses.color_pair(_CP_CATEGORY) | curses.A_BOLD | curses.A_DIM
                    line = f" ▸ {text.lstrip()}"
                elif is_active:
                    attr = curses.color_pair(_CP_CURSOR) | curses.A_BOLD
                    line = f" >{text}"
                else:
                    attr = curses.color_pair(_CP_FILE)
                    line = text
                try:
                    stdscr.addnstr(row_y, 0, line.ljust(max_x), max_x - 1, attr)
                except curses.error:
                    pass

        footer_y = max_y - footer_lines
        if footer_y > header_lines:
            try:
                stdscr.addnstr(footer_y, 0, "─" * max_x, max_x)
                stdscr.addnstr(
                    footer_y + 1,
                    0,
                    " ↑↓ navigate  Enter select  Esc cancel",
                    max_x - 1,
                    curses.color_pair(_CP_FOOTER),
                )
            except curses.error:
                pass
        stdscr.refresh()

        key = stdscr.getch()
        if key in (27, ord("q")):
            return None
        if key == curses.KEY_UP or key == ord("k"):
            if cursor > 0:
                cursor -= 1
        elif key == curses.KEY_DOWN or key == ord("j"):
            if cursor < len(selectable) - 1:
                cursor += 1
        elif key == curses.KEY_SR:
            cursor = max(0, cursor - _FAST_SCROLL_LINES)
        elif key == curses.KEY_SF:
            cursor = min(len(selectable) - 1, cursor + _FAST_SCROLL_LINES)
        elif key in (curses.KEY_ENTER, 10, 13):
            _, entry, _ = rows[selectable[cursor]]
            if entry == _NEW_CONVERSATION:
                return _NEW_CONVERSATION
            if isinstance(entry, Conversation):
                return entry
        elif key == curses.KEY_HOME:
            cursor = 0
        elif key == curses.KEY_END:
            cursor = max(0, len(selectable) - 1)
