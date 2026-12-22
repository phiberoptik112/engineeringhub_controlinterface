"""Tests for Journaler file browser listing and search helpers."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from engineering_hub.journaler.file_browser import (
    _clamp_to_floor,
    _display_system_path,
    _format_created_at,
    _scan_directory,
    _search_loadable_files,
)


def test_scan_directory_includes_hidden_dirs_and_supported_dotfiles(
    tmp_path: Path,
) -> None:
    hidden_dir = tmp_path / ".config"
    hidden_dir.mkdir()
    hidden_org = tmp_path / ".notes.org"
    hidden_org.write_text("* Hidden note\n", encoding="utf-8")
    visible_md = tmp_path / "visible.md"
    visible_md.write_text("# Visible\n", encoding="utf-8")
    unsupported_hidden = tmp_path / ".secret"
    unsupported_hidden.write_text("ignore me\n", encoding="utf-8")

    entries = _scan_directory(tmp_path, tmp_path, frozenset({".md", ".org"}))

    names = [entry.name for entry in entries]
    assert ".config/" in names
    assert ".notes.org" in names
    assert "visible.md" in names
    assert ".secret" not in names

    hidden_entry = next(entry for entry in entries if entry.name == ".notes.org")
    assert hidden_entry.size == len("* Hidden note\n")
    assert hidden_entry.created_at is not None


def test_scan_directory_shows_parent_when_floor_is_above(tmp_path: Path) -> None:
    child = tmp_path / "notes"
    child.mkdir()
    (child / "note.md").write_text("# Note\n", encoding="utf-8")

    entries = _scan_directory(child, Path("/"), frozenset({".md"}))

    assert entries[0].name == "../"
    assert entries[0].is_dir
    assert entries[0].path == child.parent
    assert "note.md" in [entry.name for entry in entries]


def test_scan_directory_omits_parent_at_floor(tmp_path: Path) -> None:
    (tmp_path / "note.md").write_text("# Note\n", encoding="utf-8")

    entries = _scan_directory(tmp_path, tmp_path, frozenset({".md"}))

    assert all(entry.name != "../" for entry in entries)
    assert "note.md" in [entry.name for entry in entries]


def test_clamp_to_floor_stops_at_filesystem_root(tmp_path: Path) -> None:
    floor = Path("/")
    assert _clamp_to_floor(tmp_path, floor) == tmp_path.resolve()
    assert _clamp_to_floor(Path("/"), floor) == Path("/").resolve()


def test_display_system_path_uses_tilde_under_home(monkeypatch, tmp_path: Path) -> None:
    home = tmp_path / "home"
    home.mkdir()
    nested = home / "docs"
    nested.mkdir()
    monkeypatch.setattr(Path, "home", lambda: home)

    assert _display_system_path(home) == "~"
    assert _display_system_path(nested) == "~/docs"
    assert _display_system_path(tmp_path) == str(tmp_path.resolve())


def test_format_created_at_uses_iso_date() -> None:
    created_at = datetime(2024, 1, 2, 9, 30).timestamp()

    assert _format_created_at(created_at) == "2024-01-02"
    assert _format_created_at(None) == "-"


def test_search_loadable_files_searches_home_relative_paths(tmp_path: Path) -> None:
    hidden_dir = tmp_path / ".config"
    hidden_dir.mkdir()
    hidden_note = hidden_dir / ".meeting.org"
    hidden_note.write_text("* Meeting\n", encoding="utf-8")
    report = tmp_path / "Project Report.md"
    report.write_text("# Report\n", encoding="utf-8")
    ignored = tmp_path / "meeting.bin"
    ignored.write_text("ignore me\n", encoding="utf-8")

    meeting_results = _search_loadable_files(
        tmp_path,
        "meeting",
        frozenset({".md", ".org"}),
        limit=10,
    )
    report_results = _search_loadable_files(
        tmp_path,
        "project report",
        frozenset({".md", ".org"}),
        limit=10,
    )

    assert [entry.name for entry in meeting_results] == [".config/.meeting.org"]
    assert meeting_results[0].path == hidden_note
    assert [entry.path for entry in report_results] == [report]


def test_search_loadable_files_honors_limit(tmp_path: Path) -> None:
    for index in range(3):
        (tmp_path / f"file-{index}.md").write_text("# Match\n", encoding="utf-8")

    results = _search_loadable_files(
        tmp_path,
        "file",
        frozenset({".md"}),
        limit=2,
    )

    assert len(results) == 2
