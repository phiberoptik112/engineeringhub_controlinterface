"""Tests for /load path parsing with spaces and quotes."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest
from rich.console import Console

from engineering_hub.cli import _handle_chat_slash_command
from engineering_hub.journaler.engine import ConversationEngine
from engineering_hub.journaler.load_slash import parse_load_slash


def test_parse_load_quoted_path_with_spaces(tmp_path: Path) -> None:
    target = tmp_path / "Fastly 475 Brannan Acoustical Testing Report.docx"
    raw = f'/load "{target}"'
    parsed = parse_load_slash(raw)
    assert parsed.path == target
    assert parsed.recursive is False


def test_parse_load_unquoted_path_with_spaces(tmp_path: Path) -> None:
    target = tmp_path / "Mobile Documents" / "report.docx"
    parsed = parse_load_slash(f"/load {target}")
    assert parsed.path == target


def test_parse_load_recursive_flag_after_spaced_path(tmp_path: Path) -> None:
    target = tmp_path / "My Project"
    parsed = parse_load_slash(f'/load "{target}" -r')
    assert parsed.path == target
    assert parsed.recursive is True


def test_parse_load_recursive_flag_before_path(tmp_path: Path) -> None:
    target = tmp_path / "notes"
    parsed = parse_load_slash(f"/load -r {target}")
    assert parsed.path == target
    assert parsed.recursive is True


def test_parse_load_escaped_spaces(tmp_path: Path) -> None:
    target = tmp_path / "My File.md"
    parsed = parse_load_slash(f"/load {tmp_path}/My\\ File.md")
    assert parsed.path == target


def test_parse_load_curly_quotes(tmp_path: Path) -> None:
    target = tmp_path / "My File.md"
    parsed = parse_load_slash(f"/load \u201c{target}\u201d")
    assert parsed.path == target


def test_parse_load_usage_without_path() -> None:
    with pytest.raises(ValueError, match="Usage: /load"):
        parse_load_slash("/load")


def test_parse_load_unclosed_quote() -> None:
    with pytest.raises(ValueError, match="No closing quotation"):
        parse_load_slash('/load "/Users/me/My File.md')


def test_parse_load_collapses_wrapped_quoted_path(tmp_path: Path) -> None:
    target = tmp_path / "Fastly 475 Brannan Acoustical Testing Report.docx"
    raw = f'/load "{tmp_path}/Fastly 475 Brannan Aco\nustical Testing Report.docx"'
    parsed = parse_load_slash(raw)
    assert parsed.path == target


def test_handle_chat_load_quoted_path_with_spaces(tmp_path: Path) -> None:
    log_dir = tmp_path / "log"
    log_dir.mkdir()
    engine = ConversationEngine(
        MagicMock(),
        "system",
        log_dir,
        model_context_window=8192,
        max_tokens=512,
    )
    spaced = tmp_path / "Fastly 475 Brannan.md"
    spaced.write_text("acoustic report body", encoding="utf-8")

    console = Console(record=True, width=120)
    _handle_chat_slash_command(f'/load "{spaced}"', engine, console)

    labels = [label for label, _ in engine.list_loaded_files()]
    assert any(spaced.name in label or str(spaced) in label for label in labels)
    assert "File not found" not in console.export_text()
