"""Tests for code-engineer project setup (new repo / scratch) and /project."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from engineering_hub.code.project_setup import (
    CODE_PROJECTS_OVERLAY_NAME,
    attach_code_project,
    create_scratch_project,
    default_scratch_name,
    load_code_projects_overlay,
    overlay_path_for_config,
    prepare_existing_project,
    slugify_project_id,
    unique_project_id,
    upsert_code_project_overlay,
)
from engineering_hub.config.settings import Settings
from engineering_hub.journaler.project_slash import handle_project_slash_command


def test_slugify_and_unique() -> None:
    assert slugify_project_id("Latex Office") == "latex-office"
    assert unique_project_id("scratch", ["scratch", "scratch-2"]) == "scratch-3"
    assert default_scratch_name(datetime(2026, 8, 28)) == "scratch-20260828"


def test_overlay_roundtrip(tmp_path: Path) -> None:
    config = tmp_path / "config.yaml"
    config.write_text("workspace:\n  dir: .\n", encoding="utf-8")
    overlay = overlay_path_for_config(config, tmp_path)
    assert overlay.name == CODE_PROJECTS_OVERLAY_NAME

    from engineering_hub.code.project_registry import CodeProject

    project = CodeProject(name="demo", path=tmp_path / "demo", default_branch="main")
    upsert_code_project_overlay(overlay, project)
    loaded = load_code_projects_overlay(overlay)
    assert loaded["demo"]["path"] == str(tmp_path / "demo")
    assert loaded["demo"]["default_branch"] == "main"


def test_settings_merges_overlay(tmp_path: Path) -> None:
    config = tmp_path / "config.yaml"
    config.write_text(
        "code_projects:\n  hub:\n    path: /tmp/hub\n    default_branch: main\n",
        encoding="utf-8",
    )
    overlay = tmp_path / CODE_PROJECTS_OVERLAY_NAME
    overlay.write_text(
        "scratch-x:\n  path: /tmp/scratch-x\n  default_branch: main\n",
        encoding="utf-8",
    )
    settings = Settings.from_yaml(config)
    assert "hub" in settings.code_projects
    assert "scratch-x" in settings.code_projects
    assert settings.code_projects["scratch-x"]["path"] == "/tmp/scratch-x"


def test_create_scratch_and_prepare_existing(tmp_path: Path) -> None:
    scratch = create_scratch_project(
        scratch_root=tmp_path / "scratch",
        name="latex-office",
        taken_names=[],
    )
    assert scratch.name == "latex-office"
    assert (scratch.path / "README.md").is_file()
    assert (scratch.path / ".git").exists()

    other = tmp_path / "existing"
    other.mkdir()
    (other / "notes.md").write_text("idea\n", encoding="utf-8")
    registered = prepare_existing_project(
        "existing-notes", other, git_init=True, taken_names=[scratch.name]
    )
    assert registered.name == "existing-notes"
    assert (registered.path / ".git").exists()


def test_project_slash_scratch_and_list(tmp_path: Path) -> None:
    settings = Settings(workspace_dir=tmp_path, code_projects={})
    out = handle_project_slash_command(
        "/project scratch latex-draft",
        settings=settings,
        delegator=None,
        config_path=tmp_path / "config.yaml",
        workspace_dir=tmp_path,
    )
    assert "scratch project `latex-draft`" in out
    assert "latex-draft" in settings.code_projects
    listed = handle_project_slash_command(
        "/project list",
        settings=settings,
        delegator=None,
        config_path=tmp_path / "config.yaml",
        workspace_dir=tmp_path,
    )
    assert "`latex-draft`" in listed


def test_project_slash_new_git_init(tmp_path: Path) -> None:
    repo = tmp_path / "myrepo"
    repo.mkdir()
    (repo / "app.py").write_text("print(1)\n", encoding="utf-8")
    settings = Settings(workspace_dir=tmp_path, code_projects={})
    out = handle_project_slash_command(
        f"/project new myrepo {repo} --git-init",
        settings=settings,
        delegator=None,
        config_path=tmp_path / "config.yaml",
        workspace_dir=tmp_path,
    )
    assert "Registered `myrepo`" in out
    assert (repo / ".git").exists()


def test_attach_updates_settings(tmp_path: Path) -> None:
    settings = Settings(workspace_dir=tmp_path, code_projects={})
    project = create_scratch_project(
        scratch_root=tmp_path / "scratch",
        name="ideas",
        taken_names=[],
    )
    overlay = attach_code_project(
        project,
        settings=settings,
        delegator=None,
        config_path=tmp_path / "config.yaml",
        workspace_dir=tmp_path,
    )
    assert overlay.exists()
    assert "ideas" in settings.code_projects
