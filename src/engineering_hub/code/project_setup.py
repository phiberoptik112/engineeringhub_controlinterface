"""Create, register, and persist local code-engineer projects.

Used by interactive Journaler recovery (new / scratch) and the ``/project``
slash command. Overlay entries live in ``code_projects.local.yaml`` next to
``config.yaml`` so the main file's comments are left alone.
"""

from __future__ import annotations

import logging
import re
import subprocess
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from engineering_hub.code.project_registry import CodeProject, CodeProjectError

logger = logging.getLogger(__name__)

CODE_PROJECTS_OVERLAY_NAME = "code_projects.local.yaml"

_SCRATCH_README = """# {name}

Journaler scratch workspace for drafting scripts and ideas.
Created for the code-engineer agent. Work runs on a review branch; nothing is
merged to this repo's default branch automatically.
"""

_SCRATCH_GITIGNORE = """__pycache__/
*.pyc
.venv/
.ehub-pi/
.DS_Store
"""


def slugify_project_id(raw: str) -> str:
    """Return a ``code_projects`` key: lowercase, hyphenated, non-empty."""
    slug = re.sub(r"[^a-z0-9]+", "-", raw.strip().lower()).strip("-")
    return slug or "scratch"


def unique_project_id(base: str, taken: Sequence[str]) -> str:
    """Return *base* or ``base-2``, ``base-3``, … until it is free."""
    taken_set = {str(name) for name in taken}
    if base not in taken_set:
        return base
    n = 2
    while f"{base}-{n}" in taken_set:
        n += 1
    return f"{base}-{n}"


def default_scratch_name(now: datetime | None = None) -> str:
    stamp = (now or datetime.now()).strftime("%Y%m%d")
    return f"scratch-{stamp}"


def overlay_path_for_config(config_path: Path | None, workspace_dir: Path) -> Path:
    """Path of the overlay file merged over ``config.yaml`` ``code_projects``."""
    if config_path is not None:
        return config_path.expanduser().resolve().parent / CODE_PROJECTS_OVERLAY_NAME
    return workspace_dir.expanduser().resolve() / CODE_PROJECTS_OVERLAY_NAME


def load_code_projects_overlay(overlay_path: Path) -> dict[str, dict[str, Any]]:
    """Load overlay mappings; empty dict when missing or invalid."""
    if not overlay_path.exists():
        return {}
    try:
        raw = yaml.safe_load(overlay_path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        logger.warning("Failed to parse %s: %s", overlay_path, exc)
        return {}
    if not isinstance(raw, dict):
        return {}
    out: dict[str, dict[str, Any]] = {}
    for name, cfg in raw.items():
        if isinstance(cfg, dict):
            out[str(name)] = dict(cfg)
    return out


def upsert_code_project_overlay(
    overlay_path: Path,
    project: CodeProject,
) -> Path:
    """Insert or replace *project* in the overlay YAML and return the path."""
    overlay_path.parent.mkdir(parents=True, exist_ok=True)
    data = load_code_projects_overlay(overlay_path)
    entry: dict[str, Any] = {
        "path": str(project.path),
        "default_branch": project.default_branch,
    }
    if project.test_cmd:
        entry["test_cmd"] = project.test_cmd
    data[project.name] = entry
    header = (
        "# Written by Engineering Hub (journaler /project and code-engineer recovery).\n"
        "# Merged over config.yaml code_projects on load. Safe to edit.\n"
    )
    body = yaml.safe_dump(
        data, default_flow_style=False, sort_keys=True, allow_unicode=True
    )
    overlay_path.write_text(header + body, encoding="utf-8")
    return overlay_path


def attach_code_project(
    project: CodeProject,
    *,
    settings: Any,
    delegator: Any | None,
    config_path: Path | None,
    workspace_dir: Path,
) -> Path:
    """Register *project* on the live delegator/settings and persist the overlay.

    Returns the overlay path that was written.
    """
    if delegator is not None and hasattr(delegator, "register_code_project"):
        delegator.register_code_project(project, settings=settings)
    else:
        projects = getattr(settings, "code_projects", None)
        if projects is None:
            settings.code_projects = {}
            projects = settings.code_projects
        projects[project.name] = {
            "path": str(project.path),
            "default_branch": project.default_branch,
        }
    overlay = overlay_path_for_config(config_path, workspace_dir)
    return upsert_code_project_overlay(overlay, project)


def current_branch(repo: Path) -> str:
    """Return HEAD's branch name, or ``main`` if it cannot be determined."""
    result = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "--abbrev-ref", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    name = (result.stdout or "").strip()
    if name and name != "HEAD":
        return name
    return "main"


def has_commits(repo: Path) -> bool:
    result = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "--verify", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    return result.returncode == 0


def init_git_repo(path: Path, *, commit_message: str) -> None:
    """``git init -b main`` (fallback: ``git init``), then an initial commit."""
    path.mkdir(parents=True, exist_ok=True)
    inited = subprocess.run(
        ["git", "init", "-b", "main"],
        cwd=path,
        capture_output=True,
        text=True,
        check=False,
    )
    if inited.returncode != 0:
        subprocess.run(
            ["git", "init"],
            cwd=path,
            capture_output=True,
            text=True,
            check=True,
        )
    _ensure_local_git_identity(path)
    subprocess.run(
        ["git", "add", "-A"],
        cwd=path,
        capture_output=True,
        text=True,
        check=True,
    )
    committed = subprocess.run(
        ["git", "commit", "-m", commit_message],
        cwd=path,
        capture_output=True,
        text=True,
        check=False,
    )
    if committed.returncode != 0:
        subprocess.run(
            ["git", "commit", "--allow-empty", "-m", commit_message],
            cwd=path,
            capture_output=True,
            text=True,
            check=True,
        )


def prepare_existing_project(
    name: str,
    path: Path,
    *,
    git_init: bool = False,
    taken_names: Sequence[str] = (),
) -> CodeProject:
    """Validate *path* and return a :class:`CodeProject`, initializing git if asked."""
    slug = unique_project_id(slugify_project_id(name), taken_names)
    resolved = path.expanduser().resolve()
    if not resolved.exists():
        raise CodeProjectError(f"Path does not exist: {resolved}")
    if not resolved.is_dir():
        raise CodeProjectError(f"Not a directory: {resolved}")
    git_dir = resolved / ".git"
    if not git_dir.exists():
        if not git_init:
            raise CodeProjectError(
                f"{resolved} is not a git repository. "
                "Re-run with --git-init (or confirm in chat) to initialize."
            )
        init_git_repo(resolved, commit_message=f"Initial commit for {slug}")
    elif not has_commits(resolved):
        _ensure_local_git_identity(resolved)
        subprocess.run(
            ["git", "add", "-A"],
            cwd=resolved,
            capture_output=True,
            text=True,
            check=True,
        )
        subprocess.run(
            ["git", "commit", "--allow-empty", "-m", f"Initial commit for {slug}"],
            cwd=resolved,
            capture_output=True,
            text=True,
            check=True,
        )
    project = CodeProject(
        name=slug,
        path=resolved,
        default_branch=current_branch(resolved),
    )
    project.validate()
    return project


def create_scratch_project(
    *,
    scratch_root: Path,
    name: str | None,
    taken_names: Sequence[str],
) -> CodeProject:
    """Create a git scratch directory under *scratch_root* and return it."""
    root = scratch_root.expanduser().resolve()
    existing_dirs = [p.name for p in root.iterdir()] if root.exists() else []
    slug = unique_project_id(
        slugify_project_id(name or default_scratch_name()),
        list(taken_names) + existing_dirs,
    )
    dest = root / slug
    dest.mkdir(parents=True, exist_ok=False)
    (dest / "README.md").write_text(
        _SCRATCH_README.format(name=slug), encoding="utf-8"
    )
    (dest / ".gitignore").write_text(_SCRATCH_GITIGNORE, encoding="utf-8")
    init_git_repo(dest, commit_message=f"Initial scratch workspace ({slug})")
    project = CodeProject(
        name=slug,
        path=dest,
        default_branch=current_branch(dest),
    )
    project.validate()
    return project


def scratch_root_for(workspace_dir: Path) -> Path:
    """Default scratch parent: ``{workspace_dir}/scratch``."""
    return workspace_dir.expanduser().resolve() / "scratch"


def _ensure_local_git_identity(repo: Path) -> None:
    """Set a local user.name/email when the repo has none, so the first commit works."""
    email = subprocess.run(
        ["git", "-C", str(repo), "config", "user.email"],
        capture_output=True,
        text=True,
        check=False,
    )
    if (email.stdout or "").strip():
        return
    subprocess.run(
        ["git", "-C", str(repo), "config", "user.email", "journaler@local"],
        capture_output=True,
        text=True,
        check=True,
    )
    subprocess.run(
        ["git", "-C", str(repo), "config", "user.name", "Journaler"],
        capture_output=True,
        text=True,
        check=True,
    )
