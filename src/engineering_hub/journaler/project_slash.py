"""Slash command: ``/project`` — list, register, or create code-engineer repos."""

from __future__ import annotations

import shlex
from pathlib import Path
from typing import Any

from engineering_hub.code.project_registry import CodeProjectError
from engineering_hub.code.project_setup import (
    attach_code_project,
    create_scratch_project,
    overlay_path_for_config,
    prepare_existing_project,
    scratch_root_for,
)

_USAGE = (
    "Usage:\n"
    "  `/project` / `/project list` — registered code-engineer repos\n"
    "  `/project new <name> <path> [--git-init]` — register an existing directory\n"
    "  `/project scratch [name]` — create a git scratch dir under `{workspace}/scratch/`\n"
)


def handle_project_slash_command(
    raw: str,
    *,
    settings: Any,
    delegator: Any | None,
    config_path: Path | None,
    workspace_dir: Path,
) -> str:
    """Parse and run ``/project`` subcommands. Returns a user-facing message."""
    try:
        tokens = shlex.split(raw)
    except ValueError as exc:
        return f"Could not parse `/project` command: {exc}"

    if not tokens or tokens[0].lower() != "/project":
        return _USAGE

    sub = tokens[1].lower() if len(tokens) > 1 else "list"
    taken = _taken_names(settings, delegator)

    if sub in {"list", "ls", "status"}:
        return _format_list(settings, delegator, config_path, workspace_dir)

    if sub == "new":
        return _cmd_new(
            tokens[2:],
            settings=settings,
            delegator=delegator,
            config_path=config_path,
            workspace_dir=workspace_dir,
            taken=taken,
        )

    if sub in {"scratch", "s"}:
        name = tokens[2] if len(tokens) > 2 else None
        return _cmd_scratch(
            name,
            settings=settings,
            delegator=delegator,
            config_path=config_path,
            workspace_dir=workspace_dir,
            taken=taken,
        )

    return _USAGE


def _taken_names(settings: Any, delegator: Any | None) -> list[str]:
    names: list[str] = []
    if delegator is not None and hasattr(delegator, "code_project_names"):
        names.extend(delegator.code_project_names())
    projects = getattr(settings, "code_projects", None) or {}
    names.extend(str(k) for k in projects)
    # Preserve order, drop dupes
    seen: set[str] = set()
    out: list[str] = []
    for name in names:
        if name not in seen:
            seen.add(name)
            out.append(name)
    return out


def _format_list(
    settings: Any,
    delegator: Any | None,
    config_path: Path | None,
    workspace_dir: Path,
) -> str:
    projects = dict(getattr(settings, "code_projects", None) or {})
    if not projects:
        overlay = overlay_path_for_config(config_path, workspace_dir)
        return (
            "No code projects registered.\n"
            "Use `/project new <name> <path>` or `/project scratch [name]`.\n"
            f"Chat-created repos are saved to `{overlay}`."
        )
    lines = ["Registered code-engineer projects:"]
    for name in sorted(projects):
        cfg = projects[name] or {}
        path = cfg.get("path", "?")
        branch = cfg.get("default_branch", "main")
        lines.append(f"- `{name}` — {path} (branch `{branch}`)")
    overlay = overlay_path_for_config(config_path, workspace_dir)
    lines.append(f"\nOverlay file: `{overlay}`")
    return "\n".join(lines)


def _cmd_new(
    args: list[str],
    *,
    settings: Any,
    delegator: Any | None,
    config_path: Path | None,
    workspace_dir: Path,
    taken: list[str],
) -> str:
    git_init = False
    parts: list[str] = []
    for token in args:
        if token.lower() in {"--git-init", "--init"}:
            git_init = True
        else:
            parts.append(token)
    if len(parts) < 2:
        return (
            "Usage: `/project new <name> <path> [--git-init]`\n"
            "Example: `/project new latex-office ~/dev/latex-office --git-init`"
        )
    name, path_str = parts[0], parts[1]
    try:
        project = prepare_existing_project(
            name,
            Path(path_str),
            git_init=git_init,
            taken_names=taken,
        )
        overlay = attach_code_project(
            project,
            settings=settings,
            delegator=delegator,
            config_path=config_path,
            workspace_dir=workspace_dir,
        )
    except CodeProjectError as exc:
        return str(exc)
    except Exception as exc:
        return f"Could not register project: {exc}"
    return (
        f"Registered `{project.name}` at `{project.path}` "
        f"(branch `{project.default_branch}`).\n"
        f"Saved to `{overlay}`.\n"
        f"Retry with `/agent code-engineer <task> --project {project.name}`"
    )


def _cmd_scratch(
    name: str | None,
    *,
    settings: Any,
    delegator: Any | None,
    config_path: Path | None,
    workspace_dir: Path,
    taken: list[str],
) -> str:
    try:
        project = create_scratch_project(
            scratch_root=scratch_root_for(workspace_dir),
            name=name,
            taken_names=taken,
        )
        overlay = attach_code_project(
            project,
            settings=settings,
            delegator=delegator,
            config_path=config_path,
            workspace_dir=workspace_dir,
        )
    except CodeProjectError as exc:
        return str(exc)
    except Exception as exc:
        return f"Could not create scratch project: {exc}"
    return (
        f"Created scratch project `{project.name}` at `{project.path}`.\n"
        f"Saved to `{overlay}`.\n"
        f"Retry with `/agent code-engineer <task> --project {project.name}`"
    )
