"""Recover from code-engineer failures caused by a missing or unknown project.

``code-engineer`` requires a ``--project`` key into ``code_projects``. When the
delegator runs without one (or with a typo), PiExecutor rejects the task.
Interactive Journaler chat can prompt for a registered name and retry; HTTP
and TUI surfaces append a retry hint instead of blocking on stdin.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass

_UNKNOWN_PROJECT_RE = re.compile(r"Unknown code project '([^']*)'")
_NO_PROJECTS_RE = re.compile(r"no code projects", re.IGNORECASE)
_REGISTERED_RE = re.compile(r"Registered:\s*(.+)$", re.MULTILINE)
_PROJECT_FLAG_RE = re.compile(r"--project\s+\S+", re.IGNORECASE)
_EMPTY_REGISTERED = {"(none configured)", ""}


@dataclass(frozen=True)
class CodeProjectRecovery:
    """A code-engineer failure that the user can fix by naming a project."""

    attempted: str
    registered: tuple[str, ...]
    original_result: str


def detect_unknown_code_project(
    result: str,
    registered: Sequence[str] | None = None,
) -> CodeProjectRecovery | None:
    """Return recovery info when *result* is an unknown/missing project error."""
    match = _UNKNOWN_PROJECT_RE.search(result)
    names: tuple[str, ...]
    if registered is not None:
        names = tuple(str(name) for name in registered)
    else:
        names = _names_from_error(result)
    if match:
        return CodeProjectRecovery(
            attempted=match.group(1),
            registered=names,
            original_result=result,
        )
    if _NO_PROJECTS_RE.search(result):
        return CodeProjectRecovery(
            attempted="",
            registered=names,
            original_result=result,
        )
    return None


def format_recovery_hint(recovery: CodeProjectRecovery) -> str:
    """Plain-text instructions for retrying with ``--project``."""
    listed = (
        ", ".join(f"`{name}`" for name in recovery.registered)
        if recovery.registered
        else "(none)"
    )
    example = recovery.registered[0] if recovery.registered else "myrepo"
    return (
        "\n\ncode-engineer requires `--project <name>` (a key from "
        f"`code_projects`). Registered: {listed}\n"
        "In interactive `journaler chat`, pick a repo, type `n` to register a "
        "new directory, or `s` to create a scratch git workspace.\n"
        f"Or: `/project scratch [name]` · `/project new <name> <path>` · "
        f"`/agent code-engineer <task> --project {example}`"
    )


def attach_project_flag(agent_cmd: str, project: str) -> str:
    """Replace any existing ``--project`` flag and append *project*."""
    stripped = _PROJECT_FLAG_RE.sub("", agent_cmd).strip()
    stripped = re.sub(r"[ \t]+", " ", stripped).strip(" -")
    return f"{stripped} --project {project}"


def resolve_project_choice(
    raw: str, registered: Sequence[str]
) -> str | None:
    """Map user input to a registered project name, or ``None`` if cancelled/invalid.

    Accepts a 1-based index, an exact/case-insensitive name, or ``y``/``yes``
    when exactly one project is registered.
    """
    text = raw.strip()
    if not text:
        return None
    names = list(registered)
    if not names:
        return None
    lowered = text.lower()
    if lowered in {"y", "yes"} and len(names) == 1:
        return names[0]
    if text.isdigit():
        index = int(text) - 1
        if 0 <= index < len(names):
            return names[index]
        return None
    for name in names:
        if name.lower() == lowered:
            return name
    return None


def recover_unknown_code_project(
    *,
    agent_cmd: str,
    result: str,
    registered: Sequence[str],
    run_agent: Callable[[str], str],
    choose_project: Callable[[CodeProjectRecovery], str | None] | None = None,
    on_retry: Callable[[str], None] | None = None,
) -> str:
    """Append a retry hint, or interactively pick a project and re-run.

    When *choose_project* is ``None`` (HTTP / TUI), returns the original result
    plus :func:`format_recovery_hint`. When it is provided (interactive chat),
    the callback may return a registered name to retry, or ``None`` to cancel.
    """
    recovery = detect_unknown_code_project(result, registered)
    if recovery is None:
        return result
    hinted = result.rstrip() + format_recovery_hint(recovery)
    if choose_project is None:
        return hinted
    chosen = choose_project(recovery)
    if not chosen:
        return hinted + "\n\nCancelled. Re-run with `--project <name>` when ready."
    if on_retry is not None:
        on_retry(chosen)
    return run_agent(attach_project_flag(agent_cmd, chosen))


def _names_from_error(result: str) -> tuple[str, ...]:
    match = _REGISTERED_RE.search(result)
    if not match:
        return ()
    raw = match.group(1).strip()
    if raw in _EMPTY_REGISTERED:
        return ()
    return tuple(part.strip() for part in raw.split(",") if part.strip())
