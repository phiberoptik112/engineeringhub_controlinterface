"""Parse ``/load`` slash-command arguments, including paths with spaces."""

from __future__ import annotations

import shlex
from dataclasses import dataclass
from pathlib import Path

_USAGE = "Usage: /load <path> [-r]"
_RECURSIVE_FLAGS = frozenset({"-r", "--recursive"})
_QUOTE_PAIRS = (
    ('"', '"'),
    ("'", "'"),
    ("\u201c", "\u201d"),
    ("\u2018", "\u2019"),
)


@dataclass(frozen=True)
class LoadSlashArgs:
    path: Path
    recursive: bool


def parse_load_slash(raw: str) -> LoadSlashArgs:
    """Parse ``/load <path> [-r]``.

    Quoted paths use POSIX ``shlex`` rules. Unquoted paths that contain
    spaces are reconstructed by joining leftover non-flag tokens. Soft
    line wraps in pasted commands are collapsed so a path is not split
    across physical lines.
    """
    collapsed = "".join(raw.splitlines())
    try:
        tokens = shlex.split(collapsed.strip(), posix=True)
    except ValueError as exc:
        raise ValueError(str(exc)) from exc

    if not tokens or tokens[0].lower() != "/load":
        raise ValueError(_USAGE)

    recursive = False
    path_tokens: list[str] = []
    for token in tokens[1:]:
        if token in _RECURSIVE_FLAGS:
            recursive = True
            continue
        path_tokens.append(token)

    if not path_tokens:
        raise ValueError(_USAGE)

    path_str = _strip_wrapping_quotes(" ".join(path_tokens)).strip()
    if not path_str:
        raise ValueError(_USAGE)
    return LoadSlashArgs(path=Path(path_str).expanduser(), recursive=recursive)


def _strip_wrapping_quotes(value: str) -> str:
    if len(value) < 2:
        return value
    for left, right in _QUOTE_PAIRS:
        if value.startswith(left) and value.endswith(right):
            return value[len(left) : -len(right)]
    return value
