"""Apply an accepted journal item without stepping on an open Emacs buffer.

Three guards, from strongest to weakest:

1. **Compare before replace.**  The file is read, the change is made in memory,
   and the file is only replaced if its size and mtime are unchanged since the
   read.  The write goes to a temp file next to it and is swapped in with
   ``os.replace``, so a reader never sees half a file.
2. **Emacs edit markers.**  ``.#name`` (lock file, made while a buffer has
   unsaved changes) and ``#name#`` (auto-save file) next to the note mean you
   are mid-edit.  Doom Emacs turns lock files off by default and keeps
   auto-saves in its cache dir, so on Doom these are often absent.
3. **Quiet window.**  Items that apply themselves (``auto_apply``) also wait
   until the file has not been saved for ``quiet_seconds``.  An explicit
   ``director accept`` skips this check, since you are the one asking.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

from engineering_hub.director.queue import (
    KIND_APPEND,
    KIND_NOTE_APPEND,
    KIND_NOTE_CREATE,
    KIND_UPSERT,
    NOTE_KINDS,
    ReviewItem,
)
from engineering_hub.journaler.org_writer import (
    append_under_heading_text,
    ensure_journal_file,
    upsert_section_text,
)

DEFAULT_QUIET_SECONDS = 120


def editor_markers(path: Path) -> list[Path]:
    """Return any Emacs lock or auto-save files that sit next to *path*."""
    path = Path(path)
    candidates = [path.with_name(f".#{path.name}"), path.with_name(f"#{path.name}#")]
    # The lock file is a dangling symlink, so is_symlink() as well as exists().
    return [c for c in candidates if c.is_symlink() or c.exists()]


def busy_reason(
    path: Path,
    *,
    quiet_seconds: float = 0,
    now: float | None = None,
) -> str | None:
    """Why *path* should not be written right now, or None if it is free."""
    markers = editor_markers(path)
    if markers:
        return f"{path.name} has unsaved changes in Emacs ({markers[0].name})"
    if quiet_seconds > 0 and path.exists():
        age = (now if now is not None else time.time()) - path.stat().st_mtime
        if age < quiet_seconds:
            return f"{path.name} was saved {int(age)}s ago; waiting for {int(quiet_seconds)}s of quiet"
    return None


def preview(item: ReviewItem) -> str:
    """What accepting *item* would put in the file, as org text."""
    if item.kind == KIND_UPSERT:
        return f"Replace the body of '* {item.heading}' with:\n\n{item.text.strip()}\n"
    if item.kind == KIND_APPEND:
        return f"Append under '* {item.heading}':\n\n{item.text.strip()}\n"
    if item.kind == KIND_NOTE_CREATE:
        return f"Create this note:\n\n{item.text.strip()}\n"
    if item.kind == KIND_NOTE_APPEND:
        where = f"under '* {item.heading}' in" if item.heading else "to the end of"
        return f"Add {where} the note:\n\n{item.text.strip()}\n"
    return item.text


def _note_text(item: ReviewItem, path: Path, before: str | None) -> tuple[str | None, str]:
    """The note's new text once the vault policy accepts it, else ``(None, why)``."""
    from engineering_hub.vault.policy import PolicyViolation
    from engineering_hub.vault.writer import VaultWriter

    text = item.text.strip("\n") + "\n"
    if before is not None and item.heading:
        text = append_under_heading_text(before, item.heading, text) or ""
    elif before is not None:
        text = before.rstrip("\n") + "\n\n" + text
    try:
        writer = VaultWriter(Path(item.vault_root), actor=item.source, dry_run=True)
        writer.write_text(path, text)
    except (PolicyViolation, ValueError, OSError) as exc:
        return None, f"Not allowed by the vault rules: {exc}"
    return text, ""


def _create_note(item: ReviewItem, path: Path) -> tuple[bool, str]:
    text, why = _note_text(item, path, None)
    if text is None:
        return False, why
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as fh:  # never over an existing note
            fh.write(text)
    except FileExistsError:
        return False, f"{path.name} already exists"
    except OSError as exc:
        return False, f"Could not write {path.name}: {exc}"
    return True, f"Created {path.name} (regenerate INDEX.md to list it)"


def apply_item(
    item: ReviewItem,
    *,
    quiet_seconds: float = 0,
    force: bool = False,
) -> tuple[bool, str]:
    """Write a journal item into its target file.  Returns ``(ok, message)``.

    ``force`` skips the Emacs-marker and quiet checks (never the compare check).
    """
    if item.kind not in (KIND_APPEND, KIND_UPSERT, *NOTE_KINDS):
        return False, f"Item {item.id} is a {item.kind}, not a write"
    if not item.target:
        return False, f"Item {item.id} has no target file"
    path = Path(item.target).expanduser()
    if item.kind in NOTE_KINDS and not item.vault_root:
        return False, f"Item {item.id} does not say which vault it belongs to"
    if item.kind == KIND_NOTE_CREATE:
        return _create_note(item, path)

    if not path.exists():
        if item.create_journal:
            ensure_journal_file(path)
        else:
            return False, f"Target no longer exists: {path}"

    if not force:
        reason = busy_reason(path, quiet_seconds=quiet_seconds)
        if reason:
            return False, reason

    try:
        before = path.stat()
        raw = path.read_text(encoding="utf-8")
    except OSError as exc:
        return False, f"Could not read {path.name}: {exc}"

    if item.kind == KIND_UPSERT:
        new_raw, _ = upsert_section_text(raw, item.heading, item.text)
    elif item.kind == KIND_NOTE_APPEND:
        new_note, why = _note_text(item, path, raw)
        if new_note is None:
            return False, why
        new_raw = new_note
    else:
        maybe = append_under_heading_text(raw, item.heading, item.text)
        if maybe is None:  # pragma: no cover - create_heading_if_missing is True
            return False, f"Heading '* {item.heading}' not found in {path.name}"
        new_raw = maybe

    tmp = path.with_name(f".{path.name}.director-{os.getpid()}.tmp")
    try:
        tmp.write_text(new_raw, encoding="utf-8")
        now = path.stat()
        if (now.st_mtime_ns, now.st_size) != (before.st_mtime_ns, before.st_size):
            tmp.unlink(missing_ok=True)
            return False, f"{path.name} changed while applying; try again"
        try:
            os.chmod(tmp, before.st_mode & 0o777)
        except OSError:
            pass
        os.replace(tmp, path)
    except OSError as exc:
        tmp.unlink(missing_ok=True)
        return False, f"Could not write {path.name}: {exc}"

    if item.kind == KIND_NOTE_APPEND:
        return True, f"Added to {path.name}"
    verb = "Updated" if item.kind == KIND_UPSERT else "Appended to"
    return True, f"{verb} '* {item.heading}' in {path.name}"
