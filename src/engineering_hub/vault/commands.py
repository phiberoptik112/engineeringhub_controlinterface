"""Command bodies for ``engineering-hub vault ...``.

Kept free of rich/pydantic so they can be tested without the full app
installed.  ``cli.py`` resolves settings and passes plain values in.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from engineering_hub.vault.health import compute_health, render_health_markdown, save_snapshot
from engineering_hub.vault.index import VaultIndex
from engineering_hub.vault.review import (
    DEFAULT_MAX_CONTEXT_TOKENS,
    DEFAULT_RESPONSE_TOKENS,
    CompletionBackend,
    build_review_context,
    load_system_prompt,
    parse_review_response,
    render_user_message,
    write_review,
)

Printer = Callable[[str], None]


def run_health(
    roam_dir: Path,
    *,
    json_path: Path | None = None,
    snapshot_dir: Path | None = None,
    top: int = 10,
    out: Printer = print,
) -> int:
    """Print the vault health report; optionally write JSON and a dated snapshot."""
    roam_dir = Path(roam_dir).expanduser()
    if not roam_dir.is_dir():
        out(f"Error: roam directory not found: {roam_dir}")
        return 1
    index = VaultIndex.build(roam_dir)
    health = compute_health(index, top_n=top)
    out(render_health_markdown(health, max_items=top))
    if json_path is not None:
        json_path = Path(json_path).expanduser()
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(health.to_json() + "\n", encoding="utf-8")
        out(f"JSON written to {json_path}")
    if snapshot_dir is not None:
        out(f"Snapshot saved to {save_snapshot(health, snapshot_dir)}")
    return 0


def run_note_review(
    roam_dir: Path,
    note_query: str,
    *,
    out_dir: Path,
    backend_factory: Callable[[], CompletionBackend] | None,
    prompts_dir: Path | None = None,
    heading: str | None = None,
    part: int = 1,
    all_parts: bool = False,
    max_context_tokens: int = DEFAULT_MAX_CONTEXT_TOKENS,
    response_tokens: int = DEFAULT_RESPONSE_TOKENS,
    dry_run: bool = False,
    prompt_out: Path | None = None,
    model_label: str = "",
    out: Printer = print,
) -> int:
    """Review one note with the LLM and write suggestions; never edits the note.

    With ``dry_run`` no model is called: the context is built and its size
    reported (and written to *prompt_out* if given).
    """
    roam_dir = Path(roam_dir).expanduser()
    if not roam_dir.is_dir():
        out(f"Error: roam directory not found: {roam_dir}")
        return 1
    index = VaultIndex.build(roam_dir)
    note = index.find(note_query)
    if note is None:
        out(f"Error: no note matches {note_query!r} (try a path, ID, title or alias)")
        return 1

    try:
        first = build_review_context(
            index, note, heading=heading, part=part, max_tokens=max_context_tokens
        )
    except (LookupError, ValueError) as exc:
        out(f"Error: {exc}")
        return 1

    parts = list(range(1, first.parts + 1)) if all_parts else [part]
    out(f"Reviewing {note.path} ({first.scope.split(', part')[0]})")
    if first.parts > 1 and not all_parts:
        out(
            f"  Note is split into {first.parts} parts to fit ~{max_context_tokens} tokens; "
            f"this run covers part {part}. Use --part N, --heading or --all-parts."
        )

    system_prompt = load_system_prompt(prompts_dir)
    backend = None
    if not dry_run:
        if backend_factory is None:
            out("Error: no LLM backend configured")
            return 1
        backend = backend_factory()

    for p in parts:
        ctx = first if p == first.part else build_review_context(
            index, note, heading=heading, part=p, max_tokens=max_context_tokens
        )
        user_message = render_user_message(ctx)
        out(
            f"  Part {ctx.part}/{ctx.parts}: lines {ctx.start_line + 1}-{ctx.end_line}, "
            f"~{ctx.approx_tokens} tokens in, {len(ctx.neighbours)} linked notes, "
            f"{len(ctx.mentions)} unlinked mentions"
        )
        if dry_run:
            if prompt_out is not None:
                dest = Path(prompt_out).expanduser()
                if len(parts) > 1:
                    dest = dest.with_name(f"{dest.stem}-p{ctx.part}{dest.suffix or '.txt'}")
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(
                    f"SYSTEM:\n{system_prompt}\n\nUSER:\n{user_message}\n", encoding="utf-8"
                )
                out(f"  Prompt written to {dest}")
            continue
        assert backend is not None
        try:
            raw = backend.complete(system_prompt, user_message, response_tokens)
        except Exception as exc:  # backend errors vary by provider
            out(f"Error: model call failed: {exc}")
            return 1
        result = parse_review_response(raw, index, note)
        org_path, _ = write_review(ctx, result, out_dir, model_label=model_label)
        status = "" if result.parsed else " (model output not parseable; raw text kept)"
        out(
            f"  {len(result.suggestions)} suggestions, {len(result.dropped)} dropped{status}"
        )
        out(f"  Review: {org_path}")
    if dry_run:
        out("Dry run: no model called, nothing written to your notes.")
    return 0
