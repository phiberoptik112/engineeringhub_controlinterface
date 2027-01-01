"""Command bodies for ``engineering-hub vault ...``.

Kept free of rich/pydantic so they can be tested without the full app
installed.  ``cli.py`` resolves settings and passes plain values in.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import date
from pathlib import Path

from engineering_hub.llm.answers import ask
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


def _model_index(
    roam_dir: Path, backend_factory: object, out: Printer
) -> tuple[VaultIndex, VaultIndex]:
    """Build the index a model job may read, plus the full index.

    When *backend_factory* is a cloud model profile, notes marked private
    (``llm_privacy`` tags or folders) are left out of the first index so they
    never reach the cloud.  Local models and the global provider see everything.
    """
    from engineering_hub.llm.profiles import guard_index

    full = VaultIndex.build(roam_dir)
    index, dropped = guard_index(full, backend_factory)
    if dropped:
        out(f"Cloud model: leaving out {len(dropped)} private note(s).")
    return index, full


def _private_miss(full: VaultIndex, query: str) -> str:
    """Why a query found nothing in the guarded index, when it was private."""
    note = full.find(query)
    if note is None:
        return f"no note matches {query!r} (try a path, ID, title or alias)"
    return (
        f"{note.path} is marked private, so it can't go to a cloud model. "
        "Pick a local profile with --model."
    )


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
    index, full_index = _model_index(roam_dir, backend_factory, out)
    note = index.find(note_query)
    if note is None:
        out(f"Error: {_private_miss(full_index, note_query)}")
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
            answer = ask(
                backend, system_prompt, user_message, response_tokens,
                lambda raw: parse_review_response(raw, index, note, ctx).parsed,
            )
        except Exception as exc:  # backend errors vary by provider
            out(f"Error: model call failed: {exc}")
            return 1
        result = parse_review_response(answer.text, index, note, ctx)
        org_path, _ = write_review(ctx, result, out_dir, model_label=model_label)
        status = "" if result.parsed else " (model output not parseable; raw text kept)"
        out(
            f"  {len(result.suggestions)} suggestions, {len(result.dropped)} dropped"
            f"{status}{answer.note}"
        )
        out(f"  Review: {org_path}")
    if dry_run:
        out("Dry run: no model called, nothing written to your notes.")
    return 0


# --------------------------------------------------------------------------- post-mortems


def run_postmortem_new(
    roam_dir: Path,
    title: str,
    *,
    kind: str,
    event_date: str | None,
    org: str = "",
    keywords: list[str] | None = None,
    link_queries: list[str] | None = None,
    out_dir: Path | None = None,
    quick: bool = False,
    print_only: bool = False,
    out: Printer = print,
) -> int:
    """Create a post-mortem note from the template.  Never overwrites a file."""
    from engineering_hub.vault.postmortem import (
        parse_date,
        postmortem_filename,
        render_postmortem_note,
    )

    roam_dir = Path(roam_dir).expanduser()
    when = parse_date(event_date) if event_date else date.today()
    if when is None:
        out(f"Error: could not read a YYYY-MM-DD date from {event_date!r}")
        return 1
    links: list[tuple[str, str]] = []
    if link_queries:
        if not roam_dir.is_dir():
            out(f"Error: roam directory not found: {roam_dir}")
            return 1
        index = VaultIndex.build(roam_dir)
        for q in link_queries:
            note = index.find(q)
            if note is None or not note.node_id:
                out(f"Error: no note with an ID matches {q!r}")
                return 1
            links.append((note.node_id, note.display_title))
    try:
        text = render_postmortem_note(
            title,
            kind=kind,
            event_date=when,
            org=org,
            keywords=keywords,
            links=links,
            quick=quick,
        )
    except ValueError as exc:
        out(f"Error: {exc}")
        return 1
    if print_only:
        out(text)
        return 0
    dest_dir = Path(out_dir).expanduser() if out_dir else roam_dir / "postmortems"
    dest = dest_dir / postmortem_filename(title, when)
    if dest.exists():
        out(f"Error: {dest} already exists; nothing written")
        return 1
    dest_dir.mkdir(parents=True, exist_ok=True)
    with dest.open("x", encoding="utf-8") as fh:  # "x": fail rather than overwrite
        fh.write(text)
    out(f"Post-mortem note created: {dest}")
    return 0


def run_postmortem_list(
    roam_dir: Path,
    *,
    pending_only: bool = False,
    outcome_after_days: int = 14,
    today: date | None = None,
    out: Printer = print,
) -> int:
    """List post-mortems, or only the ones that are due for writing up.

    With ``pending_only`` the exit code is 0 when nothing is due and 3 when
    something is, so a cron or launchd job can decide whether to nudge.
    """
    from engineering_hub.vault.postmortem import collect_postmortems, pending_postmortems

    roam_dir = Path(roam_dir).expanduser()
    if not roam_dir.is_dir():
        out(f"Error: roam directory not found: {roam_dir}")
        return 1
    index = VaultIndex.build(roam_dir)
    pms = collect_postmortems(index, limit=0)
    today = today or date.today()
    if pending_only:
        due = pending_postmortems(pms, today, outcome_after_days=outcome_after_days)
        if not due:
            out("No post-mortems due.")
            return 0
        out(f"{len(due)} post-mortem(s) due:")
        for pm, reason in due:
            out(f"- {pm.title} ({pm.path}): {reason}")
        return 3
    if not pms:
        out("No post-mortem notes found (tag :postmortem: or a POSTMORTEM_KIND property).")
        return 0
    for pm in pms:
        when = pm.event_date.isoformat() if pm.event_date else "????-??-??"
        felt = f"felt {pm.felt}/5" if pm.felt is not None else "felt ?"
        filled = sum(1 for n in pm.sections)
        out(
            f"{when}  {pm.kind:<12} {pm.title}  ({felt}, outcome {pm.outcome}, "
            f"{filled} sections, {len(pm.open_actions)} open actions)  {pm.path}"
        )
    return 0


def run_postmortem_draft(
    roam_dir: Path,
    title: str,
    *,
    kind: str,
    event_date: str,
    start: str | None,
    end: str | None,
    terms: list[str],
    org: str = "",
    prep_queries: list[str] | None = None,
    out_dir: Path,
    backend_factory: Callable[[], CompletionBackend] | None,
    prompts_dir: Path | None = None,
    max_context_tokens: int = 12_000,
    response_tokens: int = 4_000,
    dry_run: bool = False,
    prompt_out: Path | None = None,
    model_label: str = "",
    out: Printer = print,
) -> int:
    """Draft a post-mortem from journal entries around an event, into *out_dir*."""
    from datetime import timedelta

    from engineering_hub.vault.postmortem import (
        DEFAULT_DRAFT_PROMPT,
        DRAFT_PROMPT_FILENAME,
        build_draft_context,
        load_prompt,
        parse_date,
        parse_draft_response,
        postmortem_filename,
        render_draft_message,
        render_draft_note,
    )

    roam_dir = Path(roam_dir).expanduser()
    if not roam_dir.is_dir():
        out(f"Error: roam directory not found: {roam_dir}")
        return 1
    when = parse_date(event_date)
    if when is None:
        out(f"Error: could not read a YYYY-MM-DD date from {event_date!r}")
        return 1
    d_start = parse_date(start) if start else when - timedelta(days=14)
    d_end = parse_date(end) if end else when + timedelta(days=14)
    if d_start is None or d_end is None:
        out("Error: --from and --to must be YYYY-MM-DD dates")
        return 1
    index, full_index = _model_index(roam_dir, backend_factory, out)
    prep_notes = []
    for q in prep_queries or []:
        note = index.find(q)
        if note is None:
            out(f"Error: {_private_miss(full_index, q)}")
            return 1
        prep_notes.append(note)
    try:
        ctx = build_draft_context(
            index,
            title=title,
            kind=kind,
            event_date=when,
            start=d_start,
            end=d_end,
            terms=terms,
            prep_notes=prep_notes,
            max_tokens=max_context_tokens,
        )
    except ValueError as exc:
        out(f"Error: {exc}")
        return 1
    out(
        f"Drafting post-mortem for {title!r} from {len(ctx.excerpts)} journal entries "
        f"({d_start} to {d_end}), ~{ctx.approx_tokens} tokens in"
    )
    system_prompt = load_prompt(prompts_dir, DRAFT_PROMPT_FILENAME, DEFAULT_DRAFT_PROMPT)
    user_message = render_draft_message(ctx)
    if dry_run:
        if prompt_out is not None:
            dest = Path(prompt_out).expanduser()
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(f"SYSTEM:\n{system_prompt}\n\nUSER:\n{user_message}\n", encoding="utf-8")
            out(f"  Prompt written to {dest}")
        for j in ctx.excerpts:
            out(f"  {j.day}  {j.hits} matching lines  {j.path}")
        out("Dry run: no model called, nothing written.")
        return 0
    if backend_factory is None:
        out("Error: no LLM backend configured")
        return 1
    try:
        answer = ask(
            backend_factory(), system_prompt, user_message, response_tokens,
            lambda raw: parse_draft_response(raw, ctx).parsed,
        )
    except Exception as exc:  # backend errors vary by provider
        out(f"Error: model call failed: {exc}")
        return 1
    result = parse_draft_response(answer.text, ctx)
    text = render_draft_note(ctx, result, org=org, model_label=model_label)
    out_dir = Path(out_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_dir / postmortem_filename(title, when)
    n = 2
    while dest.exists():
        dest = out_dir / postmortem_filename(f"{title} {n}", when)
        n += 1
    dest.write_text(text, encoding="utf-8")
    status = "" if result.parsed else " (model output not parseable; raw text kept)"
    out(
        f"  {len(result.sections)} sections drafted, {len(result.unverified_quotes)} quotes "
        f"to check{status}{answer.note}"
    )
    out(f"  Draft: {dest}")
    out("  Check it, then move it into your vault (for example postmortems/) to keep it.")
    return 0


def run_postmortem_patterns(
    roam_dir: Path,
    *,
    out_dir: Path,
    backend_factory: Callable[[], CompletionBackend] | None,
    prompts_dir: Path | None = None,
    kind: str | None = None,
    since: str | None = None,
    limit: int = 12,
    max_context_tokens: int = 12_000,
    response_tokens: int = 4_000,
    dry_run: bool = False,
    prompt_out: Path | None = None,
    model_label: str = "",
    out: Printer = print,
) -> int:
    """Look for patterns across post-mortems; write a report.  Never edits notes."""
    from engineering_hub.vault.postmortem import (
        DEFAULT_PATTERNS_PROMPT,
        PATTERNS_PROMPT_FILENAME,
        build_patterns_context,
        collect_postmortems,
        load_prompt,
        parse_date,
        parse_patterns_response,
        render_patterns_message,
        write_patterns_report,
    )

    roam_dir = Path(roam_dir).expanduser()
    if not roam_dir.is_dir():
        out(f"Error: roam directory not found: {roam_dir}")
        return 1
    since_d = parse_date(since) if since else None
    if since and since_d is None:
        out("Error: --since must be a YYYY-MM-DD date")
        return 1
    index, _ = _model_index(roam_dir, backend_factory, out)
    pms = collect_postmortems(index, kind=kind, since=since_d, limit=limit)
    if not pms:
        out("No post-mortem notes found. Create one with: vault postmortem new \"<title>\"")
        return 1
    try:
        ctx = build_patterns_context(index, pms, max_tokens=max_context_tokens)
    except ValueError as exc:
        out(f"Error: {exc}")
        return 1
    journals = sum(len(b.journals) for b in ctx.bundles)
    out(
        f"Looking across {len(pms)} post-mortem(s) and {journals} journal excerpts, "
        f"~{ctx.approx_tokens} tokens in" + (" (trimmed to fit)" if ctx.trimmed else "")
    )
    if len(pms) < 2:
        out("  Only one post-mortem: the report can hold observations but no cross-event patterns.")
    system_prompt = load_prompt(prompts_dir, PATTERNS_PROMPT_FILENAME, DEFAULT_PATTERNS_PROMPT)
    user_message = render_patterns_message(ctx)
    if dry_run:
        if prompt_out is not None:
            dest = Path(prompt_out).expanduser()
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(f"SYSTEM:\n{system_prompt}\n\nUSER:\n{user_message}\n", encoding="utf-8")
            out(f"  Prompt written to {dest}")
        out("Dry run: no model called, nothing written.")
        return 0
    if backend_factory is None:
        out("Error: no LLM backend configured")
        return 1
    try:
        answer = ask(
            backend_factory(), system_prompt, user_message, response_tokens,
            lambda raw: parse_patterns_response(raw, ctx, index).parsed,
        )
    except Exception as exc:  # backend errors vary by provider
        out(f"Error: model call failed: {exc}")
        return 1
    result = parse_patterns_response(answer.text, ctx, index)
    org_path, _ = write_patterns_report(
        ctx, result, out_dir, model_label=model_label, roam_root=index.root
    )
    status = "" if result.parsed else " (model output not parseable; raw text kept)"
    out(
        f"  {len(result.patterns)} patterns, {len(result.observations)} single-event "
        f"observations, {len(result.dropped)} dropped{status}{answer.note}"
    )
    out(f"  Report: {org_path}")
    return 0


# --------------------------------------------------------------------------- link suggestions


def run_link_suggest(
    roam_dir: Path,
    *,
    out_dir: Path,
    backend_factory: Callable[[], CompletionBackend] | None,
    note_queries: list[str] | None = None,
    kinds: list[str] | None = None,
    since: str | None = None,
    until: str | None = None,
    limit: int = 10,
    include_linked: bool = False,
    redo: bool = False,
    include_journal_targets: bool = False,
    n_candidates: int = 12,
    max_links: int = 5,
    min_words: int = 15,
    use_model: bool = True,
    prompts_dir: Path | None = None,
    max_context_tokens: int = 8_000,
    response_tokens: int = 4_000,
    dry_run: bool = False,
    prompt_out: Path | None = None,
    model_label: str = "",
    out: Printer = print,
) -> int:
    """Propose links for unlinked notes and write one review file.  Never edits notes.

    One model call per note, each sized to *max_context_tokens*.  With
    ``use_model=False`` the keyword candidates are proposed directly.
    """
    from datetime import datetime

    from engineering_hub.vault.links import (
        LinkRun,
        NoteLinkResult,
        TermStats,
        build_link_context,
        heuristic_result,
        load_link_prompt,
        parse_link_response,
        previously_suggested,
        render_link_message,
        select_notes,
        write_link_review,
    )
    from engineering_hub.vault.postmortem import parse_date

    roam_dir = Path(roam_dir).expanduser()
    if not roam_dir.is_dir():
        out(f"Error: roam directory not found: {roam_dir}")
        return 1
    since_d = parse_date(since) if since else None
    until_d = parse_date(until) if until else None
    if (since and since_d is None) or (until and until_d is None):
        out("Error: --since and --until must be YYYY-MM-DD dates")
        return 1
    if max_context_tokens < 2_000:
        out("Error: --max-context-tokens must be at least 2000")
        return 1

    index, full_index = _model_index(roam_dir, backend_factory, out)
    stats = TermStats(index)
    out_dir = Path(out_dir).expanduser()

    if note_queries:
        notes = []
        for q in note_queries:
            note = index.find(q)
            if note is None:
                out(f"Error: {_private_miss(full_index, q)}")
                return 1
            notes.append(note)
        available = len(notes)
    else:
        skip = set() if redo else previously_suggested(out_dir)
        common = dict(
            kinds=kinds,
            since=since_d,
            until=until_d,
            include_linked=include_linked,
            min_words=min_words,
            skip_paths=skip,
        )
        everything = select_notes(index, limit=0, **common)
        available = len(everything)
        notes = everything[:limit] if limit > 0 else everything
        if not notes:
            what = "notes" if include_linked else "unlinked notes"
            extra = " not covered by an earlier run (use --redo to include them)" if skip else ""
            out(f"No {what} with at least {min_words} words found{extra}.")
            return 0
        scope = "notes" if include_linked else "unlinked notes"
        kinds_label = ", ".join(kinds) if kinds else "all kinds"
        out(
            f"{available} {scope} ({kinds_label}) to go"
            + (f", {len(skip)} covered by earlier runs" if skip else "")
            + f"; this run takes the newest {len(notes)}."
        )

    backend = None
    if use_model and not dry_run:
        if backend_factory is None:
            out("Error: no LLM backend configured (or use --no-llm)")
            return 1
        backend = backend_factory()
    system_prompt = load_link_prompt(prompts_dir)

    run = LinkRun(
        model_label=model_label if use_model else "",
        max_context_tokens=max_context_tokens,
        candidates_per_note=n_candidates,
        max_links=max_links,
        started_at=datetime.now(),
        notes_selected=len(notes),
    )
    results: list[NoteLinkResult] = []
    note_lines: dict[str, list[str]] = {}
    org_path: Path | None = None
    failed = False
    for i, note in enumerate(notes, 1):
        ctx = build_link_context(
            index,
            stats,
            note,
            n_candidates=n_candidates,
            max_links=max_links,
            max_tokens=max_context_tokens,
            include_journals=include_journal_targets,
        )
        out(
            f"  [{i}/{len(notes)}] {note.path}: {len(ctx.candidates)} candidates, "
            f"~{ctx.approx_tokens} tokens in" + (" (long note, excerpted)" if ctx.excerpted else "")
        )
        if dry_run:
            if prompt_out is not None and ctx.candidates:
                dest = Path(prompt_out).expanduser()
                if len(notes) > 1:
                    dest = dest.with_name(f"{dest.stem}-{i}{dest.suffix or '.txt'}")
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(
                    f"SYSTEM:\n{system_prompt}\n\nUSER:\n{render_link_message(ctx)}\n",
                    encoding="utf-8",
                )
                out(f"    Prompt written to {dest}")
            continue
        note_on = ""
        if not ctx.candidates or backend is None:
            result = heuristic_result(ctx)
        else:
            try:
                answer = ask(
                    backend, system_prompt, render_link_message(ctx), response_tokens,
                    lambda raw: parse_link_response(raw, ctx, note).parsed,
                )
            except Exception as exc:  # backend errors vary by provider
                out(f"Error: model call failed on {note.path}: {exc}")
                failed = True
                break
            result = parse_link_response(answer.text, ctx, note)
            note_on = answer.note
        results.append(result)
        note_lines[note.path] = note.lines
        status = "" if result.parsed else " (model output not parseable; raw text kept)"
        out(f"    {len(result.suggestions)} links proposed{status}{note_on}")
        # Rewrite after every note so a long local run keeps what it has done.
        org_path, _ = write_link_review(run, results, out_dir, note_lines=note_lines)

    if dry_run:
        out("Dry run: no model called, nothing written.")
        return 0
    if org_path is not None:
        total = sum(len(r.suggestions) for r in results)
        out(f"{total} links proposed for {len(results)} notes. Review: {org_path}")
        out(f"Tick the ones you want, then run: engineering-hub vault links accepted {org_path}")
    return 1 if failed else 0


def run_links_accepted(roam_dir: Path, review_path: Path, *, out: Printer = print) -> int:
    """Print the ticked links in a review file, grouped by note, ready to paste."""
    from engineering_hub.vault.links import read_accepted

    roam_dir = Path(roam_dir).expanduser()
    review_path = Path(review_path).expanduser()
    if not review_path.is_file():
        out(f"Error: review file not found: {review_path}")
        return 1
    if not roam_dir.is_dir():
        out(f"Error: roam directory not found: {roam_dir}")
        return 1
    accepted = read_accepted(review_path)
    if not accepted:
        out("No links ticked yet. Tick a checkbox (C-c C-c), save the file and run this again.")
        return 0
    index = VaultIndex.build(roam_dir)
    by_note: dict[str, list] = {}
    for a in accepted:
        by_note.setdefault(a.note_path, []).append(a)
    to_paste = done = missing = 0
    for note_path, links in by_note.items():
        note = index.notes.get(note_path)
        if note is None:
            out(f"{note_path}: note not found in the vault any more; skipped")
            missing += len(links)
            continue
        lines: list[str] = []
        already: list[str] = []
        for a in links:
            owner = index.ids.get(a.target_id)
            if owner is None:
                lines.append(f"  (ID {a.target_id} no longer in the vault: {a.label})")
                missing += 1
                continue
            target = index.notes[owner[0]]
            if target.path in index.out_links.get(note_path, ()):
                already.append(target.display_title)
                done += 1
                continue
            lines.append(f"  [[id:{a.target_id}][{target.display_title}]]")
            to_paste += 1
        out(f"{note_path}")
        for line in lines:
            out(line)
        if already:
            out(f"  (already linked: {', '.join(already)})")
    out(
        f"{to_paste} links to paste into {len(by_note)} notes"
        + (f", {done} already in place" if done else "")
        + (f", {missing} no longer resolvable" if missing else "")
        + "."
    )
    return 0


def run_librarian(
    roam_dir: Path,
    *,
    out_dir: Path,
    backend_factory: Callable[[], CompletionBackend] | None,
    topics: list[str] | None = None,
    since: str | None = None,
    until: str | None = None,
    days: int = 2,
    limit: int = 5,
    redo: bool = False,
    max_passages: int = 8,
    min_score: float = 8.0,
    use_model: bool = True,
    prompts_dir: Path | None = None,
    max_context_tokens: int = 8_000,
    response_tokens: int = 4_000,
    dry_run: bool = False,
    prompt_out: Path | None = None,
    model_label: str = "",
    digest_dir: Path | None = None,
    today: date | None = None,
    out: Printer = print,
) -> int:
    """Brief your newest journal topics with what the vault already holds.  Never edits notes.

    Topics come from journal days in the window (default: the last *days* days
    up to *today*), or from *topics* given on the command line.  One model call
    per topic, each sized to *max_context_tokens*.  Writes one org file plus a
    JSON sidecar to *out_dir*, and appends a short digest for the Journaler
    under *digest_dir* when given.
    """
    from datetime import datetime, timedelta

    from engineering_hub.vault.librarian import (
        LibrarianRun,
        Library,
        TopicBrief,
        adhoc_topic,
        build_brief_context,
        digest_path,
        extract_topics,
        heuristic_brief,
        is_unchanged,
        load_briefed,
        load_librarian_prompt,
        parse_brief_response,
        render_brief_message,
        render_digest,
        save_briefed,
        write_briefs,
    )
    from engineering_hub.vault.postmortem import parse_date

    roam_dir = Path(roam_dir).expanduser()
    if not roam_dir.is_dir():
        out(f"Error: roam directory not found: {roam_dir}")
        return 1
    if max_context_tokens < 2_000:
        out("Error: --max-context-tokens must be at least 2000")
        return 1
    today = today or date.today()
    until_d = parse_date(until) if until else today
    if since:
        since_d = parse_date(since)
    else:
        since_d = until_d - timedelta(days=max(1, days) - 1) if until_d else None
    if since_d is None or until_d is None:
        out("Error: --since and --until must be YYYY-MM-DD dates")
        return 1
    if since_d > until_d:
        out("Error: --since is after --until")
        return 1

    index, _ = _model_index(roam_dir, backend_factory, out)
    out_dir = Path(out_dir).expanduser()
    briefed = {} if redo else load_briefed(out_dir)

    run = LibrarianRun(
        started_at=datetime.now(),
        since=None if topics else since_d,
        until=None if topics else until_d,
        model_label=model_label if use_model else "",
        max_context_tokens=max_context_tokens,
    )
    if topics:
        todo = [adhoc_topic(t) for t in topics if t.strip()]
        # A topic you typed is about today; leave the window's journals in.
        exclude: set[str] = set()
    else:
        found = extract_topics(index, since=since_d, until=until_d)
        run.topics_found = len(found)
        fresh = [t for t in found if not is_unchanged(t, briefed)]
        run.topics_skipped = len(found) - len(fresh)
        todo = fresh[:limit] if limit > 0 else fresh
        if not todo:
            if not found:
                out(f"No topics in journal days {since_d} to {until_d}.")
            else:
                out(
                    f"No new topics: all {len(found)} were briefed already"
                    " (use --redo to brief them again)."
                )
            return 0
        # The window's own journal days are the present, not the past.
        exclude = {
            rel
            for rel, note in index.notes.items()
            if note.journal_date and since_d <= note.journal_date <= until_d
        }
        out(
            f"{len(found)} topics in journal days {since_d} to {until_d}"
            + (
                f", {run.topics_skipped} unchanged since their last brief"
                if run.topics_skipped
                else ""
            )
            + f"; this run briefs {len(todo)}."
        )

    library = Library(index)
    backend = None
    if use_model and not dry_run:
        if backend_factory is None:
            out("Error: no LLM backend configured (or use --no-llm)")
            return 1
        backend = backend_factory()
    system_prompt = load_librarian_prompt(prompts_dir)

    briefs: list[TopicBrief] = []
    org_path: Path | None = None
    failed = False
    for i, topic in enumerate(todo, 1):
        hits = library.search(
            topic,
            exclude_paths=exclude | set(topic.source_paths),
            before=None if topics else since_d,
            limit=max_passages,
            min_score=min_score,
        )
        ctx = build_brief_context(
            topic, hits, max_tokens=max_context_tokens, system_prompt=system_prompt
        )
        out(
            f"  [{i}/{len(todo)}] {topic.title}: {len(ctx.hits)} past passages, "
            f"~{ctx.approx_tokens} tokens in" + (" (trimmed to fit)" if ctx.trimmed else "")
        )
        if dry_run:
            if prompt_out is not None:
                dest = Path(prompt_out).expanduser()
                if len(todo) > 1:
                    dest = dest.with_name(f"{dest.stem}-{i}{dest.suffix or '.txt'}")
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(
                    f"SYSTEM:\n{system_prompt}\n\nUSER:\n{render_brief_message(ctx)}\n",
                    encoding="utf-8",
                )
                out(f"    Prompt written to {dest}")
            continue
        note_on = ""
        if backend is None or not ctx.hits:
            brief = heuristic_brief(ctx)
        else:
            try:
                answer = ask(
                    backend, system_prompt, render_brief_message(ctx), response_tokens,
                    lambda raw: parse_brief_response(raw, ctx).parsed,
                )
            except Exception as exc:  # backend errors vary by provider
                out(f"Error: model call failed on {topic.title!r}: {exc}")
                failed = True
                break
            brief = parse_brief_response(answer.text, ctx)
            note_on = answer.note
        briefs.append(brief)
        status = "" if brief.parsed else " (model output not parseable; passages listed instead)"
        out(
            f"    {len(brief.references)} past notes, {len(brief.decisions)} decisions, "
            f"{len(brief.lessons)} lessons{status}{note_on}"
        )
        if not topics and brief.parsed:
            briefed[topic.key] = {
                "fingerprint": topic.fingerprint(),
                "briefed": run.started_at.isoformat(timespec="seconds"),
            }
        # Rewrite after every topic so a long local run keeps what it has done.
        org_path, _ = write_briefs(run, briefs, out_dir, vault_root=index.root)
        if not topics:
            save_briefed(out_dir, briefed)

    if dry_run:
        out("Dry run: no model called, nothing written.")
        return 0
    if org_path is not None:
        if digest_dir is not None and briefs:
            path = digest_path(digest_dir, run.started_at.date())
            digest = render_digest(briefs, run.started_at)
            if path.exists():
                old = path.read_text(encoding="utf-8")
                digest = old.rstrip() + "\n\n" + digest.split("\n", 2)[-1]
                digest = digest[-6_000:]
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(digest, encoding="utf-8")
        out(f"{len(briefs)} topic briefs written: {org_path}")
    return 1 if failed else 0
