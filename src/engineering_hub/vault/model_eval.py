"""``vault eval``: run the same note review on several model profiles, side by side.

Each note gets one review per profile from the *same* context, so the answers
can be compared fairly.  Answers are labelled A, B, C… in a shuffled order per
note so you can judge them blind; the key is at the end of the file.

Writes ``<out_dir>/eval-<timestamp>.org`` and a ``.json`` sidecar with, per
cell: parsed or not, suggestions kept and dropped, seconds, tokens and cost.
Never edits your notes.  A private note is never sent to a cloud profile.
"""

from __future__ import annotations

import json
import random
import string
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from engineering_hub.vault.index import VaultIndex
from engineering_hub.vault.review import (
    DEFAULT_MAX_CONTEXT_TOKENS,
    DEFAULT_RESPONSE_TOKENS,
    _org_escape,
    _sug_heading,
    build_review_context,
    load_system_prompt,
    parse_review_response,
    render_user_message,
)

Printer = Callable[[str], None]


@dataclass
class EvalCell:
    model: str
    label: str = ""
    status: str = "ok"  # ok | error | skipped_private
    parsed: bool = False
    kept: int = 0
    dropped: int = 0
    seconds: float = 0.0
    prompt_tokens: int = 0
    output_tokens: int = 0
    tokens_estimated: bool = False
    cost_usd: float = 0.0
    answered_by: str = ""  # differs from model when a fallback answered
    summary: str = ""
    suggestions: list[str] = field(default_factory=list)
    error: str = ""


@dataclass
class EvalNote:
    path: str
    title: str
    approx_tokens: int
    cells: list[EvalCell] = field(default_factory=list)


def _is_cloud(factory: Any) -> bool:
    profile = getattr(factory, "profile", None)
    return bool(profile is not None and profile.is_cloud)


def run_model_eval(
    roam_dir: Path,
    note_queries: list[str],
    *,
    models: dict[str, Callable[[], Any]],
    out_dir: Path,
    prompts_dir: Path | None = None,
    max_context_tokens: int = DEFAULT_MAX_CONTEXT_TOKENS,
    response_tokens: int = DEFAULT_RESPONSE_TOKENS,
    seed: int | None = None,
    now: datetime | None = None,
    clock: Callable[[], float] = time.monotonic,
    out: Printer = print,
) -> int:
    roam_dir = Path(roam_dir).expanduser()
    if not roam_dir.is_dir():
        out(f"Error: roam directory not found: {roam_dir}")
        return 1
    if len(models) < 1:
        out("Error: give at least one model profile with --models")
        return 1
    if not note_queries:
        out("Error: give at least one --note")
        return 1

    index = VaultIndex.build(roam_dir)
    notes = []
    for q in note_queries:
        note = index.find(q)
        if note is None:
            out(f"Error: no note matches {q!r} (try a path, ID, title or alias)")
            return 1
        notes.append(note)

    system_prompt = load_system_prompt(prompts_dir)
    rng = random.Random(seed)
    backends: dict[str, Any] = {}
    results: list[EvalNote] = []

    for note in notes:
        # Cloud profiles must not see private neighbours either, so build the
        # context from the guarded index the strictest profile would get.
        guarded, note_private = index, False
        privacy = next((f.privacy for f in models.values() if getattr(f, "privacy", None)), None)
        if privacy is not None and any(_is_cloud(f) for f in models.values()):
            guarded, _ = privacy.filter_index(index)
            note_private = privacy.is_private(note)
        # A private note is reviewed by local models only, with its full context.
        ctx_index = index if note_private else guarded
        ctx = build_review_context(ctx_index, note, max_tokens=max_context_tokens)
        user_message = render_user_message(ctx)
        en = EvalNote(path=note.path, title=note.display_title, approx_tokens=ctx.approx_tokens)
        out(f"{note.path}: ~{ctx.approx_tokens} tokens in, {len(models)} model(s)")

        order = list(models)
        rng.shuffle(order)
        for i, name in enumerate(order):
            factory = models[name]
            cell = EvalCell(model=name, label=string.ascii_uppercase[i % 26])
            if note_private and _is_cloud(factory):
                cell.status = "skipped_private"
                out(f"  {name}: skipped, note is private and this is a cloud model")
                en.cells.append(cell)
                continue
            try:
                backend = backends.get(name) or factory()
                backends[name] = backend
                start = clock()
                raw = backend.complete(system_prompt, user_message, response_tokens)
                cell.seconds = round(clock() - start, 2)
            except Exception as exc:  # provider errors vary
                cell.status = "error"
                cell.error = str(exc)[:300]
                out(f"  {name}: error: {cell.error}")
                en.cells.append(cell)
                continue
            result = parse_review_response(raw, index, note, ctx)
            usage = getattr(backend, "last_usage", None) or {}
            cell.parsed = result.parsed
            cell.kept = len(result.suggestions)
            cell.dropped = len(result.dropped)
            cell.prompt_tokens = int(usage.get("prompt_tokens") or 0)
            cell.output_tokens = int(usage.get("output_tokens") or 0)
            cell.tokens_estimated = bool(usage.get("estimated", False))
            cell.cost_usd = float(usage.get("cost_usd") or 0.0)
            cell.answered_by = str(getattr(backend, "used", name))
            cell.summary = result.summary
            cell.suggestions = [
                f"{_sug_heading(s)}: {s.rationale}".strip() for s in result.suggestions
            ]
            if not result.parsed:
                cell.summary = (result.raw or "")[:2000]
            out(
                f"  {name}: {cell.kept} kept, {cell.dropped} dropped, "
                f"{'parsed' if cell.parsed else 'NOT parsed'}, {cell.seconds}s"
            )
            en.cells.append(cell)
        results.append(en)

    when = now or datetime.now()
    out_dir = Path(out_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"eval-{when.strftime('%Y%m%d-%H%M%S')}"
    org_path = out_dir / f"{stem}.org"
    json_path = out_dir / f"{stem}.json"
    org_path.write_text(render_eval_org(results, list(models), when), encoding="utf-8")
    json_path.write_text(
        json.dumps(
            {
                "generated_at": when.isoformat(timespec="seconds"),
                "models": list(models),
                "max_context_tokens": max_context_tokens,
                "response_tokens": response_tokens,
                "notes": [asdict(n) for n in results],
                "totals": totals(results),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    out(f"Eval: {org_path}")
    return 0


def totals(results: list[EvalNote]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for n in results:
        for c in n.cells:
            row = out.setdefault(
                c.model,
                {
                    "answered": 0,
                    "parsed": 0,
                    "kept": 0,
                    "dropped": 0,
                    "seconds": 0.0,
                    "cost_usd": 0.0,
                    "errors": 0,
                    "skipped_private": 0,
                },
            )
            if c.status == "error":
                row["errors"] += 1
                continue
            if c.status == "skipped_private":
                row["skipped_private"] += 1
                continue
            row["answered"] += 1
            row["parsed"] += int(c.parsed)
            row["kept"] += c.kept
            row["dropped"] += c.dropped
            row["seconds"] = round(row["seconds"] + c.seconds, 2)
            row["cost_usd"] = round(row["cost_usd"] + c.cost_usd, 6)
    return out


def render_eval_org(results: list[EvalNote], models: list[str], when: datetime) -> str:
    lines = [
        "#+title: Model eval " + when.strftime("%Y-%m-%d %H:%M"),
        "#+filetags: :engineering_hub:eval:",
        "",
        "Same note, same context, one answer per model. Answers are labelled in a "
        "shuffled order per note; judge them before you open the key at the end.",
        "",
    ]
    for n in results:
        lines.append(f"* {_org_escape(n.title)}")
        lines.append(f"  =({n.path}, ~{n.approx_tokens} tokens in)=")
        for c in sorted(n.cells, key=lambda c: c.label):
            lines.append(f"** Answer {c.label}")
            if c.status == "skipped_private":
                lines.append("Skipped: private note, cloud model.")
                continue
            if c.status == "error":
                lines.append(f"Error: {_org_escape(c.error)}")
                continue
            if not c.parsed:
                lines.append("Output could not be parsed; raw text:")
                lines.append("#+begin_example")
                lines.append(_org_escape(c.summary))
                lines.append("#+end_example")
                continue
            lines.append(_org_escape(c.summary) or "(no summary)")
            for s in c.suggestions:
                lines.append(f"- {_org_escape(s)}")
            if c.dropped:
                lines.append(f"- ({c.dropped} suggestion(s) dropped as invalid)")
        lines.append("")
    lines.append("* Key and numbers")
    lines.append(":PROPERTIES:")
    lines.append(":VISIBILITY: folded")
    lines.append(":END:")
    for n in results:
        lines.append(f"** {_org_escape(n.title)}")
        for c in sorted(n.cells, key=lambda c: c.label):
            fb = (
                f", answered by {c.answered_by}"
                if c.answered_by and c.answered_by != c.model
                else ""
            )
            est = " (estimated)" if c.tokens_estimated else ""
            lines.append(
                f"- {c.label} = {c.model}: {c.status}, "
                f"{'parsed' if c.parsed else 'not parsed'}, {c.kept} kept, {c.dropped} dropped, "
                f"{c.seconds}s, {c.prompt_tokens}/{c.output_tokens} tokens{est}, "
                f"${c.cost_usd:.4f}{fb}"
            )
    lines.append("** Totals")
    lines.append("| model | answered | parsed | kept | dropped | seconds | cost $ |")
    lines.append("|-")
    for m, r in totals(results).items():
        lines.append(
            f"| {m} | {r['answered']} | {r['parsed']} | {r['kept']} | {r['dropped']} "
            f"| {r['seconds']} | {r['cost_usd']:.4f} |"
        )
    return "\n".join(lines) + "\n"
