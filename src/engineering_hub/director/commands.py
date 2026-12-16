"""Command bodies for ``engineering-hub director ...``.

Kept free of rich/pydantic so they can be tested without the full app
installed.  ``cli.py`` resolves settings and passes plain values in.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

from engineering_hub.director.apply import apply_item, preview
from engineering_hub.director.jobs import Director, next_run
from engineering_hub.director.queue import (
    ACCEPTED,
    KIND_REPORT,
    REJECTED,
    ReviewItem,
    ReviewQueue,
)

Printer = Callable[[str], None]


def _age(created_at: str, now: datetime) -> str:
    try:
        delta = now - datetime.fromisoformat(created_at)
    except ValueError:
        return "?"
    minutes = int(delta.total_seconds() // 60)
    if minutes < 60:
        return f"{minutes}m"
    if minutes < 48 * 60:
        return f"{minutes // 60}h"
    return f"{minutes // (24 * 60)}d"


def _line(item: ReviewItem, now: datetime) -> str:
    kind = "report" if item.kind == KIND_REPORT else ("auto" if item.auto_apply else "write")
    where = f"  → {item.target_label}" if item.kind != KIND_REPORT else ""
    return f"{item.id[:8]}  {_age(item.created_at, now):>4}  {kind:<6} {item.title}{where}"


def run_queue_list(queue: ReviewQueue, *, history: bool = False, out: Printer = print) -> int:
    now = datetime.now()
    if history:
        items = queue.history()
        if not items:
            out("Nothing resolved yet.")
            return 0
        for item in items:
            out(f"{item.status:<10} {_line(item, now)}" + (f"  ({item.note})" if item.note else ""))
        return 0
    items = queue.pending()
    if not items:
        out("Review queue is empty.")
        return 0
    writes = [i for i in items if i.kind != KIND_REPORT]
    reports = [i for i in items if i.kind == KIND_REPORT]
    if writes:
        out(f"Changes to your notes ({len(writes)}), nothing applied until you accept:")
        for item in writes:
            out("  " + _line(item, now))
            if item.auto_apply and item.note:
                out(f"      waiting: {item.note}")
    if reports:
        out(f"Reports ({len(reports)}):")
        for item in reports:
            out("  " + _line(item, now))
    out("Show one with `director show <id>`; `director accept <id>` or `director reject <id>`.")
    return 0


def run_show(queue: ReviewQueue, item_id: str, *, out: Printer = print) -> int:
    item = queue.get(item_id)
    if item is None:
        out(f"Error: no single pending item matches {item_id!r}")
        return 1
    out(f"{item.id}  from {item.source}  at {item.created_at}")
    out(f"Title: {item.title}")
    if item.target:
        out(f"File:  {item.target}")
    if item.note:
        out(f"Note:  {item.note}")
    out("")
    out(preview(item) if item.kind != KIND_REPORT else (item.text or "(open the file above)"))
    return 0


def _select(queue: ReviewQueue, ids: list[str], all_items: bool, reports_only: bool, out: Printer):
    if all_items or reports_only:
        items = queue.pending()
        return [i for i in items if i.kind == KIND_REPORT] if reports_only else items
    chosen: list[ReviewItem] = []
    for raw in ids:
        item = queue.get(raw)
        if item is None:
            out(f"Error: no single pending item matches {raw!r}")
            continue
        chosen.append(item)
    return chosen


def run_accept(
    queue: ReviewQueue,
    ids: list[str],
    *,
    all_items: bool = False,
    reports_only: bool = False,
    force: bool = False,
    out: Printer = print,
) -> int:
    """Apply journal writes and mark reports read.  Exit 1 if anything was left."""
    items = _select(queue, ids, all_items, reports_only, out)
    if not items:
        out("Nothing to accept.")
        return 1 if ids else 0
    left = 0
    for item in items:
        if item.kind == KIND_REPORT:
            queue.resolve(item, ACCEPTED, note="read")
            out(f"{item.id[:8]}: marked read ({Path(item.target).name if item.target else item.title})")
            continue
        ok, msg = apply_item(item, force=force)
        if ok:
            queue.resolve(item, ACCEPTED, note=msg)
            out(f"{item.id[:8]}: {msg}")
        else:
            item.note = msg
            queue.update(item)
            left += 1
            hint = "" if force else " (save in Emacs and retry, or use --force)"
            out(f"{item.id[:8]}: not applied: {msg}{hint}")
    return 1 if left else 0


def run_reject(
    queue: ReviewQueue,
    ids: list[str],
    *,
    all_items: bool = False,
    reports_only: bool = False,
    reason: str = "",
    out: Printer = print,
) -> int:
    items = _select(queue, ids, all_items, reports_only, out)
    if not items:
        out("Nothing to reject.")
        return 1 if ids else 0
    for item in items:
        queue.resolve(item, REJECTED, note=reason or "rejected")
        out(f"{item.id[:8]}: rejected ({item.title})")
    return 0


def run_status(director: Director, *, out: Printer = print) -> int:
    now = datetime.now()
    counts = director.queue.counts()
    out(
        f"Review queue: {counts['journal']} change(s) to review, "
        f"{counts['auto']} approved waiting for a free file, {counts['report']} report(s)"
    )
    out(f"Vault: {director.roam_dir}")
    out("Jobs:")
    for spec in director.specs:
        last = director.state.last_run(spec.name)
        rec = director.state.job_record(spec.name)
        nxt = next_run(spec, last, now)
        state = "off" if not spec.enabled else (
            "due now" if nxt == now else f"next {nxt:%a %b %d %H:%M}" if nxt else "?"
        )
        llm = " (LLM)" if spec.uses_llm else ""
        if spec.uses_llm and spec.options.get("model"):
            llm = f" ({spec.options['model']})"
        last_s = f"last {last:%b %d %H:%M} {'ok' if rec.get('ok') else 'FAILED'}" if last else "never run"
        out(f"  {spec.name:<22}{llm:<6} {spec.describe():<26} {last_s:<26} {state}")
        if rec.get("summary"):
            out(f"      {rec['summary']}")
    return 0


def run_loop(
    director: Director,
    *,
    tick_minutes: float = 5,
    out: Printer = print,
    sleep: Callable[[float], None] = time.sleep,
    max_ticks: int | None = None,
) -> int:
    """Run due jobs every *tick_minutes* until interrupted."""
    out(f"Director running; checking every {tick_minutes:g} min. Ctrl-C to stop.")
    ticks = 0
    try:
        while max_ticks is None or ticks < max_ticks:
            director.run(out=lambda s: out(f"[{datetime.now():%H:%M}] {s}") if s != "No jobs due." else None)
            ticks += 1
            if max_ticks is not None and ticks >= max_ticks:
                break
            sleep(tick_minutes * 60)
    except KeyboardInterrupt:
        out("Director stopped.")
    return 0
