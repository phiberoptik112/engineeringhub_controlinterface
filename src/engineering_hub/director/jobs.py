"""Scheduled jobs the director runs over the vault, and when they are due.

Jobs: ``vault-health``, ``note-review``, ``postmortem-due``,
``postmortem-patterns``, ``librarian`` (back-references for the newest journal
topics), ``vault-label`` (local privacy labels), ``discuss`` (``@discuss``
questions and your replies to them) and ``hub-suggest`` (what agent coworkers
would add to your hub notes).

A job is one of the existing read-only vault commands run on a timer.  Each
run writes its usual output file outside your notes and drops a ``report``
item in the review queue, so there is one place to see what came in.

Schedules are deliberately simple and survive restarts, because the last run
time is kept in ``director/state.json``:

- ``every: daily`` with ``at: "07:00"`` runs once a day, the first tick after 07:00
- ``every: weekly`` with ``weekday: sun`` and ``at`` runs once a week
- ``every: 6h`` (any number of hours) runs when that long has passed

Run ``engineering-hub director run`` from cron/launchd every 15 minutes, or
leave ``engineering-hub director start`` running; a missed slot (laptop asleep)
runs on the next tick.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any

from engineering_hub.director.queue import KIND_REPORT, ReviewItem, ReviewQueue

logger = logging.getLogger(__name__)

Printer = Callable[[str], None]

JOB_KINDS = (
    "vault-health",
    "note-review",
    "postmortem-due",
    "postmortem-patterns",
    "librarian",
    "vault-label",
    "discuss",
    "hub-suggest",
)
# ``vault-label`` is not here: it only ever uses the labelling model on this machine.
LLM_JOB_KINDS = ("note-review", "postmortem-patterns", "librarian", "discuss", "hub-suggest")
WEEKDAYS = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")
_HOURS_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*h(?:ours?)?\s*$", re.IGNORECASE)

DEFAULT_JOBS: list[dict[str, Any]] = [
    # First, so the jobs after it in the same run see up-to-date labels.
    {"name": "vault-label", "job": "vault-label", "every": "daily", "at": "01:00"},
    {"name": "discuss", "job": "discuss", "every": "daily", "at": "01:30", "per_run": 2},
    {
        "name": "librarian",
        "job": "librarian",
        "every": "daily",
        "at": "06:30",
        "days": 2,
        "topics_per_run": 5,
    },
    {"name": "vault-health", "job": "vault-health", "every": "daily", "at": "07:00"},
    {"name": "postmortem-due", "job": "postmortem-due", "every": "daily", "at": "08:00"},
    {"name": "note-review", "job": "note-review", "every": "daily", "at": "02:00", "notes_per_run": 1},
    {
        "name": "postmortem-patterns",
        "job": "postmortem-patterns",
        "every": "weekly",
        "weekday": "sun",
        "at": "03:00",
    },
    {
        "name": "hub-suggest",
        "job": "hub-suggest",
        "every": "weekly",
        "weekday": "sun",
        "at": "04:00",
        "per_run": 1,
    },
]


# --------------------------------------------------------------------------- specs


@dataclass
class JobSpec:
    name: str
    kind: str
    every: str = "daily"
    at: str = "00:00"
    weekday: str = "sun"
    enabled: bool = True
    options: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "JobSpec":
        data = dict(data)
        kind = str(data.pop("job", data.pop("kind", data.get("name", "")))).strip()
        name = str(data.pop("name", kind)).strip()
        if kind not in JOB_KINDS:
            raise ValueError(f"director job {name!r}: unknown job {kind!r} (one of {', '.join(JOB_KINDS)})")
        spec = cls(
            name=name,
            kind=kind,
            every=str(data.pop("every", "daily")).strip().lower(),
            at=str(data.pop("at", "00:00")).strip(),
            weekday=str(data.pop("weekday", "sun")).strip().lower()[:3],
            enabled=bool(data.pop("enabled", True)),
            options=data,
        )
        spec.validate()
        return spec

    def validate(self) -> None:
        if self.every not in ("daily", "weekly") and not _HOURS_RE.match(self.every):
            raise ValueError(f"director job {self.name!r}: every must be daily, weekly or '<N>h'")
        _parse_at(self.at, self.name)
        if self.every == "weekly" and self.weekday not in WEEKDAYS:
            raise ValueError(f"director job {self.name!r}: weekday must be one of {', '.join(WEEKDAYS)}")

    @property
    def uses_llm(self) -> bool:
        # ``use_model: false`` runs an LLM job on keyword matches alone (librarian).
        return self.kind in LLM_JOB_KINDS and self.options.get("use_model", True) is not False

    def describe(self) -> str:
        if self.every == "daily":
            return f"daily at {self.at}"
        if self.every == "weekly":
            return f"weekly on {self.weekday.title()} at {self.at}"
        return f"every {self.every}"


def load_job_specs(raw: list[dict[str, Any]] | None) -> list[JobSpec]:
    """Build job specs from config (``director.jobs``), or the defaults."""
    specs = [JobSpec.from_dict(d) for d in (raw if raw is not None else DEFAULT_JOBS)]
    names = [s.name for s in specs]
    dupes = {n for n in names if names.count(n) > 1}
    if dupes:
        raise ValueError(f"director jobs: duplicate name(s) {', '.join(sorted(dupes))}")
    return specs


def _parse_at(value: str, name: str = "") -> time:
    try:
        hh, mm = value.split(":", 1)
        return time(int(hh), int(mm))
    except (ValueError, TypeError):
        raise ValueError(f"director job {name!r}: at must be HH:MM, got {value!r}") from None


def last_slot(spec: JobSpec, now: datetime) -> datetime | None:
    """The most recent scheduled moment at or before *now* (None for interval jobs)."""
    at = _parse_at(spec.at, spec.name)
    if spec.every == "daily":
        slot = datetime.combine(now.date(), at)
        return slot if slot <= now else slot - timedelta(days=1)
    if spec.every == "weekly":
        target = WEEKDAYS.index(spec.weekday)
        days_back = (now.weekday() - target) % 7
        slot = datetime.combine(now.date() - timedelta(days=days_back), at)
        return slot if slot <= now else slot - timedelta(days=7)
    return None


def is_due(spec: JobSpec, last_run: datetime | None, now: datetime) -> bool:
    if not spec.enabled:
        return False
    slot = last_slot(spec, now)
    if slot is not None:
        return last_run is None or last_run < slot
    m = _HOURS_RE.match(spec.every)
    hours = float(m.group(1)) if m else 24.0
    return last_run is None or now - last_run >= timedelta(hours=hours)


def next_run(spec: JobSpec, last_run: datetime | None, now: datetime) -> datetime | None:
    """When the job will next be due (now if it is due already)."""
    if not spec.enabled:
        return None
    if is_due(spec, last_run, now):
        return now
    slot = last_slot(spec, now)
    if slot is not None:
        return slot + (timedelta(days=7) if spec.every == "weekly" else timedelta(days=1))
    m = _HOURS_RE.match(spec.every)
    assert last_run is not None
    return last_run + timedelta(hours=float(m.group(1)) if m else 24.0)


# --------------------------------------------------------------------------- state


class DirectorState:
    """Last run per job and which notes were reviewed when (``state.json``)."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path).expanduser()
        self.data: dict[str, Any] = {"jobs": {}, "reviewed_notes": {}}
        if self.path.exists():
            try:
                loaded = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    self.data.update(loaded)
            except (OSError, ValueError):
                logger.warning("Ignoring unreadable director state %s", self.path)

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text(json.dumps(self.data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        tmp.replace(self.path)

    def last_run(self, name: str) -> datetime | None:
        raw = self.data["jobs"].get(name, {}).get("last_run")
        try:
            return datetime.fromisoformat(raw) if raw else None
        except ValueError:
            return None

    def job_record(self, name: str) -> dict[str, Any]:
        return dict(self.data["jobs"].get(name, {}))

    def record(self, name: str, when: datetime, *, ok: bool, summary: str) -> None:
        self.data["jobs"][name] = {
            "last_run": when.isoformat(timespec="seconds"),
            "ok": ok,
            "summary": summary[:300],
        }

    def reviewed_on(self, rel: str) -> date | None:
        raw = self.data["reviewed_notes"].get(rel)
        try:
            return date.fromisoformat(raw) if raw else None
        except ValueError:
            return None

    def mark_reviewed(self, rel: str, day: date) -> None:
        self.data["reviewed_notes"][rel] = day.isoformat()


# --------------------------------------------------------------------------- runners


@dataclass
class JobContext:
    """What a job runner gets: where things are, and how to call the model."""

    roam_dir: Path
    output_dir: Path  # the app's outputs/ dir; jobs write under their usual subfolders
    state_dir: Path  # journaler state dir (health snapshots live here)
    director_state: DirectorState
    now: datetime
    backend_factory: Callable[[], Any] | None = None
    prompts_dir: Path | None = None
    model_label: str = ""
    dry_run: bool = False


@dataclass
class JobResult:
    ok: bool
    summary: str
    reports: list[ReviewItem] = field(default_factory=list)


def _new_files(folder: Path, before: set[Path], pattern: str = "*.org") -> list[Path]:
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.glob(pattern) if p not in before)


def _snapshot(folder: Path, pattern: str = "*.org") -> set[Path]:
    return set(folder.glob(pattern)) if folder.is_dir() else set()


def run_vault_health(spec: JobSpec, ctx: JobContext) -> JobResult:
    from engineering_hub.vault.commands import run_health

    lines: list[str] = []
    stamp = ctx.now.strftime("%Y-%m-%d")
    report_dir = ctx.output_dir / "director"
    json_path = report_dir / f"vault-health-{stamp}.json"
    snapshot_dir = None if ctx.dry_run else ctx.state_dir / "vault_health"
    code = run_health(
        ctx.roam_dir,
        json_path=None if ctx.dry_run else json_path,
        snapshot_dir=snapshot_dir,
        top=int(spec.options.get("top", 10)),
        out=lines.append,
    )
    if code != 0:
        return JobResult(False, " ".join(lines)[:300] or "vault health failed")
    report = "\n".join(line for line in lines if not line.startswith(("JSON written", "Snapshot saved")))
    headline = _health_headline(json_path) if not ctx.dry_run else "dry run"
    if ctx.dry_run:
        return JobResult(True, "would write a vault health report")
    md_path = report_dir / f"vault-health-{stamp}.md"
    md_path.write_text(report + "\n", encoding="utf-8")
    item = ReviewItem(
        kind=KIND_REPORT,
        source=f"director.{spec.name}",
        title=f"Vault health {stamp}: {headline}",
        target=str(md_path),
        text=report[:4000],
    )
    return JobResult(True, headline, [item])


def _health_headline(json_path: Path) -> str:
    try:
        data = json.loads(json_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return "report written"
    return (
        f"{data.get('notes', '?')} notes, {data.get('orphans', '?')} orphans "
        f"({data.get('orphan_pct', 0):.0f}%), {data.get('link_status', {}).get('dead_id', 0)} dead ID links"
    )


def pick_notes_for_review(spec: JobSpec, ctx: JobContext) -> list[str]:
    """Most recently changed notes that were not reviewed lately.

    Journals, agent output and timesheets are skipped (journals are reviewed
    through post-mortems; the others are generated), as are very short notes.
    Options: ``notes_per_run``, ``cooldown_days``, ``min_words``,
    ``skip_kinds``, ``skip_dirs``.
    """
    from engineering_hub.vault.index import VaultIndex

    per_run = int(spec.options.get("notes_per_run", 1))
    cooldown = int(spec.options.get("cooldown_days", 30))
    min_words = int(spec.options.get("min_words", 80))
    skip_kinds = set(spec.options.get("skip_kinds", ["journal", "agent"]))
    skip_dirs = tuple(
        d.rstrip("/") + "/" for d in spec.options.get("skip_dirs", ["timesheets"])
    )
    from engineering_hub.llm.profiles import guard_index

    # A cloud model profile never picks a private note.
    index, _ = guard_index(VaultIndex.build(ctx.roam_dir), ctx.backend_factory)
    today = ctx.now.date()
    candidates = []
    for rel, note in index.notes.items():
        if note.kind in skip_kinds or note.words < min_words or rel.startswith(skip_dirs):
            continue
        seen = ctx.director_state.reviewed_on(rel)
        if seen is not None and (today - seen).days < cooldown:
            continue
        try:
            mtime = note.abs_path.stat().st_mtime
        except OSError:
            continue
        candidates.append((mtime, rel))
    candidates.sort(reverse=True)
    return [rel for _, rel in candidates[:per_run]]


def run_note_review_job(spec: JobSpec, ctx: JobContext) -> JobResult:
    from engineering_hub.vault.commands import run_note_review

    picks = pick_notes_for_review(spec, ctx)
    if not picks:
        return JobResult(True, "no notes due for review")
    if ctx.dry_run:
        return JobResult(True, f"would review: {', '.join(picks)}")
    out_dir = ctx.output_dir / "note-reviews"
    reports: list[ReviewItem] = []
    failures: list[str] = []
    for rel in picks:
        before = _snapshot(out_dir)
        lines: list[str] = []
        code = run_note_review(
            ctx.roam_dir,
            rel,
            out_dir=out_dir,
            backend_factory=ctx.backend_factory,
            prompts_dir=ctx.prompts_dir,
            max_context_tokens=int(spec.options.get("max_context_tokens", 12_000)),
            response_tokens=int(spec.options.get("response_tokens", 2_000)),
            model_label=ctx.model_label,
            out=lines.append,
        )
        if code != 0:
            failures.append(f"{rel}: {lines[-1] if lines else 'failed'}")
            continue
        ctx.director_state.mark_reviewed(rel, ctx.now.date())
        counts = next((ln.strip() for ln in lines if "suggestions" in ln), "")
        for path in _new_files(out_dir, before):
            reports.append(
                ReviewItem(
                    kind=KIND_REPORT,
                    source=f"director.{spec.name}",
                    title=f"Note review: {rel} ({counts or 'done'})",
                    target=str(path),
                    text=_head(path),
                )
            )
    summary = f"reviewed {len(picks) - len(failures)}/{len(picks)}"
    if failures:
        summary += "; " + "; ".join(failures)
    return JobResult(not failures, summary, reports)


def run_postmortem_due_job(spec: JobSpec, ctx: JobContext) -> JobResult:
    from engineering_hub.vault.commands import run_postmortem_list

    lines: list[str] = []
    code = run_postmortem_list(
        ctx.roam_dir,
        pending_only=True,
        outcome_after_days=int(spec.options.get("outcome_after_days", 14)),
        today=ctx.now.date(),
        out=lines.append,
    )
    if code == 0:
        return JobResult(True, "no post-mortems due")
    if code != 3:
        return JobResult(False, " ".join(lines)[:300] or "post-mortem check failed")
    text = "\n".join(lines)
    if ctx.dry_run:
        return JobResult(True, lines[0] if lines else "post-mortems due")
    stamp = ctx.now.strftime("%Y-%m-%d")
    path = ctx.output_dir / "director" / f"postmortems-due-{stamp}.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"# Post-mortems due ({stamp})\n\n{text}\n", encoding="utf-8")
    item = ReviewItem(
        kind=KIND_REPORT,
        source=f"director.{spec.name}",
        title=lines[0] if lines else "Post-mortems due",
        target=str(path),
        text=text,
    )
    return JobResult(True, lines[0] if lines else "post-mortems due", [item])


def run_postmortem_patterns_job(spec: JobSpec, ctx: JobContext) -> JobResult:
    from engineering_hub.vault.commands import run_postmortem_patterns

    out_dir = ctx.output_dir / "postmortem-reviews"
    before = _snapshot(out_dir)
    lines: list[str] = []
    code = run_postmortem_patterns(
        ctx.roam_dir,
        out_dir=out_dir,
        backend_factory=ctx.backend_factory,
        prompts_dir=ctx.prompts_dir,
        kind=spec.options.get("kind"),
        since=spec.options.get("since"),
        limit=int(spec.options.get("limit", 12)),
        max_context_tokens=int(spec.options.get("max_context_tokens", 12_000)),
        response_tokens=int(spec.options.get("response_tokens", 4_000)),
        dry_run=ctx.dry_run,
        model_label=ctx.model_label,
        out=lines.append,
    )
    if code != 0:
        msg = lines[-1] if lines else "failed"
        # Having no post-mortems yet is not a failure of the schedule.
        return JobResult("No post-mortem notes" in msg, msg)
    reports = [
        ReviewItem(
            kind=KIND_REPORT,
            source=f"director.{spec.name}",
            title=f"Post-mortem patterns ({ctx.now:%Y-%m-%d})",
            target=str(path),
            text=_head(path),
        )
        for path in _new_files(out_dir, before)
    ]
    counts = next((ln.strip() for ln in lines if "patterns" in ln and "," in ln), "")
    return JobResult(True, counts or ("dry run" if ctx.dry_run else "report written"), reports)


def run_librarian_job(spec: JobSpec, ctx: JobContext) -> JobResult:
    """Brief the newest journal topics with back-references; one report per topic.

    Options: ``days`` (journal days to read, default 2), ``topics_per_run``
    (5), ``passages`` (8), ``min_score``, ``use_model`` (true),
    ``max_context_tokens`` (8000), ``response_tokens`` (4000).  Topics already
    briefed and unchanged are skipped, so a daily run only briefs what is new.
    """
    from engineering_hub.vault.commands import run_librarian

    out_dir = ctx.output_dir / "librarian"
    before = _snapshot(out_dir, "*.json")
    lines: list[str] = []
    code = run_librarian(
        ctx.roam_dir,
        out_dir=out_dir,
        backend_factory=ctx.backend_factory,
        days=int(spec.options.get("days", 2)),
        limit=int(spec.options.get("topics_per_run", 5)),
        max_passages=int(spec.options.get("passages", 8)),
        min_score=float(spec.options.get("min_score", 8.0)),
        use_model=spec.options.get("use_model", True) is not False,
        prompts_dir=ctx.prompts_dir,
        max_context_tokens=int(spec.options.get("max_context_tokens", 8_000)),
        response_tokens=int(spec.options.get("response_tokens", 4_000)),
        dry_run=ctx.dry_run,
        model_label=ctx.model_label,
        digest_dir=None if ctx.dry_run else ctx.state_dir,
        today=ctx.now.date(),
        out=lines.append,
    )
    if ctx.dry_run:
        return JobResult(code == 0, lines[0] if lines else "dry run")
    reports: list[ReviewItem] = []
    for path in _new_files(out_dir, before, "*.json"):
        if path.name == "briefed.json":
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        org_path = path.with_suffix(".org")
        for brief in data.get("briefs", []):
            topic = brief.get("topic", {})
            n = len(brief.get("passages", []))
            if n == 0:
                continue  # nothing older on it: not worth a queue item
            extras = []
            if brief.get("decisions"):
                extras.append(f"{len(brief['decisions'])} decisions")
            if brief.get("lessons"):
                extras.append(f"{len(brief['lessons'])} lessons")
            detail = ", ".join([f"{n} past notes", *extras])
            reports.append(
                ReviewItem(
                    kind=KIND_REPORT,
                    source=f"director.{spec.name}",
                    title=f"Librarian: {topic.get('title', '?')} ({detail})",
                    target=str(org_path),
                    text=str(brief.get("org", ""))[:4000],
                )
            )
    if code != 0:
        msg = lines[-1] if lines else "librarian failed"
        return JobResult(False, msg, reports)
    first = lines[0] if lines else ""
    if first.startswith(("No topics", "No new topics")):
        return JobResult(True, first)
    return JobResult(True, f"{len(reports)} topic brief(s) with back-references", reports)


def run_vault_label_job(spec: JobSpec, ctx: JobContext) -> JobResult:
    """Label new passages with the local model.  Nothing to do when labels are off."""
    from engineering_hub.vault.cloud_view import _load_settings, labels_on, refresh_labels

    settings = _load_settings()
    if settings is None or not labels_on(settings):
        return JobResult(True, "local labels are off")
    if ctx.dry_run:
        return JobResult(True, "would label new passages")
    ok, summary = refresh_labels(settings, ctx.roam_dir)
    return JobResult(ok, summary)


def run_discuss_job(spec: JobSpec, ctx: JobContext) -> JobResult:
    """Run ``@discuss`` questions and replies; each round is one queue item.

    Options: ``per_run`` (2), ``max_context_tokens`` (8000),
    ``response_tokens`` (4000), ``depth`` (short, standard or deep), ``panel`` (false:
    start with one or two people), ``personas_dir``.
    """
    from engineering_hub.vault import discuss
    from engineering_hub.vault.cloud_view import _load_settings, labels_on, refresh_labels

    settings = _load_settings()
    if settings is not None and labels_on(settings) and not ctx.dry_run:
        refresh_labels(settings, ctx.roam_dir)  # on failure new text stays withheld
    local_factory, local_label = discuss.local_model(settings)
    folder = spec.options.get("personas_dir") or getattr(settings, "journaler_personas_dir", None)
    lines: list[str] = []
    result = discuss.run_discuss(
        ctx.roam_dir,
        state_dir=ctx.state_dir,
        personas=discuss.load_discussion_personas(Path(folder).expanduser() if folder else None),
        backend_factory=ctx.backend_factory,
        local_factory=local_factory,
        model_label=ctx.model_label,
        local_label=local_label,
        limit=int(spec.options.get("per_run", discuss.DEFAULT_LIMIT)),
        dry_run=ctx.dry_run,
        max_context_tokens=int(
            spec.options.get("max_context_tokens", discuss.DEFAULT_MAX_CONTEXT_TOKENS)
        ),
        response_tokens=int(spec.options.get("response_tokens", discuss.DEFAULT_RESPONSE_TOKENS)),
        depth=str(spec.options.get("depth", discuss.DEFAULT_DEPTH)),
        panel=bool(spec.options.get("panel", False)),
        now=ctx.now,
        out=lines.append,
    )
    return JobResult(not result.failed, "; ".join(lines) or "nothing to do", result.items)


def run_hub_suggest_job(spec: JobSpec, ctx: JobContext) -> JobResult:
    """Suggestions for the hub notes with the most new journal passages.

    Options: ``per_run`` (1), ``days`` (90), ``max_context_tokens`` (12000),
    ``response_tokens`` (4000), ``personas_dir``.
    """
    from engineering_hub.vault import discuss, hub_suggest
    from engineering_hub.vault.cloud_view import _load_settings, labels_on, refresh_labels

    settings = _load_settings()
    if settings is not None and labels_on(settings) and not ctx.dry_run:
        refresh_labels(settings, ctx.roam_dir)  # on failure new text stays withheld
    folder = spec.options.get("personas_dir") or getattr(settings, "journaler_personas_dir", None)
    opts = spec.options
    lines: list[str] = []
    result = hub_suggest.run_suggest(
        ctx.roam_dir,
        state_dir=ctx.state_dir,
        out_dir=ctx.output_dir / "hub-suggestions",
        personas=discuss.load_discussion_personas(Path(folder).expanduser() if folder else None),
        backend_factory=ctx.backend_factory,
        model_label=ctx.model_label,
        limit=int(opts.get("per_run", hub_suggest.DEFAULT_LIMIT)),
        days=int(opts.get("days", hub_suggest.DEFAULT_DAYS)),
        dry_run=ctx.dry_run,
        max_context_tokens=int(
            opts.get("max_context_tokens", hub_suggest.DEFAULT_MAX_CONTEXT_TOKENS)
        ),
        response_tokens=int(opts.get("response_tokens", hub_suggest.DEFAULT_RESPONSE_TOKENS)),
        now=ctx.now,
        out=lines.append,
    )
    return JobResult(not result.failed, "; ".join(lines) or "nothing to do", result.items)


def _head(path: Path, chars: int = 4000) -> str:
    try:
        return path.read_text(encoding="utf-8")[:chars]
    except OSError:
        return ""


RUNNERS: dict[str, Callable[[JobSpec, JobContext], JobResult]] = {
    "vault-health": run_vault_health,
    "note-review": run_note_review_job,
    "postmortem-due": run_postmortem_due_job,
    "postmortem-patterns": run_postmortem_patterns_job,
    "librarian": run_librarian_job,
    "vault-label": run_vault_label_job,
    "discuss": run_discuss_job,
    "hub-suggest": run_hub_suggest_job,
}


# --------------------------------------------------------------------------- director


class Director:
    """Runs due jobs, collects their reports, and applies pre-approved writes."""

    def __init__(
        self,
        *,
        specs: list[JobSpec],
        queue: ReviewQueue,
        state: DirectorState,
        roam_dir: Path,
        output_dir: Path,
        state_dir: Path,
        backend_factory: Callable[[], Any] | None = None,
        prompts_dir: Path | None = None,
        model_label: str = "",
        quiet_seconds: float = 120,
        runners: dict[str, Callable[[JobSpec, JobContext], JobResult]] | None = None,
        profiles: Any = None,
    ) -> None:
        self.specs = specs
        self.queue = queue
        self.state = state
        self.roam_dir = Path(roam_dir).expanduser()
        self.output_dir = Path(output_dir).expanduser()
        self.state_dir = Path(state_dir).expanduser()
        self.backend_factory = backend_factory
        self.prompts_dir = prompts_dir
        self.model_label = model_label
        self.quiet_seconds = quiet_seconds
        self.runners = runners or RUNNERS
        # Optional engineering_hub.llm.profiles.ProfileRegistry: a job with
        # ``model: <profile>`` runs on that profile instead of the global provider.
        self.profiles = profiles

    def _model_for(
        self, spec: JobSpec
    ) -> tuple[JobSpec, Callable[[], Any] | None, str, str | None]:
        """Resolve a job's ``model:`` option to ``(spec, factory, label, error)``.

        The profile's ``max_input_tokens`` / ``response_tokens`` become the job's
        ``max_context_tokens`` / ``response_tokens`` unless the job sets them.
        """
        name = spec.options.get("model")
        if not name:
            return spec, self.backend_factory, self.model_label, None
        if self.profiles is None or name not in self.profiles:
            return spec, None, "", f"unknown model profile '{name}'"
        profile = self.profiles.get(name)
        options = dict(spec.options)
        if profile.max_input_tokens and "max_context_tokens" not in options:
            options["max_context_tokens"] = profile.max_input_tokens
        if profile.response_tokens and "response_tokens" not in options:
            options["response_tokens"] = profile.response_tokens
        spec = replace(spec, options=options)
        return spec, self.profiles.factory(name), profile.label, None

    def due(self, now: datetime) -> list[JobSpec]:
        return [s for s in self.specs if is_due(s, self.state.last_run(s.name), now)]

    def apply_ready(self, out: Printer = print) -> int:
        """Apply queued writes you already approved, where the file is free now."""
        from engineering_hub.director.apply import apply_item
        from engineering_hub.director.queue import ACCEPTED

        applied = 0
        for item in self.queue.pending():
            if not item.auto_apply:
                continue
            ok, msg = apply_item(item, quiet_seconds=self.quiet_seconds)
            if ok:
                self.queue.resolve(item, ACCEPTED, note=f"applied automatically: {msg}")
                applied += 1
                out(f"Applied {item.id}: {msg}")
            else:
                item.note = msg
                self.queue.update(item)
        return applied

    def run(
        self,
        now: datetime | None = None,
        *,
        only: list[str] | None = None,
        force: bool = False,
        dry_run: bool = False,
        out: Printer = print,
    ) -> int:
        """Run due jobs (or the named ones).  Returns 0, or 1 if any job failed."""
        now = now or datetime.now()
        if not dry_run:
            self.apply_ready(out=out)

        if only:
            unknown = [n for n in only if n not in {s.name for s in self.specs}]
            if unknown:
                out(f"Error: unknown job(s): {', '.join(unknown)}")
                return 1
            todo = [s for s in self.specs if s.name in only]
        elif force:
            todo = [s for s in self.specs if s.enabled]
        else:
            todo = self.due(now)

        if not todo:
            out("No jobs due.")
            return 0

        failed = 0
        for spec in todo:
            spec, backend_factory, model_label, model_error = self._model_for(spec)
            if spec.uses_llm and model_error:
                out(f"{spec.name}: FAILED: {model_error}")
                failed += 1
                continue
            if spec.uses_llm and backend_factory is None and not dry_run:
                out(f"{spec.name}: skipped, no LLM backend configured")
                continue
            ctx = JobContext(
                roam_dir=self.roam_dir,
                output_dir=self.output_dir,
                state_dir=self.state_dir,
                director_state=self.state,
                now=now,
                backend_factory=backend_factory,
                prompts_dir=self.prompts_dir,
                model_label=model_label,
                dry_run=dry_run,
            )
            try:
                result = self.runners[spec.kind](spec, ctx)
            except Exception as exc:  # one broken job must not stop the rest
                logger.exception("director job %s failed", spec.name)
                result = JobResult(False, f"error: {exc}")
            if not result.ok:
                failed += 1
            queued = 0
            if not dry_run:
                for item in result.reports:
                    self.queue.add(item)
                    queued += 1
                self.state.record(spec.name, now, ok=result.ok, summary=result.summary)
            mark = "ok" if result.ok else "FAILED"
            extra = f", {queued} report(s) queued" if queued else ""
            out(f"{spec.name}: {mark}: {result.summary}{extra}")

        if not dry_run:
            self.state.save()
        return 1 if failed else 0
