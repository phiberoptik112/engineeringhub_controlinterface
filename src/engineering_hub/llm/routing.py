"""Decide when a job leaves the local model for a cloud profile.

The local model stays the front desk: chat, routing and small jobs.  A job goes
to the cloud profile only when it is measurably bigger than the local model
handles well, and only after the privacy, project and spend checks pass::

    llm_routing:
      enabled: true
      local_profile: qwen-122b        # omit to keep the delegator's default
      cloud_profile: deepseek-cloud
      max_local_input_tokens: 32000
      max_local_notes: 20
      max_local_tool_calls: 8
      max_local_output_tokens: 4000
      confirm_above_usd: 0.25         # one-off jobs above this wait for a yes
      run_cap_usd: 0.50
      daily_cap_usd: 1.00
      cloud_projects: []              # client projects allowed to use the cloud

The decision is made from numbers measured before any model call, never from
the local model's own guess.  The local model can still *ask* for the cloud
with an ``ESCALATE:`` line; that adds a reason, and every check still applies.

Only the standard library is imported, so ``engineering-hub route`` works as a
dry run without any model or SDK installed.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from engineering_hub.llm.profiles import CHARS_PER_TOKEN

# Rough extra prompt for the agent's system prompt and tool definitions.
_SYSTEM_PROMPT_TOKENS = 2000

# Starting guesses, overridable in config.  Tool-calling agents re-send the
# conversation on every call; drafting agents write long outputs.
DEFAULT_AGENT_TOOL_CALLS: dict[str, int] = {"blender": 12}
DEFAULT_AGENT_OUTPUT_TOKENS: dict[str, int] = {
    "technical-writer": 6000,
    "latex-writer": 6000,
    "technical-reviewer": 5000,
    "research": 3000,
    "weekly-reviewer": 3000,
}
_DEFAULT_OUTPUT_TOKENS = 2000


@dataclass
class RoutingRules:
    """The ``llm_routing`` block: thresholds, caps and the cloud project list."""

    enabled: bool = False
    local_profile: str | None = None
    cloud_profile: str | None = None
    max_local_input_tokens: int = 32_000
    max_local_notes: int = 20
    max_local_tool_calls: int = 8
    max_local_output_tokens: int = 4_000
    confirm_above_usd: float = 0.25
    run_cap_usd: float = 0.50
    daily_cap_usd: float = 1.00
    cloud_projects: list[str] = field(default_factory=list)
    agent_tool_calls: dict[str, int] = field(default_factory=lambda: dict(DEFAULT_AGENT_TOOL_CALLS))
    agent_output_tokens: dict[str, int] = field(
        default_factory=lambda: dict(DEFAULT_AGENT_OUTPUT_TOKENS)
    )

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> RoutingRules:
        data = dict(data or {})
        out = cls()
        out.enabled = bool(data.get("enabled", bool(data.get("cloud_profile"))))
        for key in ("local_profile", "cloud_profile"):
            if data.get(key):
                setattr(out, key, str(data[key]))
        for key in (
            "max_local_input_tokens",
            "max_local_notes",
            "max_local_tool_calls",
            "max_local_output_tokens",
        ):
            if data.get(key) is not None:
                setattr(out, key, int(data[key]))
        for key in ("confirm_above_usd", "run_cap_usd", "daily_cap_usd"):
            if data.get(key) is not None:
                setattr(out, key, float(data[key]))
        if data.get("cloud_projects") is not None:
            out.cloud_projects = [str(p) for p in data["cloud_projects"] or []]
        for key in ("agent_tool_calls", "agent_output_tokens"):
            if isinstance(data.get(key), dict):
                getattr(out, key).update({str(k): int(v) for k, v in data[key].items()})
        return out

    def project_allowed(self, project: int | str | None) -> bool:
        """True when a job has no client project, or its project is allow-listed."""
        if project is None or str(project).strip() == "":
            return True
        allowed = {str(p).strip().lower() for p in self.cloud_projects}
        return str(project).strip().lower() in allowed


@dataclass
class TaskScope:
    """What a job will cost to run, measured before any model call."""

    agent: str
    input_tokens: int
    notes: int = 0
    tool_calls: int = 0
    output_tokens: int = _DEFAULT_OUTPUT_TOKENS
    project: int | str | None = None
    private_notes: list[str] = field(default_factory=list)
    escalate: bool = False

    @property
    def prompt_tokens_total(self) -> int:
        """Prompt tokens over the whole run: tool loops re-send the conversation."""
        return self.input_tokens * (self.tool_calls + 1)


def estimate_scope(
    rules: RoutingRules,
    agent: str,
    description: str,
    context: str = "",
    *,
    notes: int = 0,
    project: int | str | None = None,
    private_notes: Iterable[str] = (),
    escalate: bool = False,
    tool_calls: int | None = None,
    output_tokens: int | None = None,
) -> TaskScope:
    chars = len(description or "") + len(context or "")
    agent = (agent or "").lower()
    return TaskScope(
        agent=agent,
        input_tokens=chars // CHARS_PER_TOKEN + _SYSTEM_PROMPT_TOKENS,
        notes=int(notes),
        tool_calls=(
            int(tool_calls) if tool_calls is not None else rules.agent_tool_calls.get(agent, 0)
        ),
        output_tokens=(
            int(output_tokens)
            if output_tokens is not None
            else rules.agent_output_tokens.get(agent, _DEFAULT_OUTPUT_TOKENS)
        ),
        project=project,
        private_notes=list(private_notes),
        escalate=escalate,
    )


@dataclass
class RouteDecision:
    """Where a job runs and why."""

    tier: str  # "local" or "cloud"
    backend: str  # profile name, or "auto" for the delegator's default
    scope: TaskScope
    reasons: list[str] = field(default_factory=list)
    est_cost_usd: float = 0.0
    needs_confirm: bool = False
    kept_local_because: str | None = None

    @property
    def is_cloud(self) -> bool:
        return self.tier == "cloud"

    def explain(self) -> list[str]:
        s = self.scope
        lines = [
            f"Runs on: {self.backend} ({self.tier})",
            f"Scope: ~{s.input_tokens:,} tokens in, ~{s.output_tokens:,} out, "
            f"{s.notes} notes, ~{s.tool_calls} tool calls",
        ]
        if self.reasons:
            lines.append("Why: " + "; ".join(self.reasons))
        if self.kept_local_because:
            lines.append("Kept local: " + self.kept_local_because)
        if self.is_cloud:
            lines.append(f"Estimated cost: ${self.est_cost_usd:.2f}")
            if self.needs_confirm:
                lines.append("Needs your OK before it runs (over the confirm amount).")
        return lines


def _over_reasons(rules: RoutingRules, scope: TaskScope) -> list[str]:
    out: list[str] = []
    if scope.input_tokens > rules.max_local_input_tokens:
        out.append(
            f"~{scope.input_tokens:,} tokens to read (local limit {rules.max_local_input_tokens:,})"
        )
    if scope.notes > rules.max_local_notes:
        out.append(f"{scope.notes} notes (local limit {rules.max_local_notes})")
    if scope.tool_calls > rules.max_local_tool_calls:
        out.append(f"~{scope.tool_calls} tool calls (local limit {rules.max_local_tool_calls})")
    if scope.output_tokens > rules.max_local_output_tokens:
        out.append(
            f"~{scope.output_tokens:,} tokens to write "
            f"(local limit {rules.max_local_output_tokens:,})"
        )
    if scope.escalate:
        out.append("the local model asked to hand it off")
    return out


def route(
    scope: TaskScope,
    rules: RoutingRules,
    registry: Any = None,
    *,
    now: datetime | None = None,
) -> RouteDecision:
    """Pick local or cloud for ``scope``.  Never raises for a missing profile."""
    local = rules.local_profile or "auto"
    reasons = _over_reasons(rules, scope)

    def keep_local(because: str | None) -> RouteDecision:
        return RouteDecision(
            "local",
            local,
            scope,
            reasons=reasons or ["fits the local model"],
            kept_local_because=because,
        )

    if not rules.enabled or not reasons:
        return keep_local(None)

    name = rules.cloud_profile
    if not name or registry is None or name not in registry:
        return keep_local("no cloud profile is configured (llm_routing.cloud_profile)")
    profile = registry.get(name)

    if not rules.project_allowed(scope.project):
        return keep_local(f"client project '{scope.project}' isn't in llm_routing.cloud_projects")
    if scope.private_notes:
        shown = ", ".join(scope.private_notes[:3])
        more = f" and {len(scope.private_notes) - 3} more" if len(scope.private_notes) > 3 else ""
        return keep_local(f"it includes private notes ({shown}{more})")

    cost = profile.cost(scope.prompt_tokens_total, scope.output_tokens)
    if cost > rules.run_cap_usd:
        return keep_local(f"estimated ${cost:.2f} is over the ${rules.run_cap_usd:.2f} per-run cap")
    log = getattr(registry, "usage_log", None)
    if log is not None:
        today = log.day_spend(name, now)
        if today + cost > rules.daily_cap_usd:
            return keep_local(
                f"today's {name} spend ${today:.2f} plus ${cost:.2f} passes the "
                f"${rules.daily_cap_usd:.2f} daily cap"
            )
        cap = profile.monthly_cap_usd
        if cap is not None:
            month = log.month_spend(name, now)
            if month + cost > cap:
                return keep_local(
                    f"this month's {name} spend ${month:.2f} plus ${cost:.2f} passes "
                    f"its ${cap:.2f} monthly cap"
                )

    return RouteDecision(
        "cloud",
        name,
        scope,
        reasons=reasons,
        est_cost_usd=cost,
        needs_confirm=cost > rules.confirm_above_usd,
    )


# ── Hand-off brief and result check ──────────────────────────────────────────


def handoff_brief(decision: RouteDecision, description: str) -> str:
    """Context block telling the cloud agent what it was handed and its limits."""
    s = decision.scope
    lines = [
        "## Hand-off brief",
        "",
        "The local model handed this job to you because it is bigger than it "
        "handles well: " + "; ".join(decision.reasons) + ".",
        "",
        f"- Goal: {description.strip()}",
        f"- Keep the answer under about {max(s.output_tokens, 1000):,} tokens.",
        "- Cite notes and files by the org link or path you were given, so each "
        "citation can be checked. Don't invent links.",
        "- Suggest changes; don't claim to have edited notes. A person reviews "
        "everything before it is filed.",
    ]
    return "\n".join(lines)


_ORG_LINK_RE = re.compile(r"\[\[(id|file):([^\]\[]+)\](?:\[[^\]\[]*\])?\]")


_ORG_ID_RE = re.compile(r"^\s*:ID:\s*(\S+)", re.IGNORECASE | re.MULTILINE)


def collect_org_ids(roots: Iterable[Path], limit: int = 20_000) -> set[str]:
    """Every ``:ID:`` property in the ``*.org`` files under ``roots``."""
    ids: set[str] = set()
    seen = 0
    for root in roots:
        root = Path(root).expanduser()
        if not root.is_dir():
            continue
        for path in root.rglob("*.org"):
            seen += 1
            if seen > limit:
                return ids
            try:
                ids.update(_ORG_ID_RE.findall(path.read_text(encoding="utf-8", errors="ignore")))
            except OSError:
                continue
    return ids


def check_result(
    text: str,
    *,
    roots: Iterable[Path] = (),
    known_ids: Iterable[str] | None = None,
) -> list[str]:
    """Warnings for org links in a cloud result that don't resolve locally.

    ``[[id:…]]`` links are checked against ``known_ids`` when given;
    ``[[file:…]]`` links against the files under ``roots``.
    """
    ids = set(known_ids) if known_ids is not None else None
    roots = [Path(r).expanduser() for r in roots if r]
    warnings: list[str] = []
    seen: set[str] = set()
    for m in _ORG_LINK_RE.finditer(text or ""):
        kind, target = m.group(1), m.group(2).strip()
        key = f"{kind}:{target}"
        if key in seen:
            continue
        seen.add(key)
        if kind == "id":
            if ids is not None and target not in ids:
                warnings.append(f"unknown note id {target}")
        else:
            path = Path(target.split("::", 1)[0]).expanduser()
            if path.is_absolute():
                ok = path.exists()
            elif roots:
                ok = any((r / path).exists() for r in roots)
            else:
                continue
            if not ok:
                warnings.append(f"missing file {target}")
    return warnings


# ── Reading a delegated job's context ────────────────────────────────────────

_FILETAGS_RE = re.compile(r"^#\+filetags:\s*(.+)$", re.IGNORECASE | re.MULTILINE)
_LOADED_HEADER_RE = re.compile(r"^###\s+(.+)$", re.MULTILINE)


def loaded_file_labels(context: str) -> list[str]:
    """Labels of the files the Journaler loaded into a delegated job's context."""
    return [m.group(1).strip() for m in _LOADED_HEADER_RE.finditer(context or "")]


def private_material(context: str, privacy: Any) -> list[str]:
    """Loaded files in ``context`` that the privacy rules keep on this machine.

    A file counts as private when its ``#+filetags:`` line carries a private tag
    or its label sits under a private folder.  A context with private tags but
    no file headers is reported as one entry.
    """
    if not context or privacy is None:
        return []
    tags = {t.lower() for t in getattr(privacy, "tags", []) or []}
    dirs = [d.strip("/").lower() for d in getattr(privacy, "dirs", []) or [] if d.strip("/")]

    def has_private_tag(block: str) -> bool:
        for m in _FILETAGS_RE.finditer(block):
            found = {t.lower() for t in re.split(r"[:\s]+", m.group(1)) if t}
            if found & tags:
                return True
        return False

    headers = list(_LOADED_HEADER_RE.finditer(context))
    if not headers:
        return ["the job's context"] if has_private_tag(context) else []
    out: list[str] = []
    for i, h in enumerate(headers):
        end = headers[i + 1].start() if i + 1 < len(headers) else len(context)
        label = h.group(1).strip()
        low = label.lower().replace("\\", "/")
        in_dir = any(f"/{d}/" in f"/{low}" or low.startswith(f"{d}/") for d in dirs)
        if in_dir or has_private_tag(context[h.end() : end]):
            out.append(label)
    return out
