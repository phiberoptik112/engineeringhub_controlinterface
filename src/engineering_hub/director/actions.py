"""Hub actions: one registry of what the Engineering Hub can do for you.

Each action is an existing Hub operation (the weekly review, an agent run, the
director's review queue and jobs, vault search) described once: a name, a
plain-language description, a JSON schema for its inputs, a risk level and a
handler.  The CLI (``engineering-hub action``), the Journaler chat and, later,
the conversational director and the MCP server all call the same handlers.

Risk levels tell a caller what needs your OK first:

- ``read``: looks things up; safe to run without asking.
- ``run``: runs a model or a job for a while (time, and money on a cloud model).
- ``write``: changes your notes or the review queue.

Handlers return an :class:`ActionResult` with text meant for a person (and for
a model summarizing it back to you).  They never raise for an expected failure
(bad input, nothing found); they return ``ok=False`` with a message instead.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

READ = "read"
RUN = "run"
WRITE = "write"
RISKS = (READ, RUN, WRITE)

OVERNIGHT_HEADING = "Overnight Agent Tasks"


@dataclass
class ActionResult:
    """What an action did, as text for a person, plus an optional output file."""

    ok: bool
    text: str
    output_path: Path | None = None
    data: dict[str, Any] = field(default_factory=dict)
    format: str = "markdown"  # or "text": line-oriented output (tables, status)

    def as_markdown(self) -> str:
        """The text ready for a markdown renderer (``text`` goes in a code block)."""
        if self.format == "text" and self.text:
            return f"```text\n{self.text}\n```"
        return self.text


Handler = Callable[["HubActions", dict[str, Any]], ActionResult]


@dataclass(frozen=True)
class ActionSpec:
    """One Hub action: name, description, input schema, risk and handler."""

    name: str
    description: str
    parameters: dict[str, Any]
    risk: str
    handler: Handler

    def tool_schema(self) -> dict[str, Any]:
        """Anthropic-style tool definition (name, description, input_schema)."""
        return {
            "name": self.name,
            "description": f"{self.description} [risk: {self.risk}]",
            "input_schema": self.parameters,
        }


def agent_aliases() -> dict[str, str]:
    """Agent names and aliases → canonical agent type."""
    from engineering_hub.core.constants import AGENT_ALIASES

    return dict(AGENT_ALIASES)


def resolve_agent(name: str) -> str | None:
    """Canonical agent type for *name* (alias or type), or None if unknown."""
    key = name.strip().lower()
    return agent_aliases().get(key)


class ActionError(ValueError):
    """Bad input to an action (unknown name, missing or mistyped argument)."""


_JSON_TYPES: dict[str, tuple[type, ...]] = {
    "string": (str,),
    "integer": (int,),
    "number": (int, float),
    "boolean": (bool,),
    "array": (list,),
    "object": (dict,),
}


def validate_args(spec: ActionSpec, args: dict[str, Any] | None) -> dict[str, Any]:
    """Check *args* against the spec's schema; fill defaults; drop nulls.

    Supports the subset the actions use: top-level ``properties`` with
    ``type``, ``enum``, ``default``, ``minimum`` and ``maximum``, and ``required``.
    """
    args = {k: v for k, v in (args or {}).items() if v is not None}
    props: dict[str, Any] = spec.parameters.get("properties", {})
    unknown = sorted(set(args) - set(props))
    if unknown:
        raise ActionError(f"{spec.name}: unknown argument(s) {', '.join(unknown)}")
    for name in spec.parameters.get("required", []):
        if name not in args:
            raise ActionError(f"{spec.name}: missing required argument '{name}'")
    out: dict[str, Any] = {}
    for name, schema in props.items():
        if name not in args:
            if "default" in schema:
                out[name] = schema["default"]
            continue
        value = args[name]
        kind = schema.get("type")
        if kind == "integer" and isinstance(value, str) and value.strip().lstrip("-").isdigit():
            value = int(value)
        if kind == "boolean" and isinstance(value, str) and value.lower() in ("true", "false"):
            value = value.lower() == "true"
        allowed = _JSON_TYPES.get(kind or "")
        if allowed and (not isinstance(value, allowed) or (
            kind in ("integer", "number") and isinstance(value, bool)
        )):
            raise ActionError(f"{spec.name}: '{name}' must be {kind}")
        if "enum" in schema and value not in schema["enum"]:
            raise ActionError(
                f"{spec.name}: '{name}' must be one of {', '.join(map(str, schema['enum']))}"
            )
        if "minimum" in schema and value < schema["minimum"]:
            raise ActionError(f"{spec.name}: '{name}' must be ≥ {schema['minimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            raise ActionError(f"{spec.name}: '{name}' must be ≤ {schema['maximum']}")
        out[name] = value
    return out


class _Collector:
    """A ``Printer`` for director command bodies that keeps their output."""

    def __init__(self) -> None:
        self.lines: list[str] = []

    def __call__(self, text: str) -> None:
        if text is not None:
            self.lines.append(text)

    def text(self) -> str:
        return "\n".join(self.lines).strip()


class HubActions:
    """The action registry bound to one workspace's settings.

    *delegator* (the Journaler's ``AgentDelegator``) is used for agent runs when
    given, so chat keeps its model routing and profiles; without one, agents run
    on a worker built from settings, like the overnight orchestrator.
    *backend_factory* overrides how that worker's backend is made (tests).
    """

    def __init__(
        self,
        settings: Any,
        *,
        delegator: Any | None = None,
        backend_factory: Callable[[], Any] | None = None,
    ) -> None:
        self.settings = settings
        self.delegator = delegator
        self._backend_factory = backend_factory
        self._specs: dict[str, ActionSpec] = {s.name: s for s in _SPECS}

    # -- registry ---------------------------------------------------------

    def specs(self) -> list[ActionSpec]:
        return list(self._specs.values())

    def get(self, name: str) -> ActionSpec | None:
        return self._specs.get(name)

    def tool_schemas(self) -> list[dict[str, Any]]:
        return [s.tool_schema() for s in self._specs.values()]

    def run(self, name: str, args: dict[str, Any] | None = None) -> ActionResult:
        """Validate *args* and run action *name*; errors come back as ``ok=False``."""
        spec = self._specs.get(name)
        if spec is None:
            known = ", ".join(sorted(self._specs))
            return ActionResult(False, f"Unknown action '{name}'. Known actions: {known}")
        try:
            clean = validate_args(spec, args)
        except ActionError as exc:
            return ActionResult(False, str(exc))
        try:
            return spec.handler(self, clean)
        except Exception as exc:  # noqa: BLE001 - one failed action must not kill a chat
            logger.exception("Action %s failed", name)
            return ActionResult(False, f"{name} failed: {exc}")

    # -- shared plumbing --------------------------------------------------

    def _backend(self, agent_type: Any | None = None) -> Any:
        if self._backend_factory is not None:
            return self._backend_factory()
        from engineering_hub.agents.backends import create_backend

        if agent_type is None:
            return create_backend(self.settings)
        from engineering_hub.agents.registry import AgentRegistry

        return create_backend(self.settings, agent_type=agent_type, registry=AgentRegistry())

    def _worker(self, agent_type: Any | None = None) -> Any:
        from engineering_hub.agents.worker import AgentWorker

        return AgentWorker(
            backend=self._backend(agent_type),
            prompts_dir=self.settings.prompts_dir,
            output_dir=self.settings.output_dir,
            max_tokens=getattr(self.settings, "max_tokens", 4096),
            org_journal_dir=self.settings.org_journal_dir,
        )

    def _queue(self) -> Any:
        from engineering_hub.director.queue import ReviewQueue

        return ReviewQueue.for_state_dir(self.settings.journaler_state_dir)

    def _director(self) -> Any:
        from engineering_hub.director.jobs import Director, DirectorState, load_job_specs

        profiles = None
        if getattr(self.settings, "llm_profiles", None):
            from engineering_hub.llm.profiles import ProfileRegistry

            profiles = ProfileRegistry.from_settings(self.settings)
        return Director(
            specs=load_job_specs(getattr(self.settings, "director_jobs", None)),
            queue=self._queue(),
            state=DirectorState(self.settings.journaler_state_dir / "director" / "state.json"),
            roam_dir=Path(self.settings.org_journal_dir).expanduser().parent,
            output_dir=self.settings.output_dir,
            state_dir=self.settings.journaler_state_dir,
            backend_factory=lambda: self._backend(),
            prompts_dir=self.settings.prompts_dir,
            model_label=getattr(self.settings, "llm_provider", ""),
            quiet_seconds=getattr(self.settings, "director_quiet_seconds", 120),
            profiles=profiles,
        )


# ---------------------------------------------------------------------------
# Handlers
# ---------------------------------------------------------------------------


def _weekly_review(hub: HubActions, args: dict[str, Any]) -> ActionResult:
    from engineering_hub.orchestration.weekly_review_builder import WeeklyReviewBuilder

    builder = WeeklyReviewBuilder(hub.settings)
    output_path = builder.default_output_path()
    context = builder.build_context(
        days=args["days"], focus=args.get("focus"), output_path=output_path
    )
    from engineering_hub.core.constants import AgentType

    worker = hub._worker(AgentType.WEEKLY_REVIEWER)
    response = worker.run_weekly_review(context=context, output_path=output_path)
    return ActionResult(True, response, output_path=output_path)


def _run_agent(hub: HubActions, args: dict[str, Any]) -> ActionResult:
    from engineering_hub.core.constants import AgentType

    resolved = resolve_agent(args["agent"])
    if resolved is None:
        return ActionResult(False, f"Unknown agent '{args['agent']}'. Try list_agents.")
    if resolved == AgentType.WEEKLY_REVIEWER.value:
        # The reviewer needs the assembled week, not a one-line task.
        return _weekly_review(hub, {"days": 7, "focus": args["task"]})

    if hub.delegator is not None:
        text = hub.delegator.delegate(resolved, args["task"], project_id=args.get("project_id"))
        return ActionResult(True, text)

    from engineering_hub.core.models import ParsedTask, TaskStatus

    task = ParsedTask(
        agent=resolved,
        status=TaskStatus.PENDING,
        project_id=args.get("project_id"),
        description=args["task"],
        start_line=0,
        end_line=0,
        raw_block=f"@{resolved}: {args['task']}",
    )
    result = hub._worker(AgentType(resolved)).execute(task, context="")
    if not result.success:
        return ActionResult(False, f"@{resolved} failed: {result.error_message}")
    path = Path(result.output_path) if result.output_path else None
    return ActionResult(True, result.agent_response or "(no response text)", output_path=path)


def _queue_overnight_task(hub: HubActions, args: dict[str, Any]) -> ActionResult:
    from engineering_hub.director.gate import gated_append_to_today_journal

    resolved = resolve_agent(args["agent"])
    if resolved is None:
        return ActionResult(False, f"Unknown agent '{args['agent']}'. Try list_agents.")
    task = " ".join(args["task"].split())  # one line: the task parser reads lines
    line = f"- [ ] @{resolved}: {task}"
    ok, msg = gated_append_to_today_journal(
        Path(hub.settings.org_journal_dir).expanduser(),
        OVERNIGHT_HEADING,
        line,
        source="director-action",
        title=f"@{resolved}: {task[:60]}",
        review=False,  # the caller confirmed this with you before running a write action
    )
    if not ok:
        return ActionResult(False, f"Could not queue the task: {msg}")
    return ActionResult(True, f"Queued for tonight under * {OVERNIGHT_HEADING}:\n{line}\n({msg})")


def _list_agents(hub: HubActions, args: dict[str, Any]) -> ActionResult:
    by_agent: dict[str, list[str]] = {}
    for alias, target in agent_aliases().items():
        by_agent.setdefault(target, [])
        if alias != target:
            by_agent[target].append(alias)
    lines = [
        f"- {agent}" + (f" (also: {', '.join(sorted(aliases))})" if aliases else "")
        for agent, aliases in sorted(by_agent.items())
    ]
    return ActionResult(True, "\n".join(lines), data={"agents": sorted(by_agent)})


def _director_status(hub: HubActions, args: dict[str, Any]) -> ActionResult:
    from engineering_hub.director import commands as dcmd

    out = _Collector()
    dcmd.run_status(hub._director(), out=out)
    return ActionResult(True, out.text(), format="text")


def _review_queue(hub: HubActions, args: dict[str, Any]) -> ActionResult:
    from engineering_hub.director import commands as dcmd

    out = _Collector()
    dcmd.run_queue_list(hub._queue(), history=args["history"], out=out)
    return ActionResult(True, out.text() or "The review queue is empty.", format="text")


def _show_item(hub: HubActions, args: dict[str, Any]) -> ActionResult:
    from engineering_hub.director import commands as dcmd

    out = _Collector()
    code = dcmd.run_show(hub._queue(), args["item_id"], out=out)
    return ActionResult(code == 0, out.text(), format="text")


def _accept_items(hub: HubActions, args: dict[str, Any]) -> ActionResult:
    from engineering_hub.director import commands as dcmd

    ids, all_items, reports = args["item_ids"], args["all"], args["reports_only"]
    if not ids and not all_items and not reports:
        return ActionResult(False, "Name item ids, or set all or reports_only.")
    out = _Collector()
    code = dcmd.run_accept(
        hub._queue(), ids, all_items=all_items, reports_only=reports, out=out
    )
    return ActionResult(code == 0, out.text(), format="text")


def _reject_items(hub: HubActions, args: dict[str, Any]) -> ActionResult:
    from engineering_hub.director import commands as dcmd

    if not args["item_ids"]:
        return ActionResult(False, "Name the item ids to reject.")
    out = _Collector()
    code = dcmd.run_reject(hub._queue(), args["item_ids"], reason=args.get("reason", ""), out=out)
    return ActionResult(code == 0, out.text(), format="text")


def _run_job(hub: HubActions, args: dict[str, Any]) -> ActionResult:
    director = hub._director()
    names = [s.name for s in director.specs]
    if args["job"] not in names:
        return ActionResult(
            False, f"Unknown job '{args['job']}'. Configured jobs: {', '.join(names) or 'none'}"
        )
    out = _Collector()
    code = director.run(only=[args["job"]], force=True, dry_run=args["dry_run"], out=out)
    return ActionResult(code == 0, out.text() or f"{args['job']} ran.", format="text")


def _search_vault(hub: HubActions, args: dict[str, Any]) -> ActionResult:
    from engineering_hub.agents.tools import ToolContext, handle_search_vault

    ctx = ToolContext(corpus_service=None, memory_service=None, output_dir=hub.settings.output_dir)
    text = handle_search_vault(args, ctx)
    ok = not text.startswith(("Vault search unavailable", "since must be"))
    return ActionResult(ok, text)


# ---------------------------------------------------------------------------
# Specs
# ---------------------------------------------------------------------------

_ITEM_IDS = {
    "type": "array",
    "items": {"type": "string"},
    "description": "Review-queue item ids (the 8-character prefix is enough)",
    "default": [],
}

_SPECS: tuple[ActionSpec, ...] = (
    ActionSpec(
        "weekly_review",
        "Write the weekly review from the journals, agent work, topic hubs and last "
        "week's Topic Ledger; saved under outputs/reviews/.",
        {
            "type": "object",
            "properties": {
                "days": {"type": "integer", "minimum": 1, "maximum": 31, "default": 7,
                         "description": "Days to look back"},
                "focus": {"type": "string", "description": "Area to weight, e.g. 'job search'"},
            },
        },
        RUN,
        _weekly_review,
    ),
    ActionSpec(
        "run_agent",
        "Run one Engineering Hub agent now on a task (career-coach, research, "
        "technical-writer, ...) and return its answer.",
        {
            "type": "object",
            "properties": {
                "agent": {"type": "string", "description": "Agent name or alias (list_agents)"},
                "task": {"type": "string", "description": "What the agent should do"},
                "project_id": {"type": "string", "description": "Optional project id"},
            },
            "required": ["agent", "task"],
        },
        RUN,
        _run_agent,
    ),
    ActionSpec(
        "queue_overnight_task",
        "Add a task to today's journal under * Overnight Agent Tasks for the "
        "overnight run.",
        {
            "type": "object",
            "properties": {
                "agent": {"type": "string", "description": "Agent name or alias"},
                "task": {"type": "string", "description": "One-line task description"},
            },
            "required": ["agent", "task"],
        },
        WRITE,
        _queue_overnight_task,
    ),
    ActionSpec(
        "list_agents",
        "List the agents the Hub can run, with their short aliases.",
        {"type": "object", "properties": {}},
        READ,
        _list_agents,
    ),
    ActionSpec(
        "director_status",
        "Show the director's scheduled jobs (last and next run) and what is waiting "
        "in the review queue.",
        {"type": "object", "properties": {}},
        READ,
        _director_status,
    ),
    ActionSpec(
        "review_queue",
        "List items waiting for review: proposed journal changes and job reports.",
        {
            "type": "object",
            "properties": {
                "history": {"type": "boolean", "default": False,
                            "description": "Show recently resolved items instead"},
            },
        },
        READ,
        _review_queue,
    ),
    ActionSpec(
        "show_item",
        "Show one review-queue item in full (the change it would make, or the report).",
        {
            "type": "object",
            "properties": {"item_id": {"type": "string", "description": "Item id or prefix"}},
            "required": ["item_id"],
        },
        READ,
        _show_item,
    ),
    ActionSpec(
        "accept_items",
        "Accept review-queue items: apply proposed journal changes, mark reports read.",
        {
            "type": "object",
            "properties": {
                "item_ids": _ITEM_IDS,
                "all": {"type": "boolean", "default": False, "description": "Accept everything"},
                "reports_only": {"type": "boolean", "default": False,
                                 "description": "Only mark reports read"},
            },
        },
        WRITE,
        _accept_items,
    ),
    ActionSpec(
        "reject_items",
        "Reject review-queue items so they are not applied.",
        {
            "type": "object",
            "properties": {
                "item_ids": _ITEM_IDS,
                "reason": {"type": "string", "description": "Optional note"},
            },
            "required": ["item_ids"],
        },
        WRITE,
        _reject_items,
    ),
    ActionSpec(
        "run_job",
        "Run one director job now (vault-health, note-review, librarian, ...); its "
        "report lands in the review queue.",
        {
            "type": "object",
            "properties": {
                "job": {"type": "string", "description": "Job name (see director_status)"},
                "dry_run": {"type": "boolean", "default": False},
            },
            "required": ["job"],
        },
        RUN,
        _run_job,
    ),
    ActionSpec(
        "search_vault",
        "Search the org-roam vault (journals, project notes, references) and return "
        "matching passages with dates and links.",
        {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "k": {"type": "integer", "minimum": 1, "maximum": 20, "default": 6},
                "since": {"type": "string", "description": "Only journal days on/after YYYY-MM-DD"},
            },
            "required": ["query"],
        },
        READ,
        _search_vault,
    ),
)
