"""AgentDelegator: bridge between the Journaler daemon and the agent worker system.

Allows the Journaler to delegate tasks directly to named agent personalities
(research, technical-writer, standards-checker, technical-reviewer, weekly-reviewer,
latex-writer, panning-for-gold, lvt-task-extractor)
using either the local MLX model already loaded in memory or the Claude API.

Backend selection
-----------------
- "mlx"    — Reuses the Journaler's already-resident ConversationalMLXBackend via a
             thin LLMBackend adapter. No second model load; no extra RAM.
- "claude" — Uses AnthropicBackend. Requires an anthropic_api_key be configured.
- "auto"   — Prefers Claude when an anthropic_worker is available, falls back to MLX.

Per-agent model routing limitation
-----------------------------------
The Orchestrator supports per-agent-class model routing (reasoning vs tool_use models
via ``agents.models`` in config).  The Journaler's MLX path does **not** participate
in this routing because it reuses the single MLX model already loaded in memory —
hot-swapping models mid-session is not supported.  The Claude API path could
theoretically route to different Anthropic model tiers per agent class; this is a
separate, lower-priority enhancement (see ``_resolve_model_for_agent`` in backends.py).

Skills
------
Skill definitions live in YAML files under the skills/ directory (top-level, alongside
prompts/). Each YAML file describes one agent type: when to use it, example invocations,
and output conventions. Personas reachable via `/agent` also need `AgentType`, prompt file,
registry config, and delegator aliases (match existing agents such as `latex-writer`).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml
from pydantic import SecretStr

from engineering_hub.agents.registry import AgentRegistry, ModelClass
from engineering_hub.agents.worker import AgentWorker
from engineering_hub.code.pi_executor import PiExecutor, build_pi_executor
from engineering_hub.code.project_registry import CodeProject, CodeProjectError
from engineering_hub.core.constants import AgentType
from engineering_hub.core.models import ParsedTask, TaskStatus
from engineering_hub.journaler.org_writer import add_todo_to_journal
from engineering_hub.journaler.thinking import strip_think_blocks

if TYPE_CHECKING:
    from engineering_hub.config.settings import Settings

logger = logging.getLogger(__name__)

# Thinking-token budget for single-turn delegated agent tasks (Qwen3-style
# <think> blocks); the reasoning transcript is stripped from the result.
_DELEGATE_MAX_THINKING_TOKENS = 8192

# Answer budget for delegated MLX agent tasks. Higher than the interactive chat
# default because delegated deliverables (reports, protocols, plans) are long
# documents; 4096 truncates them mid-section.
_DELEGATE_MAX_OUTPUT_TOKENS = 8192


def _anthropic_key_str(anthropic_api_key: SecretStr | str) -> str:
    if isinstance(anthropic_api_key, SecretStr):
        return (anthropic_api_key.get_secret_value() or "").strip()
    return (anthropic_api_key or "").strip()


def build_delegator(
    mlx_backend: Any,
    *,
    anthropic_api_key: SecretStr | str = "",
    skills_dir: Path | None = None,
    default_backend: str = "mlx",
    output_dir: Path | None = None,
    prompts_dir: Path | None = None,
    pi_executor: "PiExecutor | None" = None,
    corpus_service: Any | None = None,
    memory_service: Any | None = None,
    proposal_dir: Path | None = None,
    zettel_state_path: Path | None = None,
    org_journal_dir: Path | None = None,
    profile_registry: Any | None = None,
) -> AgentDelegator | None:
    """Construct an :class:`AgentDelegator` or return ``None`` if setup fails.

    Shared by the Journaler daemon and interactive ``journaler chat`` so both
    inject the same skills/persona metadata into the system prompt.

    ``pi_executor`` (optional) enables the ``code-engineer`` agent; callers build
    it from settings via :func:`engineering_hub.code.pi_executor.build_pi_executor`.
    """
    if output_dir is None:
        output_dir = Path.cwd() / "outputs"
    try:
        from engineering_hub.agents.worker import AgentWorker

        anthropic_worker = None
        key = _anthropic_key_str(anthropic_api_key)
        if key:
            anthropic_worker = AgentWorker.from_anthropic(
                api_key=key,
                prompts_dir=prompts_dir,
                output_dir=output_dir,
                corpus_service=corpus_service,
                memory_service=memory_service,
                proposal_dir=proposal_dir,
                zettel_state_path=zettel_state_path,
                org_journal_dir=org_journal_dir,
            )
            logger.info("Claude API worker initialized for agent delegation")

        delegator = AgentDelegator(
            mlx_backend=mlx_backend,
            anthropic_worker=anthropic_worker,
            skills_dir=skills_dir,
            default_backend=default_backend,
            prompts_dir=prompts_dir,
            output_dir=output_dir,
            pi_executor=pi_executor,
            corpus_service=corpus_service,
            memory_service=memory_service,
            proposal_dir=proposal_dir,
            zettel_state_path=zettel_state_path,
            org_journal_dir=org_journal_dir,
            profile_registry=profile_registry,
        )
        logger.info(
            "AgentDelegator ready (default backend: %s, skills: %s)",
            default_backend,
            len(delegator.list_skills()),
        )
        return delegator
    except Exception as exc:
        logger.warning("AgentDelegator init failed — delegation unavailable: %s", exc)
        return None


# Canonical agent type names accepted in /agent commands
_AGENT_ALIASES: dict[str, str] = {
    "research": "research",
    "researcher": "research",
    "technical-writer": "technical-writer",
    "tech-writer": "technical-writer",
    "writer": "technical-writer",
    "standards-checker": "standards-checker",
    "standards": "standards-checker",
    "checker": "standards-checker",
    "technical-reviewer": "technical-reviewer",
    "tech-reviewer": "technical-reviewer",
    "reviewer": "technical-reviewer",
    "weekly-reviewer": "weekly-reviewer",
    "weekly": "weekly-reviewer",
    "latex-writer": "latex-writer",
    "latex": "latex-writer",
    "tex-writer": "latex-writer",
    "tex": "latex-writer",
    "panning-for-gold": "panning-for-gold",
    "panning": "panning-for-gold",
    "pan-for-gold": "panning-for-gold",
    "gold": "panning-for-gold",
    "code-engineer": "code-engineer",
    "code": "code-engineer",
    "coder": "code-engineer",
    "eng": "code-engineer",
    "engineer": "code-engineer",
    "pi": "code-engineer",
    "zettelkasten-curator": "zettelkasten-curator",
    "zettelkasten": "zettelkasten-curator",
    "zettel": "zettelkasten-curator",
    "curator": "zettelkasten-curator",
    "lvt-task-extractor": "lvt-task-extractor",
    "lvt": "lvt-task-extractor",
    "lvt-tasks": "lvt-task-extractor",
    "lvt-extractor": "lvt-task-extractor",
    "coordination-analyst": "coordination-analyst",
    "coordination": "coordination-analyst",
    "coordinator": "coordination-analyst",
    "coord": "coordination-analyst",
    "acoustic-sim-expert": "acoustic-sim-expert",
    "acoustic-sim": "acoustic-sim-expert",
    "sim-expert": "acoustic-sim-expert",
    "nora": "acoustic-sim-expert",
    "rental-scout": "rental-scout",
    "rental": "rental-scout",
    "scout": "rental-scout",
    "housing": "rental-scout",
    "blender": "blender",
    "3d": "blender",
    "blender-mcp": "blender",
    "horn-iterator": "horn-iterator",
    "horn": "horn-iterator",
    "horn-sweep": "horn-iterator",
    "waveguide": "horn-iterator",
    "career-coach": "career-coach",
    "career": "career-coach",
    "coach": "career-coach",
    "job-search": "career-coach",
    "product-manager": "product-manager",
    "product": "product-manager",
    "pm": "product-manager",
    "roadmap": "product-manager",
    "compliance-advisor": "compliance-advisor",
    "compliance": "compliance-advisor",
    "legal-review": "compliance-advisor",
    "timesheet-reviewer": "timesheet-reviewer",
    "timesheet": "timesheet-reviewer",
    "timesheets": "timesheet-reviewer",
}


# ---------------------------------------------------------------------------
# LLMBackend adapter
# ---------------------------------------------------------------------------


class JournalerMLXBackendAdapter:
    """Adapts ConversationalMLXBackend / OpenAIMLXServerBackend to LLMBackend.

    The Journaler keeps a model available for conversational use (in-process or
    via mlx_lm.server). This adapter lets the same backend serve agent tasks.
    """

    def __init__(self, journaler_backend: Any) -> None:
        self._backend = journaler_backend

    def set_backend(self, journaler_backend: Any) -> None:
        """Point at a new Journaler backend (e.g. after ``/model``)."""
        self._backend = journaler_backend

    def complete(self, system: str, user_message: str, max_tokens: int) -> str:
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user_message},
        ]
        raw = self._backend.chat(
            messages, max_tokens, max_thinking_tokens=_DELEGATE_MAX_THINKING_TOKENS
        )
        return strip_think_blocks(raw) or raw

    def complete_with_tools(
        self,
        system: str,
        messages: list[dict],
        tools: list[dict],
        max_tokens: int,
    ) -> Any:
        complete_with_tools = getattr(self._backend, "complete_with_tools", None)
        if complete_with_tools is None:
            raise NotImplementedError(
                "MLX backend does not support tool calling; "
                "enable mlx_server.enabled and run mlx_lm.server, "
                "or use --backend claude for tool-use agents."
            )
        return complete_with_tools(
            system=system,
            messages=messages,
            tools=tools,
            max_tokens=max_tokens,
        )

    @property
    def tool_protocol(self) -> str:
        return str(getattr(self._backend, "tool_protocol", "anthropic"))

    def test_connection(self) -> bool:
        return self._backend.is_loaded()


# ---------------------------------------------------------------------------
# Skill definition
# ---------------------------------------------------------------------------


@dataclass
class SkillDef:
    """A loaded skill definition from a YAML file."""

    name: str
    display_name: str
    agent_type: str
    description: str
    when_to_use: list[str] = field(default_factory=list)
    invocation_examples: list[str] = field(default_factory=list)
    domain: str = ""
    domain_triggers: list[str] = field(default_factory=list)


def _load_skills(skills_dir: Path) -> dict[str, SkillDef]:
    """Load all *.yaml files in skills_dir into a name-keyed dict."""
    skills: dict[str, SkillDef] = {}
    if not skills_dir.exists():
        logger.warning(f"Skills directory not found: {skills_dir}")
        return skills

    for path in sorted(skills_dir.glob("*.yaml")):
        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            skill = SkillDef(
                name=data.get("name", path.stem),
                display_name=data.get("display_name", path.stem),
                agent_type=data.get("agent_type", path.stem),
                description=data.get("description", "").strip(),
                when_to_use=data.get("when_to_use", []),
                invocation_examples=data.get("invocation_examples", []),
                domain=data.get("domain", ""),
                domain_triggers=data.get("domain_triggers", []),
            )
            skills[skill.name] = skill
            logger.debug(f"Loaded skill: {skill.name} ({skill.display_name})")
        except Exception as exc:
            logger.warning(f"Failed to load skill from {path.name}: {exc}")

    logger.info(f"Loaded {len(skills)} skill(s) from {skills_dir}")
    return skills


# ---------------------------------------------------------------------------
# AgentDelegator
# ---------------------------------------------------------------------------


class AgentDelegator:
    """Bridge between the Journaler daemon and the AgentWorker system.

    Holds two optional workers:
    - mlx_worker     — backed by the Journaler's already-loaded MLX model (always available
                       when the Journaler is running, zero extra RAM)
    - anthropic_worker — backed by the Claude API (requires API key configuration)

    The delegate() method selects the appropriate worker based on the ``backend``
    argument and the ``default_backend`` configured at init.
    """

    def __init__(
        self,
        mlx_backend: Any,
        anthropic_worker: AgentWorker | None = None,
        skills_dir: Path | None = None,
        default_backend: str = "mlx",
        prompts_dir: Path | None = None,
        output_dir: Path | None = None,
        pi_executor: "PiExecutor | None" = None,
        corpus_service: Any | None = None,
        memory_service: Any | None = None,
        proposal_dir: Path | None = None,
        zettel_state_path: Path | None = None,
        org_journal_dir: Path | None = None,
        profile_registry: Any | None = None,
    ) -> None:
        self._default_backend = default_backend.lower()
        self._anthropic_worker = anthropic_worker
        self._pi_executor = pi_executor
        # Named llm_profiles (engineering_hub.llm.profiles.ProfileRegistry):
        # ``/agent blender --backend deepseek-cloud`` runs that agent on the
        # profile's backend, with tool calling where the provider supports it.
        self._profiles = profile_registry
        self._profile_workers: dict[str, AgentWorker] = {}
        self._worker_kwargs: dict[str, Any] = dict(
            prompts_dir=prompts_dir,
            output_dir=output_dir,
            max_tokens=_DELEGATE_MAX_OUTPUT_TOKENS,
            corpus_service=corpus_service,
            memory_service=memory_service,
            proposal_dir=proposal_dir,
            zettel_state_path=zettel_state_path,
            org_journal_dir=org_journal_dir,
        )

        self._registry = AgentRegistry()
        self._mlx_adapter = JournalerMLXBackendAdapter(mlx_backend)
        self._mlx_worker = AgentWorker(
            backend=self._mlx_adapter,
            prompts_dir=prompts_dir,
            output_dir=output_dir,
            max_tokens=_DELEGATE_MAX_OUTPUT_TOKENS,
            corpus_service=corpus_service,
            memory_service=memory_service,
            proposal_dir=proposal_dir,
            zettel_state_path=zettel_state_path,
            org_journal_dir=org_journal_dir,
        )

        resolved_skills = skills_dir or _default_skills_dir()
        self._skills = _load_skills(resolved_skills)

    def set_mlx_backend(self, backend: Any) -> None:
        """Sync the MLX delegator adapter with a newly loaded Journaler backend."""
        self._mlx_adapter.set_backend(backend)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def delegate(
        self,
        agent_type: str,
        description: str,
        project_id: int | str | None = None,
        backend: str = "auto",
        journaler_context: str = "",
        anthropic_web_search: bool = False,
        anthropic_web_search_tool_version: str = "web_search_20250305",
        anthropic_web_search_max_uses: int = 3,
        escalate: bool = False,
        unattended: bool = False,
    ) -> str:
        """Execute a task via the selected backend and return the result as a string.

        Args:
            agent_type: Agent name (e.g. "research", "technical-writer"). Aliases accepted.
            description: Task description text.
            project_id: Optional Django project ID for context enrichment.
            backend: "auto", "mlx", "claude", or an llm_profiles name.  Overrides
                default_backend for this call.
            journaler_context: Optional markdown block (loaded files, corpus excerpts)
                assembled by the Journaler before delegation.
            escalate: The local model asked to hand this job to the cloud
                (an ``ESCALATE:`` line).  Counts as one reason; every routing
                check still applies.
            unattended: No one is there to confirm (background work).  A
                routed job over the confirm amount then runs locally instead.

        Returns:
            Formatted result string for display in the Journaler chat.
        """
        resolved_type = _AGENT_ALIASES.get(agent_type.lower())
        if resolved_type is None:
            available = ", ".join(sorted(_AGENT_ALIASES.keys()))
            return (
                f"Unknown agent type '{agent_type}'. "
                f"Available: {available}"
            )

        try:
            AgentType(resolved_type)
        except ValueError:
            return f"Agent type '{resolved_type}' is not registered in the system."

        # code-engineer runs via the external Pi coding agent (PiExecutor), not an
        # LLMBackend worker; route it before worker selection.
        if resolved_type == AgentType.CODE_ENGINEER.value:
            return self._delegate_code_task(description, project_id, journaler_context)

        if not self.is_known_backend(backend):
            options = ", ".join(["mlx", "claude", "auto", *self.profile_names()])
            return f"Unknown backend '{backend}'. Use one of: {options}."

        # Cloud hand-off: client projects stay local, and "auto" may route a
        # big job to the cloud profile (engineering_hub.llm.routing).
        refused = self._cloud_project_refusal(backend, project_id)
        if refused:
            return refused
        decision = None
        if backend.lower() == "auto":
            decision = self.route_task(
                resolved_type,
                description,
                journaler_context,
                project_id=project_id,
                escalate=escalate,
            )
            if decision is not None:
                if decision.is_cloud and decision.needs_confirm:
                    if not unattended:
                        return self._confirm_message(
                            resolved_type, description, project_id, decision
                        )
                    decision = self._keep_local(
                        decision,
                        f"estimated ${decision.est_cost_usd:.2f} needs your OK, "
                        "and this run is unattended",
                    )
                backend = decision.backend
                if decision.is_cloud:
                    from engineering_hub.llm.routing import handoff_brief

                    journaler_context = (
                        handoff_brief(decision, description)
                        + ("\n\n" + journaler_context if journaler_context else "")
                    )

        worker = self._select_worker(backend)
        if worker is None and self._profile_name(backend) is not None:
            return (
                f"Model profile '{backend}' could not be started. Check llm_profiles in "
                "config (for Ollama Cloud, run `ollama signin` and pull the :cloud tag)."
            )
        if worker is None:
            return (
                "No agent backend is available. "
                "Configure 'anthropic.api_key' for Claude or ensure the MLX model is loaded."
            )

        # Auto-promote TOOL_USE agents from MLX to Claude only when the MLX
        # path cannot call tools (in-process MLX). mlx_lm.server backends keep mlx.
        try:
            agent_model_class = self._registry.get_model_class(AgentType(resolved_type))
        except ValueError:
            agent_model_class = ModelClass.REASONING

        mlx_has_tools = hasattr(self._mlx_adapter, "complete_with_tools") and (
            getattr(self._mlx_adapter._backend, "complete_with_tools", None) is not None
            or getattr(self._mlx_adapter._backend, "tool_protocol", None) == "openai"
        )

        if (
            worker is self._mlx_worker
            and agent_model_class == ModelClass.TOOL_USE
            and not mlx_has_tools
            and self._default_backend != "mlx"
        ):
            if self._anthropic_worker:
                logger.info(
                    "Auto-promoting TOOL_USE agent '%s' from MLX to Claude API",
                    resolved_type,
                )
                worker = self._anthropic_worker
            else:
                logger.warning(
                    "Agent '%s' requires tool calling but MLX does not support it. "
                    "Enable mlx_server.enabled + mlx_lm.server, or configure anthropic.api_key.",
                    resolved_type,
                )
        elif worker is self._mlx_worker and agent_model_class == ModelClass.TOOL_USE:
            if mlx_has_tools:
                logger.info(
                    "TOOL_USE agent '%s' running on mlx_lm.server tool path",
                    resolved_type,
                )
            else:
                logger.warning(
                    "TOOL_USE agent '%s' on in-process MLX without tool calling; "
                    "enable mlx_server.enabled + mlx_lm.server, or use --backend claude. "
                    "Delegation will fail rather than invent scene state.",
                    resolved_type,
                )

        task = ParsedTask(
            agent=resolved_type,
            status=TaskStatus.PENDING,
            project_id=project_id,
            description=description,
            start_line=0,
            end_line=0,
            raw_block=f"@{resolved_type}: {description}",
        )

        backend_label = self._backend_label(backend, worker)
        logger.info(
            f"Delegating to {resolved_type} agent via {backend_label}: "
            f"{description[:60]}..."
        )

        try:
            result = worker.execute_with_options(
                task,
                context=journaler_context,
                anthropic_web_search=(
                    anthropic_web_search and worker is self._anthropic_worker
                ),
                anthropic_web_search_tool_version=anthropic_web_search_tool_version,
                anthropic_web_search_max_uses=anthropic_web_search_max_uses,
            )
        except Exception as exc:
            logger.error(f"Agent delegation failed: {exc}")
            return f"Agent execution failed: {exc}"

        if result.success:
            header = (
                f"**{self._skill_display_name(resolved_type)} — "
                f"completed via {backend_label}**"
            )
            if decision is not None and decision.is_cloud:
                header += (
                    f"\nHanded to {decision.backend} (est. ${decision.est_cost_usd:.2f}): "
                    + "; ".join(decision.reasons)
                )
            elif decision is not None and decision.kept_local_because:
                header += f"\nKept local: {decision.kept_local_because}"
            if result.output_path:
                header += f"\nOutput saved to: `{result.output_path}`"
            body = result.agent_response or "(No response text returned)"
            if decision is not None and decision.is_cloud:
                warnings = self._check_cloud_result(body)
                if warnings:
                    header += "\nCheck before filing: " + "; ".join(warnings[:5])
            return f"{header}\n\n{body}"
        else:
            return (
                f"Agent task failed ({backend_label}): "
                f"{result.error_message or 'unknown error'}"
            )

    def _delegate_code_task(
        self,
        description: str,
        project_id: int | str | None,
        journaler_context: str,
    ) -> str:
        """Route a code-engineer task to the PiExecutor and format the result.

        In Phase 1 the executor is a stub; the briefing is the journaler context.
        """
        if self._pi_executor is None:
            return (
                "The code-engineer agent is unavailable: no code projects are "
                "configured. Add repositories under `code_projects:` in config.yaml."
            )

        task = ParsedTask(
            agent=AgentType.CODE_ENGINEER.value,
            status=TaskStatus.PENDING,
            project_id=project_id,
            description=description,
            start_line=0,
            end_line=0,
            raw_block=f"@{AgentType.CODE_ENGINEER.value}: {description}",
        )

        logger.info(
            "Delegating to code-engineer (project=%s): %s...",
            project_id,
            description[:60],
        )

        try:
            result = self._pi_executor.execute_task(
                task,
                briefing=journaler_context,
                mode="implement",
            )
        except Exception as exc:
            logger.error("Code-engineer delegation failed: %s", exc)
            return f"Code-engineer execution failed: {exc}"

        if result.success:
            header = f"**{self._skill_display_name(AgentType.CODE_ENGINEER.value)} — completed**"
            if result.output_path:
                header += f"\nDiff saved to: `{result.output_path}`"
            body = result.agent_response or "(No response text returned)"
            return f"{header}\n\n{body}"
        return (
            f"Code-engineer task failed: {result.error_message or 'unknown error'}"
        )

    def write_to_journal(
        self,
        agent_type: str,
        description: str,
        journal_dir: Path,
        project_id: int | str | None = None,
    ) -> str:
        """Write an agent task to today's org journal as a fallback.

        Used when no live backend is configured or when the user explicitly
        wants the task queued for overnight Orchestrator dispatch.

        Args:
            agent_type: Agent name (e.g. "research").
            description: Task description.
            journal_dir: Directory containing YYYY-MM-DD.org daily files.
            project_id: Optional Django project ID to append as a wikilink.

        Returns:
            Status message string.
        """
        resolved_type = _AGENT_ALIASES.get(agent_type.lower(), agent_type.lower())
        item = f"@{resolved_type}: {description.strip()}"
        if project_id is not None:
            item += f" [[django://project/{project_id}]]"

        ok, msg = add_todo_to_journal(journal_dir, item)
        if ok:
            return (
                f"Task queued in today's journal for overnight dispatch:\n"
                f"`- [ ] {item}`\n\n"
                f"The Orchestrator will pick it up on the next scan."
            )
        return f"Failed to write task to journal: {msg}"

    def code_project_names(self) -> list[str]:
        """Return registered ``code_projects`` ids, or an empty list."""
        if self._pi_executor is None:
            return []
        status = self._pi_executor.status()
        projects = status.get("projects") or []
        return [str(name) for name in projects]

    def register_code_project(
        self,
        project: CodeProject,
        *,
        settings: "Settings | None" = None,
    ) -> None:
        """Attach *project* to the live Pi executor (creating one if needed)."""
        if settings is not None:
            settings.code_projects[project.name] = {
                "path": str(project.path),
                "default_branch": project.default_branch,
            }
        if self._pi_executor is None:
            if settings is None:
                raise CodeProjectError(
                    "Cannot register a code project: no Pi executor is attached."
                )
            executor = build_pi_executor(settings)
            if executor is None:
                raise CodeProjectError(
                    f"Failed to enable code-engineer after registering '{project.name}'."
                )
            self._pi_executor = executor
            return
        self._pi_executor.register_project(project)

    def resolve_agent_type(self, name: str) -> str | None:
        """Return the canonical agent type string for a given name/alias, or None."""
        return _AGENT_ALIASES.get(name.lower())

    def aliases_for_agent(self, agent_type: str) -> list[str]:
        """Return aliases that resolve to ``agent_type`` for routing prompts."""
        return [
            alias
            for alias, resolved in sorted(_AGENT_ALIASES.items())
            if resolved == agent_type
        ]

    def is_known_agent(self, name: str) -> bool:
        """Return True if the name resolves to a known agent type."""
        return name.lower() in _AGENT_ALIASES

    def list_skills(self) -> list[SkillDef]:
        """Return all loaded skill definitions."""
        return list(self._skills.values())

    def will_use_anthropic_backend(self, backend: str) -> bool:
        """Return True if a backend request resolves to the Claude worker."""
        worker = self._select_worker(backend)
        return worker is not None and worker is self._anthropic_worker

    def skills_summary(self) -> str:
        """Return a formatted string of available skills for system prompt injection."""
        if not self._skills:
            return "No delegation skills loaded."

        lines = ["## Agent Delegation Skills\n"]
        for skill in self._skills.values():
            lines.append(f"**{skill.display_name}** (`{skill.name}`)")
            lines.append(f"  {skill.description.splitlines()[0]}")
            if skill.when_to_use:
                lines.append(f"  Use when: {skill.when_to_use[0]}")
            lines.append("")

        backend_info = self._available_backends_summary()
        lines.append(f"Available backends: {backend_info}")
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Cloud hand-off
    # ------------------------------------------------------------------

    def routing_rules(self) -> Any:
        """The llm_routing rules, or defaults (no automatic hand-off)."""
        from engineering_hub.llm.routing import RoutingRules

        rules = getattr(self._profiles, "routing", None) if self._profiles else None
        return rules if rules is not None else RoutingRules()

    def route_task(
        self,
        agent_type: str,
        description: str,
        journaler_context: str = "",
        *,
        project_id: int | str | None = None,
        escalate: bool = False,
    ) -> Any:
        """Where an ``auto`` job would run, or None when routing is off."""
        rules = self.routing_rules()
        if not rules.enabled or self._profiles is None:
            return None
        from engineering_hub.llm.routing import (
            estimate_scope,
            loaded_file_labels,
            private_material,
            route,
        )

        scope = estimate_scope(
            rules,
            agent_type,
            description,
            journaler_context,
            notes=len(loaded_file_labels(journaler_context)),
            project=project_id,
            private_notes=private_material(
                journaler_context, getattr(self._profiles, "privacy", None)
            ),
            escalate=escalate,
        )
        return route(scope, rules, self._profiles)

    def _keep_local(self, decision: Any, because: str) -> Any:
        from engineering_hub.llm.routing import RouteDecision

        return RouteDecision(
            "local",
            self.routing_rules().local_profile or "auto",
            decision.scope,
            reasons=decision.reasons,
            kept_local_because=because,
        )

    def _cloud_project_refusal(self, backend: str, project_id: int | str | None) -> str | None:
        """A refusal when a client project would go to a cloud profile."""
        name = self._profile_name(backend)
        if name is None or project_id is None:
            return None
        try:
            profile = self._profiles.get(name)
        except Exception:
            return None
        if not profile.is_cloud or self.routing_rules().project_allowed(project_id):
            return None
        return (
            f"Not sent to {name}: project '{project_id}' stays on this machine. "
            "To allow the cloud for it, add it to llm_routing.cloud_projects in config."
        )

    def _confirm_message(
        self,
        agent_type: str,
        description: str,
        project_id: int | str | None,
        decision: Any,
    ) -> str:
        cmd = f"/agent {agent_type} {description}"
        if project_id is not None:
            cmd += f" --project {project_id}"
        cmd += f" --backend {decision.backend}"
        return (
            f"This job is bigger than the local model handles well "
            f"({'; '.join(decision.reasons)}). It would run on {decision.backend} "
            f"for about ${decision.est_cost_usd:.2f}, which is over the "
            f"${self.routing_rules().confirm_above_usd:.2f} confirm amount, so it "
            "hasn't run.\n\nTo run it in the cloud, send:\n"
            f"`{cmd}`\n\nTo keep it local, add `--backend mlx` (or your local profile)."
        )

    def _check_cloud_result(self, text: str) -> list[str]:
        """Links in a cloud answer that don't resolve in the local vault."""
        from engineering_hub.llm.routing import check_result, collect_org_ids

        if "[[" not in (text or ""):
            return []
        journal = self._worker_kwargs.get("org_journal_dir")
        settings = getattr(self._profiles, "settings", None)
        if journal is None and settings is not None:
            journal = getattr(settings, "org_journal_dir", None)
        if journal is None:
            return []
        journal = Path(journal).expanduser()
        roots = [journal, journal.parent]  # the roam root is the journal's parent
        try:
            ids = collect_org_ids([journal.parent])
            return check_result(text, roots=roots, known_ids=ids or None)
        except Exception as exc:  # never fail a finished run over the check
            logger.debug("Cloud result check skipped: %s", exc)
            return []

    def is_known_backend(self, backend: str) -> bool:
        """True for mlx/claude/auto and for any configured llm_profiles name."""
        if backend.lower() in {"mlx", "claude", "auto"}:
            return True
        return self._profile_name(backend) is not None

    def profile_names(self) -> list[str]:
        return self._profiles.names() if self._profiles is not None else []

    def _profile_name(self, backend: str) -> str | None:
        if self._profiles is None:
            return None
        for name in self._profiles.names():
            if name.lower() == backend.lower():
                return name
        return None

    def _profile_worker(self, name: str) -> AgentWorker | None:
        if name not in self._profile_workers:
            try:
                backend = self._profiles.build(name)
            except Exception as exc:
                logger.warning("Model profile %s unavailable: %s", name, exc)
                return None
            self._profile_workers[name] = AgentWorker(backend=backend, **self._worker_kwargs)
        return self._profile_workers[name]

    def _select_worker(self, backend: str) -> AgentWorker | None:
        """Select the appropriate AgentWorker for the given backend string."""
        effective = backend.lower() if backend.lower() != "auto" else self._default_backend

        profile = self._profile_name(effective)
        if profile is not None:
            return self._profile_worker(profile)

        if effective == "claude":
            if self._anthropic_worker:
                return self._anthropic_worker
            logger.warning("Claude backend requested but no anthropic_worker configured.")
            return None

        if effective == "mlx":
            return self._mlx_worker

        # auto: prefer Claude, fall back to MLX
        if self._anthropic_worker:
            return self._anthropic_worker
        return self._mlx_worker

    def _backend_label(self, requested: str, worker: AgentWorker) -> str:
        """Human-readable label for the backend actually used."""
        if worker is self._anthropic_worker:
            return "Claude API"
        for name, w in self._profile_workers.items():
            if w is worker:
                return self._profiles.get(name).label
        return "local MLX"

    def _skill_display_name(self, agent_type: str) -> str:
        skill = self._skills.get(agent_type)
        return skill.display_name if skill else agent_type.replace("-", " ").title()

    def _available_backends_summary(self) -> str:
        parts = ["local MLX (always available)"]
        if self._anthropic_worker:
            parts.append("Claude API (configured)")
        for name in self.profile_names():
            parts.append(f"{name} (model profile)")
        return ", ".join(parts)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _default_skills_dir() -> Path:
    """Return the default skills/ directory (repo root alongside prompts/)."""
    # Walk up from this file to find the repo root (contains pyproject.toml or skills/)
    here = Path(__file__).resolve()
    for parent in [here.parent, here.parent.parent, here.parent.parent.parent,
                   here.parent.parent.parent.parent]:
        candidate = parent / "skills"
        if candidate.is_dir():
            return candidate
    # Fallback: relative to cwd
    return Path("skills")
