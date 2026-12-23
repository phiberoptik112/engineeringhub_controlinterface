"""Agent type registry and configuration."""

from dataclasses import dataclass, field
from enum import Enum

from engineering_hub.core.constants import AgentType


class ModelClass(str, Enum):
    """Classification of agents by their prompting and model requirements.

    REASONING agents do structured evaluation, comparison, or synthesis without
    driving a tool loop.  TOOL_USE agents iterate over tool calls (search,
    file creation, API retrieval) to accomplish multi-step tasks.
    """

    REASONING = "reasoning"
    TOOL_USE = "tool_use"


@dataclass
class AgentConfig:
    """Configuration for an agent type."""

    agent_type: AgentType
    prompt_file: str
    model_class: ModelClass = ModelClass.REASONING
    tools: list[str] = field(default_factory=list)
    max_tokens: int = 4096
    model_override: str | None = None
    enabled: bool = True


# Default agent configurations
DEFAULT_AGENT_CONFIGS = {
    AgentType.RESEARCH: AgentConfig(
        agent_type=AgentType.RESEARCH,
        prompt_file="research-agent.txt",
        model_class=ModelClass.TOOL_USE,
        tools=["search_corpus", "search_memory", "search_vault", "ingest_files"],
        max_tokens=4096,
    ),
    AgentType.TECHNICAL_WRITER: AgentConfig(
        agent_type=AgentType.TECHNICAL_WRITER,
        prompt_file="technical-writer.txt",
        model_class=ModelClass.TOOL_USE,
        tools=["search_corpus", "search_memory", "search_vault", "ingest_files"],
        max_tokens=4096,
    ),
    AgentType.STANDARDS_CHECKER: AgentConfig(
        agent_type=AgentType.STANDARDS_CHECKER,
        prompt_file="standards-checker.txt",
        model_class=ModelClass.REASONING,
        tools=["view", "django_api"],
        max_tokens=4096,
    ),
    AgentType.REF_ENGINEER: AgentConfig(
        agent_type=AgentType.REF_ENGINEER,
        prompt_file="ref-engineer.txt",
        model_class=ModelClass.REASONING,
        tools=["web_search", "get_project_file", "get_standard_details"],
        max_tokens=4096,
        enabled=False,  # Phase 5
    ),
    AgentType.EVALUATOR: AgentConfig(
        agent_type=AgentType.EVALUATOR,
        prompt_file="evaluator.txt",
        model_class=ModelClass.REASONING,
        tools=["get_project_file", "view"],
        max_tokens=4096,
        enabled=False,  # Phase 5
    ),
    AgentType.TECHNICAL_REVIEWER: AgentConfig(
        agent_type=AgentType.TECHNICAL_REVIEWER,
        prompt_file="technical-reviewer.txt",
        model_class=ModelClass.TOOL_USE,
        tools=["search_corpus", "search_memory", "search_vault", "ingest_files"],
        max_tokens=8000,
    ),
    AgentType.WEEKLY_REVIEWER: AgentConfig(
        agent_type=AgentType.WEEKLY_REVIEWER,
        prompt_file="weekly-reviewer.txt",
        model_class=ModelClass.REASONING,
        tools=[],
        max_tokens=6000,
    ),
    AgentType.LATEX_WRITER: AgentConfig(
        agent_type=AgentType.LATEX_WRITER,
        prompt_file="latex-writer.txt",
        model_class=ModelClass.TOOL_USE,
        tools=["create_file", "view", "django_api"],
        max_tokens=8000,
    ),
    AgentType.PANNING_FOR_GOLD: AgentConfig(
        agent_type=AgentType.PANNING_FOR_GOLD,
        prompt_file="panning-for-gold.txt",
        model_class=ModelClass.REASONING,
        tools=[],
        max_tokens=12000,
    ),
    # code-engineer executes via the external Pi coding agent (PiExecutor), not an
    # LLMBackend, so model_class/tools are inert here — kept for enable/max_tokens plumbing.
    AgentType.CODE_ENGINEER: AgentConfig(
        agent_type=AgentType.CODE_ENGINEER,
        prompt_file="code-engineer.txt",
        model_class=ModelClass.TOOL_USE,
        tools=[],
        max_tokens=8000,
    ),
    AgentType.ZETTELKASTEN_CURATOR: AgentConfig(
        agent_type=AgentType.ZETTELKASTEN_CURATOR,
        prompt_file="zettelkasten-curator.txt",
        model_class=ModelClass.REASONING,
        tools=["search_memory", "search_vault"],
        max_tokens=6000,
    ),
    AgentType.LVT_TASK_EXTRACTOR: AgentConfig(
        agent_type=AgentType.LVT_TASK_EXTRACTOR,
        prompt_file="lvt-task-extractor.txt",
        model_class=ModelClass.REASONING,
        tools=[],
        max_tokens=6000,
    ),
    AgentType.COORDINATION_ANALYST: AgentConfig(
        agent_type=AgentType.COORDINATION_ANALYST,
        prompt_file="coordination-analyst.txt",
        model_class=ModelClass.REASONING,
        tools=[],
        max_tokens=4096,
    ),
    AgentType.ACOUSTIC_SIM_EXPERT: AgentConfig(
        agent_type=AgentType.ACOUSTIC_SIM_EXPERT,
        prompt_file="acoustic-sim-expert.txt",
        model_class=ModelClass.TOOL_USE,
        tools=["search_corpus", "search_memory", "search_vault", "ingest_files"],
        max_tokens=6000,
    ),
    AgentType.RENTAL_SCOUT: AgentConfig(
        agent_type=AgentType.RENTAL_SCOUT,
        prompt_file="rental-scout.txt",
        model_class=ModelClass.TOOL_USE,
        tools=[
            "rental_get_criteria",
            "rental_update_criteria",
            "rental_run_scan",
            "rental_get_top_matches",
            "rental_get_listing_stats",
            "rental_format_digest_for_org",
            "rental_clear_seen_listings",
            "rental_add_journal_task",
            "search_memory",
            "search_vault",
        ],
        max_tokens=6000,
    ),
    AgentType.BLENDER: AgentConfig(
        agent_type=AgentType.BLENDER,
        prompt_file="blender.txt",
        model_class=ModelClass.TOOL_USE,
        tools=[
            "blender_health",
            "blender_list_tools",
            "blender_execute",
            "search_memory",
            "search_vault",
        ],
        max_tokens=6000,
    ),
    AgentType.HORN_ITERATOR: AgentConfig(
        agent_type=AgentType.HORN_ITERATOR,
        prompt_file="horn-iterator.txt",
        model_class=ModelClass.TOOL_USE,
        tools=[
            "horn_get_defaults",
            "horn_evaluate_design",
            "horn_run_sweep",
            "horn_export_results",
            "search_memory",
            "search_vault",
        ],
        max_tokens=6000,
    ),
    AgentType.CAREER_COACH: AgentConfig(
        agent_type=AgentType.CAREER_COACH,
        prompt_file="career-coach.txt",
        model_class=ModelClass.REASONING,
        tools=[],
        max_tokens=6000,
    ),
    AgentType.PRODUCT_MANAGER: AgentConfig(
        agent_type=AgentType.PRODUCT_MANAGER,
        prompt_file="product-manager.txt",
        model_class=ModelClass.REASONING,
        tools=[],
        max_tokens=6000,
    ),
    AgentType.COMPLIANCE_ADVISOR: AgentConfig(
        agent_type=AgentType.COMPLIANCE_ADVISOR,
        prompt_file="compliance-advisor.txt",
        model_class=ModelClass.REASONING,
        tools=[],
        max_tokens=6000,
    ),
    AgentType.TIMESHEET_REVIEWER: AgentConfig(
        agent_type=AgentType.TIMESHEET_REVIEWER,
        prompt_file="timesheet-reviewer.txt",
        model_class=ModelClass.REASONING,
        tools=[],
        max_tokens=6000,
    ),
}


class AgentRegistry:
    """Registry of available agent types and their configurations."""

    def __init__(self) -> None:
        """Initialize with default configurations."""
        self._configs = dict(DEFAULT_AGENT_CONFIGS)

    def get_config(self, agent_type: AgentType) -> AgentConfig | None:
        """Get configuration for an agent type."""
        return self._configs.get(agent_type)

    def get_model_class(self, agent_type: AgentType) -> ModelClass:
        """Return the model class for *agent_type*, defaulting to REASONING."""
        config = self._configs.get(agent_type)
        return config.model_class if config else ModelClass.REASONING

    def is_enabled(self, agent_type: AgentType) -> bool:
        """Check if an agent type is enabled."""
        config = self._configs.get(agent_type)
        return config is not None and config.enabled

    def get_enabled_agents(self) -> list[AgentType]:
        """Get list of enabled agent types."""
        return [
            agent_type
            for agent_type, config in self._configs.items()
            if config.enabled
        ]

    def enable_agent(self, agent_type: AgentType) -> None:
        """Enable an agent type."""
        if agent_type in self._configs:
            self._configs[agent_type].enabled = True

    def disable_agent(self, agent_type: AgentType) -> None:
        """Disable an agent type."""
        if agent_type in self._configs:
            self._configs[agent_type].enabled = False

    def update_config(self, agent_type: AgentType, **kwargs: object) -> None:
        """Update configuration for an agent type."""
        if agent_type in self._configs:
            config = self._configs[agent_type]
            for key, value in kwargs.items():
                if hasattr(config, key):
                    setattr(config, key, value)
