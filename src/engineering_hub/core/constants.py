"""Constants and enums for Engineering Hub."""

from enum import Enum


class TaskStatus(str, Enum):
    """Status values for tasks in shared notes."""

    PENDING = "PENDING"
    IN_PROGRESS = "IN_PROGRESS"
    COMPLETED = "COMPLETED"
    BLOCKED = "BLOCKED"


class AgentType(str, Enum):
    """Available agent types."""

    RESEARCH = "research"
    TECHNICAL_WRITER = "technical-writer"
    STANDARDS_CHECKER = "standards-checker"
    REF_ENGINEER = "ref_engineer"
    EVALUATOR = "evaluator"
    TECHNICAL_REVIEWER = "technical-reviewer"
    WEEKLY_REVIEWER = "weekly-reviewer"
    LATEX_WRITER = "latex-writer"
    PANNING_FOR_GOLD = "panning-for-gold"
    CODE_ENGINEER = "code-engineer"
    ZETTELKASTEN_CURATOR = "zettelkasten-curator"
    LVT_TASK_EXTRACTOR = "lvt-task-extractor"
    COORDINATION_ANALYST = "coordination-analyst"
    ACOUSTIC_SIM_EXPERT = "acoustic-sim-expert"
    RENTAL_SCOUT = "rental-scout"
    BLENDER = "blender"
    HORN_ITERATOR = "horn-iterator"
    CAREER_COACH = "career-coach"
    PRODUCT_MANAGER = "product-manager"
    COMPLIANCE_ADVISOR = "compliance-advisor"
    TIMESHEET_REVIEWER = "timesheet-reviewer"


def is_ingest_task(description: str) -> bool:
    """Check if task description indicates a file ingest action."""
    desc_lower = description.lower()
    return "ingest" in desc_lower and ("from" in desc_lower or "source" in desc_lower)


# Default agent for unknown types
DEFAULT_AGENT = AgentType.RESEARCH

# Mapping of agent types to their prompt files
AGENT_PROMPT_FILES = {
    AgentType.RESEARCH: "research-agent.txt",
    AgentType.TECHNICAL_WRITER: "technical-writer.txt",
    AgentType.STANDARDS_CHECKER: "standards-checker.txt",
    AgentType.REF_ENGINEER: "ref-engineer.txt",
    AgentType.EVALUATOR: "evaluator.txt",
    AgentType.TECHNICAL_REVIEWER: "technical-reviewer.txt",
    AgentType.WEEKLY_REVIEWER: "weekly-reviewer.txt",
    AgentType.LATEX_WRITER: "latex-writer.txt",
    AgentType.PANNING_FOR_GOLD: "panning-for-gold.txt",
    AgentType.CODE_ENGINEER: "code-engineer.txt",
    AgentType.ZETTELKASTEN_CURATOR: "zettelkasten-curator.txt",
    AgentType.LVT_TASK_EXTRACTOR: "lvt-task-extractor.txt",
    AgentType.COORDINATION_ANALYST: "coordination-analyst.txt",
    AgentType.ACOUSTIC_SIM_EXPERT: "acoustic-sim-expert.txt",
    AgentType.RENTAL_SCOUT: "rental-scout.txt",
    AgentType.BLENDER: "blender.txt",
    AgentType.HORN_ITERATOR: "horn-iterator.txt",
    AgentType.CAREER_COACH: "career-coach.txt",
    AgentType.PRODUCT_MANAGER: "product-manager.txt",
    AgentType.COMPLIANCE_ADVISOR: "compliance-advisor.txt",
    AgentType.TIMESHEET_REVIEWER: "timesheet-reviewer.txt",
}


# Agent names and short aliases accepted in journal tasks (``- [ ] @career: ...``)
# and Journaler ``/agent`` commands, mapped to canonical agent type values.
AGENT_ALIASES: dict[str, str] = {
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
