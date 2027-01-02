"""Command-line interface for Engineering Hub."""

import argparse
import logging
import shlex
import sys
from datetime import date
from pathlib import Path
from urllib.parse import urlparse

from rich.console import Console
from rich.logging import RichHandler
from rich.markdown import Markdown
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from engineering_hub import herdr_status
from engineering_hub.actions.file_ingest import read_path_content_for_load
from engineering_hub.code.project_registry import CodeProjectError
from engineering_hub.code.project_setup import (
    attach_code_project,
    create_scratch_project,
    default_scratch_name,
    prepare_existing_project,
    scratch_root_for,
)
from engineering_hub.config.loader import find_config_file
from engineering_hub.config.settings import Settings
from engineering_hub.journaler.chat_server import run_agent_command
from engineering_hub.journaler.code_project_recovery import (
    CodeProjectRecovery,
    resolve_project_choice,
)
from engineering_hub.journaler.project_slash import handle_project_slash_command
from engineering_hub.journaler.constants import (
    DEFAULT_JOURNALER_MLX_MODEL_ID,
    JOURNALER_CONVERSATION_EXPORT_DIRNAME,
)
from engineering_hub.journaler.engine import (
    SUPPORTED_EXTENSIONS,
    ConversationEngine,
    _is_model_cached,
)
from engineering_hub.journaler.file_browser import browse_load_files, browse_org_roam
from engineering_hub.journaler.load_slash import parse_load_slash
from engineering_hub.journaler.output_limit import (
    Action,
    GenerationOutcome,
    OutputLimitConfig,
)
from engineering_hub.journaler.model_profiles import (
    JournalerChatModelContext,
    JournalerModelSpec,
    build_journaler_mlx_backend,
    effective_generation_max_tokens,
    ensure_spec_model_path,
    journaler_model_display_label,
    journaler_slash_model_command,
    model_status_data,
    parse_model_slash_message,
    resolve_journaler_model_spec,
    spec_from_journaler_config,
)
from engineering_hub.horn_iterator import service as horn_service
from engineering_hub.journaler.timesheet_slash import handle_timesheet_slash_command
from engineering_hub.memory.service import MemoryService
from engineering_hub.orchestration.orchestrator import Orchestrator
from engineering_hub.search import build_agent_search_provider_from_settings
from engineering_hub.zettelkasten import (
    apply_proposal_batch,
    create_proposal_batch,
    detect_candidates,
    load_proposal_batch,
)
from engineering_hub.zettelkasten.proposals import write_proposal_batch
from engineering_hub.zettelkasten.state import ZettelkastenState, default_state_path

console = Console()


class JournalerChatExit(Exception):
    """Raised to leave the interactive journaler chat loop (e.g. /exit)."""


class _ExportSlashHelp(Exception):
    """Print /export usage in chat (not an error)."""


def _export_slash_usage() -> str:
    return (
        "/export — same as `engineering-hub journaler export` (transcript → org).\n\n"
        "With no -o / --note / --find-title / --new-node, exports are written under\n"
        f"  <org-roam>/{JOURNALER_CONVERSATION_EXPORT_DIRNAME}/\n"
        "as a new org-roam node (CLI `journaler export` still prints to stdout by default).\n\n"
        "Examples:\n"
        "  /export\n"
        "  /export --summarize\n"
        "  /export -o ~/org-roam/exports/chat.org\n"
        "  /export --note ~/org-roam/note.org --heading \"Journaler capture\"\n"
        "  /export --find-title \"Phase B\" --heading \"Journaler capture\"\n"
        "  /export --new-node \"Chat export 2026-04-07\"\n\n"
        "Flags:\n"
        "  --jsonl PATH    transcript (default: .journaler/conversation.jsonl)\n"
        "  --summarize     MLX: * Summary + * Open TODOs (loads model)\n"
        "  -o, --output    write org body to file\n"
        "  --note PATH     append under --heading\n"
        "  --heading TEXT  (default: Journaler export)\n"
        "  --find-title    match single #+title: under org-roam\n"
        "  --new-node      create roam node with this title\n"
        "  --help          this text\n"
    )


def _parse_slash_export_args(raw: str) -> argparse.Namespace:
    """Parse `/export ...` using shell-like quoting (see :func:`shlex.split`)."""
    try:
        tokens = shlex.split(raw, posix=True)
    except ValueError as exc:
        raise ValueError(str(exc)) from exc
    if not tokens or tokens[0] != "/export":
        raise ValueError("expected /export")
    if len(tokens) == 2 and tokens[1] in ("--help", "-h", "help"):
        raise _ExportSlashHelp()
    ns = argparse.Namespace(
        jsonl=None,
        summarize=False,
        export_format="raw",
        output=None,
        note=None,
        heading="Journaler export",
        find_title=None,
        new_node=None,
    )
    i = 1
    while i < len(tokens):
        t = tokens[i]
        if t == "--summarize":
            ns.summarize = True
            i += 1
        elif t == "--format":
            i += 1
            if i >= len(tokens):
                raise ValueError("--format requires a value")
            if tokens[i] != "raw":
                raise ValueError("only --format raw is supported")
            ns.export_format = "raw"
            i += 1
        elif t == "--jsonl":
            i += 1
            if i >= len(tokens):
                raise ValueError("--jsonl requires a path")
            ns.jsonl = tokens[i]
            i += 1
        elif t in ("-o", "--output"):
            i += 1
            if i >= len(tokens):
                raise ValueError(f"{t} requires a path")
            ns.output = tokens[i]
            i += 1
        elif t == "--note":
            i += 1
            if i >= len(tokens):
                raise ValueError("--note requires a path")
            ns.note = tokens[i]
            i += 1
        elif t == "--heading":
            i += 1
            if i >= len(tokens):
                raise ValueError("--heading requires text")
            ns.heading = tokens[i]
            i += 1
        elif t == "--find-title":
            i += 1
            if i >= len(tokens):
                raise ValueError("--find-title requires a fragment")
            ns.find_title = tokens[i]
            i += 1
        elif t == "--new-node":
            i += 1
            if i >= len(tokens):
                raise ValueError("--new-node requires a title")
            ns.new_node = tokens[i]
            i += 1
        else:
            raise ValueError(
                f"unknown argument {t!r} — type `/export --help` for usage"
            )
    return ns


def _execute_journaler_export(
    args: argparse.Namespace,
    *,
    settings: Settings,
    config: object,
    spec: object,
    log: Console,
    body_to_stdout: bool,
    chat_default_roam_export: bool = False,
) -> int:
    """Shared implementation for `journaler export` CLI and `/export` in chat.

    When *body_to_stdout* is True (CLI default), raw body is written to
    ``sys.stdout`` if no file/note/new-node target consumed it.

    When *chat_default_roam_export* is True and nothing else consumed the body,
    writes a new node under the configured org-roam root, in the
    ``conversation_exports`` subdirectory (see
    :data:`~engineering_hub.journaler.constants.JOURNALER_CONVERSATION_EXPORT_DIRNAME`).

    When *body_to_stdout* is False and *chat_default_roam_export* is False, the
    export body is printed with Rich markup escaped (legacy behavior).
    """
    from engineering_hub.journaler.conversation_export import (
        build_summarize_prompt,
        load_transcript,
        postprocess_model_org,
        render_raw_org,
        transcript_to_plain_text,
    )
    from engineering_hub.journaler.engine import ConversationEngine
    from engineering_hub.journaler.org_writer import (
        append_to_heading,
        create_org_node,
        find_org_by_title,
    )

    note_path_str = getattr(args, "note", None)
    find_title = getattr(args, "find_title", None)
    new_node_title = getattr(args, "new_node", None)
    summarize = getattr(args, "summarize", False)
    heading = (getattr(args, "heading", None) or "Journaler export").strip() or "Journaler export"
    jsonl_override = getattr(args, "jsonl", None)
    output_path = getattr(args, "output", None)
    export_format = getattr(args, "export_format", None) or "raw"

    if note_path_str and find_title:
        log.print("[red]Error:[/red] Use either --note or --find-title, not both.")
        return 1
    if new_node_title and (note_path_str or find_title):
        log.print(
            "[red]Error:[/red] --new-node cannot be combined with --note or --find-title."
        )
        return 1

    state_dir = settings.journaler_state_dir
    from engineering_hub.journaler.conversations_config import (
        build_store_from_config,
        conversations_config_from_settings,
        resolve_transcript_path,
    )

    conv_cfg = conversations_config_from_settings(settings)
    store = build_store_from_config(state_dir, conv_cfg)
    default_jsonl = resolve_transcript_path(state_dir, store=store)
    jsonl_path = (
        Path(jsonl_override).expanduser().resolve()
        if jsonl_override
        else default_jsonl
    )

    if not jsonl_path.is_file():
        log.print(f"[yellow]No transcript at {jsonl_path}[/yellow]")
        return 0

    turns = load_transcript(jsonl_path)
    if not turns:
        log.print("[dim]Transcript is empty; nothing to export.[/dim]")
        return 0

    org_roam_dir = settings.org_journal_dir.parent

    if summarize:
        log.print("[bold]Loading model for summarized export...[/bold]")
        backend = build_journaler_mlx_backend(spec, settings=settings)
        engine = ConversationEngine(
            backend=backend,
            system_prompt="You format chat transcripts into Emacs org mode.",
            log_dir=state_dir,
            max_tokens=getattr(spec, "max_tokens", 4096),
            pressure_config=config.get_pressure_config(),
            model_context_window=getattr(spec, "model_context_window", 32768),
            corpus_service=getattr(config, "corpus_service", None),
            load_file_budget=config.get_load_file_budget(),
        )
        prompt = build_summarize_prompt(transcript_to_plain_text(turns))
        cap = min(1200, getattr(spec, "max_tokens", 4096))
        raw_out = engine._raw_complete(prompt, cap)
        body = postprocess_model_org(raw_out)
    else:
        if export_format != "raw":
            log.print(f"[red]Error:[/red] Unknown export format {export_format!r}.")
            return 1
        body = render_raw_org(turns)

    target_note_resolved: Path | None = None
    if find_title:
        ok, matches = find_org_by_title(org_roam_dir, find_title)
        if not ok:
            log.print(f"[red]Error:[/red] Could not search org-roam in {org_roam_dir}")
            return 1
        if len(matches) == 0:
            log.print(f"[yellow]No note with #+title containing {find_title!r}[/yellow]")
            return 1
        if len(matches) > 1:
            log.print(
                f"[red]Error:[/red] Title fragment {find_title!r} matched multiple notes:"
            )
            for p in matches:
                log.print(f"  {p}")
            return 1
        target_note_resolved = matches[0]

    if note_path_str:
        target_note_resolved = Path(note_path_str).expanduser().resolve()

    wrote_file = False
    if new_node_title:
        ok, msg = create_org_node(org_roam_dir, new_node_title, body=body)
        if ok:
            log.print(f"[green]{escape(msg)}[/green]")
        else:
            log.print(f"[red]{escape(msg)}[/red]")
            return 1
        wrote_file = True
    elif target_note_resolved is not None:
        ok, msg = append_to_heading(
            target_note_resolved,
            heading,
            body,
            create_heading_if_missing=True,
        )
        color = "green" if ok else "red"
        log.print(f"[{color}]{escape(msg)}[/{color}]")
        if not ok:
            return 1
        wrote_file = True

    if output_path:
        outp = Path(output_path).expanduser().resolve()
        outp.parent.mkdir(parents=True, exist_ok=True)
        outp.write_text(body, encoding="utf-8")
        log.print(f"[dim]Wrote {outp}[/dim]")
        wrote_file = True

    if not wrote_file:
        if chat_default_roam_export:
            export_dir = org_roam_dir / JOURNALER_CONVERSATION_EXPORT_DIRNAME
            export_dir.mkdir(parents=True, exist_ok=True)
            ok, msg = create_org_node(
                export_dir,
                "Journaler chat export",
                filetags=["journaler-export"],
                body=body,
            )
            color = "green" if ok else "red"
            log.print(f"[{color}]{escape(msg)}[/{color}]")
            return 0 if ok else 1
        if body_to_stdout:
            sys.stdout.write(body)
        else:
            log.print(escape(body))

    return 0


_NOISY_LOGGERS = (
    "httpx",
    "httpcore",
    "huggingface_hub",
    "transformers",
    "sentence_transformers",
    "urllib3",
)


def setup_logging(verbose: bool = False) -> None:
    """Set up logging with rich handler."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(message)s",
        datefmt="[%X]",
        handlers=[RichHandler(console=console, rich_tracebacks=True)],
    )
    if not verbose:
        for name in _NOISY_LOGGERS:
            logging.getLogger(name).setLevel(logging.WARNING)


def load_settings(config_path: Path | None = None) -> Settings:
    """Load settings from config file and environment."""
    if config_path is None:
        config_path = find_config_file()

    if config_path:
        console.print(f"[dim]Loading config from: {config_path}[/dim]")
        return Settings.from_yaml(config_path)

    return Settings()


def _validate_llm_settings(settings: Settings) -> int | None:
    """Validate LLM provider settings. Returns an error code or None if OK."""
    provider = settings.llm_provider.lower()
    if provider == "anthropic" and not settings.anthropic_api_key.get_secret_value():
        console.print(
            "[red]Error:[/red] Anthropic API key not set. "
            "Set ENGINEERING_HUB_ANTHROPIC_API_KEY or add to config."
        )
        return 1
    if provider == "mlx" and not settings.mlx_model_path:
        console.print(
            "[red]Error:[/red] MLX model path not set. "
            "Set mlx.model_path in config or ENGINEERING_HUB_MLX_MODEL_PATH."
        )
        return 1
    if provider == "ollama" and not settings.ollama_chat_model:
        console.print(
            "[red]Error:[/red] Ollama chat model not set. "
            "Set ollama.chat_model in config (e.g. 'llama3.1:8b')."
        )
        return 1
    return None


def _apply_cli_overrides(settings: Settings, args: argparse.Namespace) -> Settings:
    """Apply CLI flag overrides (--docker, --llm-provider) to settings."""
    overrides: dict = {}
    if getattr(args, "docker", None) is not None:
        overrides["docker_enabled"] = args.docker
    if getattr(args, "llm_provider_override", None):
        overrides["llm_provider"] = args.llm_provider_override
    if not overrides:
        return settings
    return settings.model_copy(update=overrides)


def _configure_director_gate(settings: Settings) -> None:
    """Route agent-written journal text into the director's review queue.

    Off when ``director.queue_journal_writes`` is false; then agents write
    straight into the journal as before.
    """
    from engineering_hub.director.gate import JournalGate, configure_gate
    from engineering_hub.director.queue import ReviewQueue

    if not settings.director_queue_journal_writes:
        configure_gate(None)
        return
    configure_gate(
        JournalGate(
            ReviewQueue.for_state_dir(settings.journaler_state_dir),
            quiet_seconds=settings.director_quiet_seconds,
        )
    )


def cmd_start(args: argparse.Namespace) -> int:
    """Start the orchestrator."""
    settings = _apply_cli_overrides(load_settings(args.config), args)
    _configure_director_gate(settings)

    if err := _validate_llm_settings(settings):
        return err

    if not settings.django_api_token.get_secret_value():
        console.print(
            "[yellow]Warning:[/yellow] Django API token not set. "
            "API calls will fail."
        )

    parsed_url = urlparse(settings.django_api_url)
    if parsed_url.scheme == "http" and parsed_url.hostname not in ("localhost", "127.0.0.1", "::1"):
        console.print(
            "[yellow]Warning:[/yellow] Django API URL uses plain HTTP with a remote host. "
            "API tokens will be sent in cleartext. Consider using HTTPS."
        )

    if not settings.notes_file.exists():
        console.print(
            f"[red]Error:[/red] Notes file not found: {settings.notes_file}\n"
            "Create the file or run 'engineering-hub init' to set up workspace."
        )
        return 1

    provider = settings.llm_provider.lower()
    console.print("[bold green]Starting Engineering Hub...[/bold green]")
    console.print(f"  Provider: {provider}")
    if provider == "mlx":
        console.print(f"  MLX Model: {settings.mlx_model_path}")
    elif provider == "ollama":
        console.print(f"  Ollama Model: {settings.ollama_chat_model}")
        console.print(f"  Ollama Host: {settings.ollama_host}")
    else:
        console.print(f"  Model: {settings.anthropic_model}")
    if settings.docker_enabled:
        console.print(f"  Docker: enabled (image={settings.docker_task_image})")
    console.print(f"  Notes: {settings.notes_file}")
    console.print(f"  Outputs: {settings.output_dir}")

    herdr_status.configure(
        agent="orchestrator",
        resume_argv=["engineering-hub", *sys.argv[1:]],
    )
    try:
        orchestrator = Orchestrator(settings)
        orchestrator.run()
    except KeyboardInterrupt:
        console.print("\n[yellow]Shutting down...[/yellow]")
    except Exception as e:
        console.print(f"[red]Error:[/red] {e}")
        return 1

    return 0


def cmd_status(args: argparse.Namespace) -> int:
    """Show orchestrator status."""
    settings = load_settings(args.config)

    table = Table(title="Engineering Hub Status")
    table.add_column("Setting", style="cyan")
    table.add_column("Value", style="green")

    table.add_row("Workspace", str(settings.workspace_dir))

    if settings.use_org_mode:
        notes_display = str(settings.org_journal_dir)
        notes_exists = settings.org_journal_dir.exists()
        table.add_row("Task Source (org)", notes_display)
        table.add_row("Org Journal Exists", "✓" if notes_exists else "✗")
    else:
        table.add_row("Notes File", str(settings.notes_file))
        table.add_row("Notes Exists", "✓" if settings.notes_file.exists() else "✗")

    table.add_row("Output Dir", str(settings.output_dir))
    table.add_row("Django API", settings.django_api_url)
    has_token = "✓ Set" if settings.django_api_token.get_secret_value() else "✗ Not set"
    table.add_row("Django Token", has_token)

    provider = settings.llm_provider.lower()
    table.add_row("LLM Provider", provider)
    if provider == "mlx":
        table.add_row("MLX Model", settings.mlx_model_path or "✗ Not set")
    else:
        has_key = "✓ Set" if settings.anthropic_api_key.get_secret_value() else "✗ Not set"
        table.add_row("Anthropic Key", has_key)
        table.add_row("Model", settings.anthropic_model)

    console.print(table)

    # Show pending tasks
    from engineering_hub.notes.manager import SharedNotesManager

    if settings.use_org_mode:
        notes_path = settings.org_journal_dir
        path_exists = settings.org_journal_dir.exists()
    else:
        notes_path = settings.notes_file
        path_exists = settings.notes_file.exists()

    if path_exists:
        manager = SharedNotesManager(
            notes_path,
            use_journal_mode=settings.use_journal_mode,
            journal_categories=settings.journal_categories,
            use_org_mode=settings.use_org_mode,
            org_task_sections=settings.org_task_sections,
            org_lookback_days=settings.org_lookback_days,
            pending_tasks_file=settings.resolved_journaler_pending_tasks_file
            if settings.use_org_mode
            else None,
        )
        pending = manager.get_pending_tasks()

        if pending:
            console.print(f"\n[bold]Pending Tasks ({len(pending)}):[/bold]")
            for task in pending:
                console.print(f"  • @{task.agent}: {task.description[:60]}")
        else:
            console.print("\n[dim]No pending tasks[/dim]")

    return 0


def cmd_run_once(args: argparse.Namespace) -> int:
    """Run once to process all pending tasks, then exit."""
    settings = _apply_cli_overrides(load_settings(args.config), args)
    _configure_director_gate(settings)

    if err := _validate_llm_settings(settings):
        return err

    if not settings.notes_file.exists():
        console.print(f"[red]Error:[/red] Notes file not found: {settings.notes_file}")
        return 1

    console.print("[bold]Processing pending tasks...[/bold]")

    herdr_status.configure(
        agent="orchestrator",
        resume_argv=["engineering-hub", *sys.argv[1:]],
    )
    try:
        orchestrator = Orchestrator(settings)
        results = orchestrator.process_pending_now()

        if not results:
            console.print("[dim]No pending tasks to process[/dim]")
            return 0

        # Show results
        success_count = sum(1 for r in results if r.success)
        fail_count = len(results) - success_count

        console.print("\n[bold]Results:[/bold]")
        console.print(f"  ✓ Completed: {success_count}")
        console.print(f"  ✗ Failed: {fail_count}")

        for result in results:
            if result.success:
                console.print(
                    f"  [green]✓[/green] @{result.task.agent}: {result.task.description[:40]}..."
                )
                if result.output_path:
                    console.print(f"    Output: {result.output_path}")
            else:
                console.print(
                    f"  [red]✗[/red] @{result.task.agent}: {result.task.description[:40]}..."
                )
                console.print(f"    Error: {result.error_message}")

        return 0 if fail_count == 0 else 1

    except Exception as e:
        console.print(f"[red]Error:[/red] {e}")
        return 1


def cmd_init(args: argparse.Namespace) -> int:
    """Initialize workspace with template files."""
    workspace = Path(args.workspace).expanduser()

    if workspace.exists() and not args.force:
        console.print(
            f"[yellow]Warning:[/yellow] Workspace already exists: {workspace}\n"
            "Use --force to overwrite."
        )
        return 1

    console.print(f"[bold]Initializing workspace at: {workspace}[/bold]")

    # Create directories
    (workspace / "outputs" / "research").mkdir(parents=True, exist_ok=True)
    (workspace / "outputs" / "docs").mkdir(parents=True, exist_ok=True)
    (workspace / "outputs" / "analysis").mkdir(parents=True, exist_ok=True)

    # Create config.yaml
    config_content = f"""# Engineering Hub Configuration
django:
  api_url: "http://localhost:8000/api"
  # api_token: "your-token-here"  # Or set ENGINEERING_HUB_DJANGO_API_TOKEN
  cache_ttl: 300

anthropic:
  # api_key: "your-key-here"  # Or set ENGINEERING_HUB_ANTHROPIC_API_KEY
  model: "claude-sonnet-5-6"
  max_tokens: 4096

workspace:
  dir: "{workspace}"

journal:
  use_journal_mode: true
  categories:
    "Project Work to-do": "research"
    "Technical Writing Work": "technical-writer"
    "Thoughts to Expand or Clarify": "research"
"""
    (workspace / "config.yaml").write_text(config_content)
    console.print("  ✓ Created config.yaml")

    # Create journal.md (default) and shared-notes.md (legacy)
    journal_content = """---
workspace: engineering-hub
sync_url: http://localhost:8000/api
---

# Engineering Hub Journal

## {today}

### Incoming Comms
- 

### Project Work to-do
- [ ] 

### Technical Writing Work
- [ ] 

### Thoughts to Expand or Clarify
- [ ] 

## Agent Communication Thread

<!-- Agent messages will be appended here -->

## Engineering Log

<!-- Dated entries with decisions and findings -->
"""
    today = date.today().isoformat()
    journal_content = journal_content.replace("{today}", today)

    (workspace / "journal.md").write_text(journal_content)
    console.print("  ✓ Created journal.md")

    # Legacy shared-notes.md for users who set use_journal_mode: false
    notes_content = """---
workspace: engineering-hub
sync_url: http://localhost:8000/api
---

# Engineering Hub - Shared Notes

## Active Engineering Tasks

<!-- Add tasks here using the format:
### @agent-name: PENDING
> Project: [[django://project/ID]]
> Task: Description of what to do
> Deliverable: [[/outputs/research/filename.md]]
-->

## Agent Communication Thread

<!-- Agent messages will be appended here -->

## Project Context Cache

<!-- Auto-updated project info from Django -->

## Engineering Log

<!-- Dated entries with decisions and findings -->
"""
    (workspace / "shared-notes.md").write_text(notes_content)
    console.print("  ✓ Created shared-notes.md")

    console.print("\n[green]Workspace initialized![/green]")
    console.print("\nNext steps:")
    console.print("  1. Edit config.yaml and add your API tokens")
    console.print("  2. Add tasks to journal.md (use - [ ] under category sections)")
    console.print(
        '     Example: - [ ] Draft report for [[django://project/25]] '
        "→ [[/outputs/docs/report.md]]",
        markup=False,
    )
    console.print("  3. Run: engineering-hub start")

    return 0


def cmd_weekly_review(args: argparse.Namespace) -> int:
    """Run the weekly reviewer agent and write a synthesis report."""
    settings = load_settings(args.config)

    if err := _validate_llm_settings(settings):
        return err

    from engineering_hub.agents.backends import create_backend
    from engineering_hub.agents.worker import AgentWorker
    from engineering_hub.orchestration.weekly_review_builder import WeeklyReviewBuilder

    builder = WeeklyReviewBuilder(settings)
    output_path = (
        Path(args.output).expanduser()
        if args.output
        else builder.default_output_path()
    )
    context = builder.build_context(
        days=args.days, focus=args.focus, output_path=output_path
    )

    backend = create_backend(settings)
    worker = AgentWorker(
        backend=backend,
        prompts_dir=settings.prompts_dir,
        output_dir=settings.output_dir,
    )

    console.print("[bold]Running weekly reviewer...[/bold]")
    try:
        worker.run_weekly_review(context=context, output_path=output_path)
    except Exception as exc:
        console.print(f"[red]Error:[/red] Weekly review failed: {exc}")
        return 1

    console.print("[bold green]Weekly review complete![/bold green]")
    console.print(f"  Report: {output_path}")
    return 0


def cmd_mcp_server(args: argparse.Namespace) -> int:
    """Start the local MCP server."""
    from engineering_hub.mcp.server import run_server

    transport = args.transport

    if transport == "stdio":
        logging.basicConfig(level=logging.WARNING, stream=sys.stderr)
    else:
        setup_logging(args.verbose)
        console.print(
            f"[bold green]Starting MCP server ({transport}) "
            f"on {args.host}:{args.port}[/bold green]"
        )

    run_server(transport=transport, host=args.host, port=args.port)
    return 0


def _read_chat_line(prompt: str) -> str | None:
    """Read a line; Ctrl-C / EOF returns ``None`` without leaving chat.

    Used by the code-project recovery prompts, which are real stdin waits.
    """
    herdr_status.report("blocked", "choose a code project", agent="journaler")
    try:
        return input(prompt).strip()
    except (KeyboardInterrupt, EOFError):
        return None
    finally:
        herdr_status.report("working", "responding", agent="journaler")


def _prompt_code_project(
    chat_console: Console,
    recovery: CodeProjectRecovery,
    *,
    settings: Settings | None,
    delegator: object | None,
    workspace_dir: Path | None,
) -> str | None:
    """Ask the user to pick, register, or scratch a code-engineer project.

    Ctrl-C / EOF cancel without leaving the chat loop.
    """
    names = list(recovery.registered)
    attempted = recovery.attempted
    label = "none" if attempted in ("", "None", "none") else attempted
    chat_console.print(
        f"\n[yellow]code-engineer needs a registered repository[/yellow] "
        f"(got [bold]{escape(label)}[/bold])."
    )
    if names:
        chat_console.print("[cyan]Registered projects:[/cyan]")
        for index, name in enumerate(names, 1):
            chat_console.print(f"  [{index}] {escape(name)}")
        if len(names) == 1:
            chat_console.print(
                f"  [y] Retry on [bold]{escape(names[0])}[/bold]"
            )
    else:
        chat_console.print("[dim]No repositories are registered yet.[/dim]")
    chat_console.print("  [n] New — register an existing directory as a code project")
    chat_console.print("  [s] Scratch — create a git dir for drafting scripts and ideas")
    prompt = "Project number, name, n, or s (Enter to cancel): "

    while True:
        reply = _read_chat_line(prompt)
        if reply is None or not reply:
            return None
        lowered = reply.lower()
        if lowered in {"n", "new"}:
            return _prompt_register_new_project(
                chat_console,
                settings=settings,
                delegator=delegator,
                workspace_dir=workspace_dir,
            )
        if lowered in {"s", "scratch"}:
            return _prompt_create_scratch_project(
                chat_console,
                settings=settings,
                delegator=delegator,
                workspace_dir=workspace_dir,
            )
        chosen = resolve_project_choice(reply, names)
        if chosen:
            return chosen
        chat_console.print(
            "[red]Not a registered project.[/red] "
            "[dim]Try a number, name, n (new), s (scratch), or Enter to cancel.[/dim]"
        )


def _prompt_register_new_project(
    chat_console: Console,
    *,
    settings: Settings | None,
    delegator: object | None,
    workspace_dir: Path | None,
) -> str | None:
    """Walk through registering an existing (or newly created) directory."""
    if settings is None:
        chat_console.print("[red]Cannot register a project without workspace settings.[/red]")
        return None
    name = _read_chat_line("Project id (short name): ")
    if not name:
        return None
    path_raw = _read_chat_line("Path to directory: ")
    if not path_raw:
        return None
    path = Path(path_raw).expanduser()
    git_init = False
    if not path.exists():
        create = _read_chat_line(f"{path} does not exist. Create it? [y/N]: ")
        if create is None or create.lower() not in {"y", "yes"}:
            return None
        try:
            path.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            chat_console.print(f"[red]Could not create directory:[/red] {escape(str(exc))}")
            return None
        git_init = True
    elif not (path / ".git").exists():
        init = _read_chat_line("Not a git repo. Initialize git here? [Y/n]: ")
        if init is None:
            return None
        if init.lower() in {"", "y", "yes"}:
            git_init = True
        else:
            chat_console.print("[dim]Cancelled — code-engineer needs a git repository.[/dim]")
            return None
    taken = list(getattr(delegator, "code_project_names", lambda: [])())
    taken.extend(str(k) for k in (settings.code_projects or {}))
    try:
        project = prepare_existing_project(
            name, path, git_init=git_init, taken_names=taken
        )
        overlay = attach_code_project(
            project,
            settings=settings,
            delegator=delegator,
            config_path=find_config_file(),
            workspace_dir=workspace_dir or settings.workspace_dir,
        )
    except CodeProjectError as exc:
        chat_console.print(f"[red]{escape(str(exc))}[/red]")
        return None
    except Exception as exc:
        chat_console.print(f"[red]Could not register project:[/red] {escape(str(exc))}")
        return None
    chat_console.print(
        f"[green]Registered `{escape(project.name)}` at `{escape(str(project.path))}`[/green]\n"
        f"[dim]Saved to {escape(str(overlay))}[/dim]"
    )
    return project.name


def _prompt_create_scratch_project(
    chat_console: Console,
    *,
    settings: Settings | None,
    delegator: object | None,
    workspace_dir: Path | None,
) -> str | None:
    """Create a scratch git workspace and register it."""
    if settings is None:
        chat_console.print("[red]Cannot create a scratch project without workspace settings.[/red]")
        return None
    suggested = default_scratch_name()
    name = _read_chat_line(f"Scratch name [{suggested}]: ")
    if name is None:
        return None
    taken = list(getattr(delegator, "code_project_names", lambda: [])())
    taken.extend(str(k) for k in (settings.code_projects or {}))
    root = scratch_root_for(workspace_dir or settings.workspace_dir)
    try:
        project = create_scratch_project(
            scratch_root=root,
            name=name or None,
            taken_names=taken,
        )
        overlay = attach_code_project(
            project,
            settings=settings,
            delegator=delegator,
            config_path=find_config_file(),
            workspace_dir=workspace_dir or settings.workspace_dir,
        )
    except CodeProjectError as exc:
        chat_console.print(f"[red]{escape(str(exc))}[/red]")
        return None
    except Exception as exc:
        chat_console.print(f"[red]Could not create scratch project:[/red] {escape(str(exc))}")
        return None
    chat_console.print(
        f"[green]Created scratch `{escape(project.name)}` at `{escape(str(project.path))}`[/green]\n"
        f"[dim]Saved to {escape(str(overlay))}[/dim]"
    )
    return project.name


def _run_interactive_agent_command(
    raw: str,
    delegator: object | None,
    journal_ctx: object,
    engine: ConversationEngine | None,
    chat_console: Console,
    settings: Settings | None = None,
) -> str:
    """Run ``/agent`` and, on a missing code project, prompt and retry."""
    workspace_dir = None
    if settings is not None:
        workspace_dir = settings.workspace_dir
    elif journal_ctx is not None and hasattr(journal_ctx, "workspace_dir"):
        workspace_dir = Path(journal_ctx.workspace_dir)

    def _choose(recovery: CodeProjectRecovery) -> str | None:
        return _prompt_code_project(
            chat_console,
            recovery,
            settings=settings,
            delegator=delegator,
            workspace_dir=workspace_dir,
        )

    return run_agent_command(
        raw,
        delegator,  # type: ignore[arg-type]
        journal_ctx,  # type: ignore[arg-type]
        engine=engine,
        choose_project=_choose,
        on_retry=lambda name: chat_console.print(
            f"[dim]Retrying code-engineer on `{escape(name)}`…[/dim]"
        ),
    )


def _handle_domain_shift_confirmation(
    engine: ConversationEngine,
    delegator: object | None,
    console: Console,
) -> None:
    """Display the domain-shift confirmation prompt and act on the user's reply.

    Called after a chat turn when ``engine.domain_shift_detector.pending_shift``
    is set.  Handles three responses:
      - ``y`` / ``yes``   → swap persona immediately
      - ``a`` / ``always`` → swap persona (config persistence is a future enhancement)
      - anything else     → reject and suppress for the configured number of turns
    """
    detector = engine.domain_shift_detector
    if detector is None or detector.pending_shift is None:
        return

    shift = detector.pending_shift
    console.print(
        f"\n[cyan]Domain shift detected:[/cyan] The conversation appears to be moving "
        f"toward [bold]{shift.new_domain}[/bold] territory.\n"
        f"[cyan]Activate[/cyan] [bold]{shift.display_name}[/bold] [cyan]persona?[/cyan] "
        f"[dim]([y]es / [a]lways / Enter to stay)[/dim]"
    )
    try:
        reply = input("Activate? [y/a/N]: ").strip().lower()
    except (KeyboardInterrupt, EOFError):
        reply = ""

    if reply in ("y", "yes", "a", "always"):
        skill_def = None
        if delegator is not None and hasattr(delegator, "list_skills"):
            skill_def = next(
                (s for s in delegator.list_skills() if s.name == shift.skill_name),
                None,
            )
        if skill_def is not None:
            swap_note = engine.swap_persona(
                skill_def.name,
                skill_def.display_name,
                skill_def.description,
            )
            console.print(f"[green]{escape(swap_note)}[/green]\n")
        else:
            detector.reject_shift()
            console.print(
                f"[yellow]Could not find skill '{shift.skill_name}'. "
                "Staying in current persona.[/yellow]\n"
            )
    else:
        detector.reject_shift()
        console.print(
            "[dim]Staying in current persona. "
            f"You can switch manually with /persona {shift.skill_name}[/dim]\n"
        )


_OUTPUT_POLICY_CHOICES = ("prompt", "auto_continue", "auto_summarize", "stop")
_OUTPUT_CONTINUE_CHOICES = ("ask", "same_turn", "follow_up")
_OUTPUT_SCOPE_CHOICES = ("history", "history_and_partial")


def _render_output_limit_table(cfg: "OutputLimitConfig") -> Table:
    """Build a Rich table summarizing the active output-limit policy."""
    table = Table(title="Output Limit", show_header=True, header_style="bold cyan")
    table.add_column("Setting", style="cyan", no_wrap=True)
    table.add_column("Value", style="green")
    table.add_column("How to change", style="dim")
    table.add_row("policy", cfg.policy, "/output set policy prompt|auto_continue|auto_summarize|stop")
    table.add_row("max_output_tokens", str(cfg.max_output_tokens), "/output set max_tokens <int>")
    table.add_row("max_continuation_passes", str(cfg.max_continuation_passes), "/output set passes <int>")
    table.add_row("continue_mode", cfg.continue_mode, "/output set continue_mode ask|same_turn|follow_up")
    table.add_row(
        "summarize_scope_default",
        cfg.summarize_scope_default,
        "/output set summarize_scope history|history_and_partial",
    )
    table.add_row("force_answer_on_thinking_cut", str(cfg.force_answer_on_thinking_cut), "(config)")
    table.add_row("summarize_before_continue", str(cfg.summarize_before_continue), "(config)")
    return table


def _handle_output_command(
    parts: list[str], engine: ConversationEngine, chat_console: Console
) -> None:
    """Handle ``/output`` and ``/output set <key> <value>`` slash commands."""
    cfg = engine.get_output_limit()
    if len(parts) == 1:
        chat_console.print(_render_output_limit_table(cfg))
        return

    if parts[1].lower() != "set" or len(parts) < 4:
        chat_console.print(
            "[yellow]Usage:[/yellow] /output  |  /output set "
            "policy|max_tokens|passes|continue_mode|summarize_scope <value>"
        )
        return

    key = parts[2].lower()
    val = parts[3]
    try:
        if key == "policy":
            if val not in _OUTPUT_POLICY_CHOICES:
                raise ValueError(f"policy must be one of {_OUTPUT_POLICY_CHOICES}")
            cfg.policy = val  # type: ignore[assignment]
        elif key in ("max_tokens", "max_output_tokens"):
            cfg.max_output_tokens = int(val)
        elif key in ("passes", "max_continuation_passes"):
            cfg.max_continuation_passes = int(val)
        elif key == "continue_mode":
            if val not in _OUTPUT_CONTINUE_CHOICES:
                raise ValueError(f"continue_mode must be one of {_OUTPUT_CONTINUE_CHOICES}")
            cfg.continue_mode = val  # type: ignore[assignment]
        elif key in ("summarize_scope", "summarize_scope_default"):
            if val not in _OUTPUT_SCOPE_CHOICES:
                raise ValueError(f"summarize_scope must be one of {_OUTPUT_SCOPE_CHOICES}")
            cfg.summarize_scope_default = val  # type: ignore[assignment]
        else:
            raise ValueError(f"unknown setting {key!r}")
        cfg.validate()
        engine.set_output_limit(cfg)
        chat_console.print(f"[green]output {key} → {val}[/green]")
    except ValueError as exc:
        chat_console.print(f"[red]Error:[/red] {escape(str(exc))}")


def _interactive_output_choice(
    chat_console: Console,
) -> "Callable[[GenerationOutcome], Action | None]":
    """Build a choice provider that prompts the user when output is truncated.

    Menu labels are escaped before printing: Rich markup treats lowercase tags
    such as ``[s]`` / ``[c]`` / ``[f]`` as styles and would otherwise strip the
    choice keys from the displayed menu.
    """

    def _provider(outcome: "GenerationOutcome") -> "Action | None":
        phase_note = (
            " (model was still reasoning — choosing continue will jump to the answer)"
            if outcome.phase == "thinking"
            else ""
        )
        # Numbered keys avoid Rich style-tag collisions; escape the body so any
        # future bracketed labels still render literally.
        menu = (
            "\n"
            "  [1] Summarize history and retry\n"
            "      Compress older exchanges to free context, then ask the model again.\n"
            "      The cut-off reply stays in context but is not summarized.\n"
            "\n"
            "  [2] Summarize history + partial answer, then retry\n"
            "      Same as [1], and also summarizes the incomplete reply into a brief.\n"
            "      Use when both chat history and the partial answer are using space.\n"
            "\n"
            "  [3] Continue (same turn)\n"
            "      Resume where generation stopped and append more text to this reply.\n"
            "      May run several hidden passes; output is stitched into one message.\n"
            "\n"
            "  [4] Continue (new follow-up turn)\n"
            "      Continue via an explicit follow-up request after the partial reply.\n"
            "      Use when you want a separate continuation pass instead of a seamless seam.\n"
            "\n"
            "  [Enter] Stop and keep partial\n"
            "      Accept the incomplete answer as-is; no further generation."
        )
        chat_console.print(
            f"\n[yellow]Output may be incomplete[/yellow] "
            f"(reason: {escape(str(outcome.reason))}{escape(phase_note)})."
            f"{escape(menu)}\n"
            "\n"
            "[dim]Type 1–4 from the list above "
            "(1=summarize history, 2=summarize both, "
            "3=continue same turn, 4=continue as follow-up), "
            "or press Enter to keep the partial answer.[/dim]"
        )
        herdr_status.report(
            "blocked",
            "output may be incomplete",
            agent="journaler",
        )
        try:
            choice = input(
                "Your choice [1=summarize history / 2=summarize both / "
                "3=continue same / 4=continue follow-up / Enter=stop]: "
            ).strip()
        except (KeyboardInterrupt, EOFError):
            return "stop"
        finally:
            herdr_status.report("working", "responding", agent="journaler")
        mapping: dict[str, Action] = {
            "1": "summarize_history",
            "2": "summarize_both",
            "3": "continue_same",
            "4": "continue_followup",
            # Legacy letter shortcuts (still accepted if typed).
            "s": "summarize_history",
            "S": "summarize_both",
            "c": "continue_same",
            "f": "continue_followup",
        }
        return mapping.get(choice, "stop")

    return _provider


def _build_status_bar(engine: ConversationEngine, model_label: str) -> Panel:
    """Render a one-line status panel for the journaler chat loop."""
    status = engine.get_status()
    raw_pct = status["utilization"]
    pct_int = int(raw_pct.rstrip("%"))
    filled = round(pct_int / 10)
    gauge = "▓" * filled + "░" * (10 - filled)
    color = "red" if pct_int >= 80 else ("yellow" if pct_int >= 60 else "green")
    topic = status["current_topic"] or "—"
    turns = status["history_turns"]
    files = len(engine.list_loaded_files())
    focus_doc = engine.get_focus_document()
    gen_headroom = status.get("gen_headroom", 0)
    gen_color = "red" if gen_headroom < 512 else ("yellow" if gen_headroom < 2048 else "green")

    t = Text(overflow="ellipsis", no_wrap=True)
    t.append(f" Model: {model_label}", style="cyan")
    t.append(" │ ", style="dim")
    t.append(f"Context: {raw_pct} {gauge}", style=color)
    t.append(" │ ", style="dim")
    t.append(f"Gen: ~{gen_headroom:,}", style=gen_color)
    t.append(" │ ", style="dim")
    t.append(f"Turns: {turns}", style="white")
    t.append(" │ ", style="dim")
    t.append(f"Topic: {topic}", style="magenta")
    t.append(" │ ", style="dim")
    t.append(f"Files: {files} ", style="blue")
    if focus_doc is not None:
        t.append(" │ ", style="dim")
        t.append(f"Focus: {focus_doc.label} ", style="yellow")
    return Panel(t, height=3, padding=(0, 0))


def _print_chat_markdown(console: Console, text: str) -> None:
    """Render Markdown (GFM tables, headings, code fences) for chat/agent output."""
    if not text.strip():
        return
    console.print(Markdown(text))


def _print_focus_status(chat_console: Console, engine: ConversationEngine) -> None:
    """Render the current focus writing mode state."""
    document = engine.get_focus_document()
    if document is None:
        chat_console.print("[dim]Focus mode is off.[/dim]")
        return

    table = Table(title="Focus Technical Writing Mode")
    table.add_column("Field", style="cyan")
    table.add_column("Value", style="green")
    table.add_row("Mode", document.mode)
    table.add_row("Document", str(document.path))
    table.add_row("Label", document.label)
    table.add_row("Characters", f"{len(document.content):,}")
    table.add_row("Truncated", "yes" if document.truncated else "no")
    table.add_row("Output", str(document.output_path) if document.output_path else "")
    chat_console.print(table)


def _render_model_status_table(
    spec: JournalerModelSpec,
    *,
    thinking_floor: int = 16_384,
) -> Table:
    """Build a Rich Table for ``/model`` status output.

    Three columns: Setting / Current value / How to change.
    Adjustable settings show the exact ``/model set`` command in the
    third column so the output is self-documenting.
    """
    table = Table(title="Active Model", show_header=True, header_style="bold cyan")
    table.add_column("Setting", style="cyan", no_wrap=True)
    table.add_column("Value", style="green")
    table.add_column("How to change", style="dim")

    for setting, value, how in model_status_data(spec, thinking_floor=thinking_floor):
        table.add_row(setting, value, how)
    return table


def _handle_chat_slash_command(
    raw: str,
    engine: ConversationEngine,
    chat_console: Console,
    org_roam_dir: Path | None = None,
    daily_journal_dir: Path | None = None,
    journaler_model_ctx: object | None = None,
    journal_ctx: object | None = None,
    delegator: object | None = None,
    export_settings: Settings | None = None,
    export_config: object | None = None,
    export_spec: object | None = None,
    task_integrator: object | None = None,
    topic_finder: object | None = None,
) -> None:
    """Intercept and execute a /slash command from the journaler chat loop.

    Recognised commands:
      /model                     Show or switch HF model (profile or path).
      /model_browse              Interactive picker for mlx-community models.
      /load <path> [-r]          Load a file or directory into context.
      /load_recent [N] [--days D] [--list]  Load most recently created files across the workspace.
      /load_browse               Choose org-roam or system, then pick files to load.
      /focus <path>|status|off   Focus chat on one technical document.
      /agent_browse              Interactive skill picker for agent delegation.
      /edit_browse               Interactive file browser to set /edit target.
      /files                     List all currently loaded files.
      /files clear               Remove all loaded files from the context.
      /clear [--hard|--summarize] Clear conversation history (soft by default).
      /convo                       Open conversation picker (interactive).
      /convo new|list|status|…     Switch or manage named conversations.
      /summarize                 Generate today's daily summary now and archive history.
      /status                    Show context management state (pressure, turns, etc.)
      /budget                    Show token budget breakdown.
      /output [set <k> <v>]      Show or change output-limit policy (summarize/continue/stop).
      /topic                     Show the currently detected conversation topic.
      /persona [<name>|reset|list]  Show, swap, reset, or list active Journaler persona.
      /find <title fragment>     Search org-roam files by #+title:.
      /timesheet <hours> project "<project>" :: <description>
                                  Log hours to today's journal, grouped by project.
      /task <description>        Add a TODO to today's journal.
      /done <fragment>           Mark a matching TODO as done in today's journal.
      /note <heading> :: <text>  Append text under a heading in today's journal.
      /open [today|clear|<path>|<title>]  Set session org-roam target for /edit.
      /edit <heading> :: <text>  Append under a heading in the /open target.
      /exit, /quit               Leave the chat (same as bare exit, quit, or :q).
      /tasks … /queue            Overnight queue in pending-tasks.org (confirm, commit, rollback).
      /agent … /skills           Delegate to agent personalities (when delegator is configured).
      /history …                 Retrieve prior chat excerpts or dispatch an agent to review them.
      /integrate [status]        Run Task-Integrator cycle / show status.
      /topics [find|status]      Topic Finder status, or run a classification cycle.
      /export …                  Export conversation.jsonl to org (same flags as journaler export).
      /zettel …                  Propose/apply Zettelkasten notes from marked journals.
      /model                     Show model, or switch profile / path (see /help).
      /help                      Show available slash commands.
    """
    from engineering_hub.journaler.context_manager import ClearStrategy
    from engineering_hub.journaler.org_writer import (
        add_todo_to_journal,
        append_to_heading,
        assert_org_path_under_roam,
        find_org_by_title,
        mark_done_in_journal,
    )
    parts = raw.split()
    cmd = parts[0].lower()

    if cmd == "/model":
        if journaler_model_ctx is None:
            chat_console.print(
                "[yellow]/model requires internal context; if you see this, file a bug.[/yellow]"
            )
            return
        mode, _arg1, _arg2 = parse_model_slash_message(raw)
        if mode == "status":
            chat_console.print(
                _render_model_status_table(
                    journaler_model_ctx.spec,
                    thinking_floor=journaler_model_ctx.settings.journaler_thinking_max_tokens,
                )
            )
        else:
            msg = journaler_slash_model_command(
                raw,
                settings=journaler_model_ctx.settings,
                model_ctx=journaler_model_ctx,
                engine=engine,
                delegator=delegator,
            )
            chat_console.print(f"[green]{escape(msg)}[/green]")
        return

    if cmd == "/model_browse":
        if journaler_model_ctx is None:
            chat_console.print(
                "[yellow]/model_browse requires internal context; if you see this, file a bug.[/yellow]"
            )
            return
        from engineering_hub.journaler.file_browser import browse_models
        from engineering_hub.journaler.model_catalog import build_model_catalog
        from engineering_hub.journaler.model_profiles import load_model_from_catalog_entry

        catalog = build_model_catalog(
            journaler_model_ctx.settings,
            journaler_model_ctx.spec,
        )
        if not catalog:
            chat_console.print(
                "[yellow]No mlx-community models found in HF cache and no journaler.models "
                "profiles configured. Run [cyan]engineering-hub journaler download[/cyan] first.[/yellow]"
            )
            return
        chat_console.print(
            f"[dim]Opening model picker ({len(catalog)} entries)… (Esc or q to cancel)[/dim]"
        )
        selected = browse_models(catalog)
        if selected is None:
            chat_console.print("[dim]No model selected.[/dim]")
            return
        msg = load_model_from_catalog_entry(
            selected,
            settings=journaler_model_ctx.settings,
            model_ctx=journaler_model_ctx,
            engine=engine,
            delegator=delegator,
        )
        chat_console.print(f"[green]{escape(msg)}[/green]")
        return

    if cmd == "/model_browse":
        if journaler_model_ctx is None:
            chat_console.print(
                "[yellow]/model_browse requires internal context; if you see this, file a bug.[/yellow]"
            )
            return
        from engineering_hub.journaler.file_browser import browse_models
        from engineering_hub.journaler.model_catalog import build_model_catalog
        from engineering_hub.journaler.model_profiles import load_model_from_catalog_entry

        catalog = build_model_catalog(
            journaler_model_ctx.settings,
            journaler_model_ctx.spec,
        )
        if not catalog:
            chat_console.print(
                "[yellow]No mlx-community models found in HF cache and no journaler.models "
                "profiles configured. Run [cyan]engineering-hub journaler download[/cyan] first.[/yellow]"
            )
            return
        chat_console.print(
            f"[dim]Opening model picker ({len(catalog)} entries)… (Esc or q to cancel)[/dim]"
        )
        selected = browse_models(catalog)
        if selected is None:
            chat_console.print("[dim]No model selected.[/dim]")
            return
        msg = load_model_from_catalog_entry(
            selected,
            settings=journaler_model_ctx.settings,
            model_ctx=journaler_model_ctx,
            engine=engine,
            delegator=delegator,
        )
        chat_console.print(f"[green]{escape(msg)}[/green]")
        return

    if cmd in ("/exit", "/quit"):
        raise JournalerChatExit()

    # Daily journal directory: config journal.org_journal_dir, else legacy journal/ under roam
    journal_dir: Path | None = daily_journal_dir
    if journal_dir is None and org_roam_dir is not None:
        candidate = org_roam_dir / "journal"
        journal_dir = candidate if candidate.exists() else org_roam_dir

    if cmd == "/focus":
        try:
            tokens = shlex.split(raw)
        except ValueError as exc:
            chat_console.print(f"[red]{escape(str(exc))}[/red]")
            return

        action = tokens[1].lower() if len(tokens) > 1 else "status"
        if action == "status":
            _print_focus_status(chat_console, engine)
            return

        if action in ("off", "clear"):
            if engine.focus_is_active():
                engine.clear_focus_document()
                engine.clear(ClearStrategy.SOFT)
                chat_console.print(
                    "[green]Focus mode disabled. Focus-mode turn history cleared.[/green]"
                )
            else:
                chat_console.print("[dim]Focus mode is already off.[/dim]")
            return

        if action == "output":
            if not engine.focus_is_active():
                chat_console.print(
                    "[yellow]No focus document is active. Use /focus <path> first.[/yellow]"
                )
                return
            if len(tokens) < 3:
                chat_console.print("[yellow]Usage: /focus output <path>[/yellow]")
                return
            output_path = Path(tokens[2]).expanduser()
            engine.set_focus_output_path(output_path)
            chat_console.print(
                f"[green]Focus output target set to {escape(str(output_path))}[/green]"
            )
            return

        if action == "browse":
            if org_roam_dir is None:
                chat_console.print(
                    "[yellow]/focus browse requires org-roam dir "
                    "(set journaler.org_journal_dir or start with 'journaler chat').[/yellow]"
                )
                return

            chat_console.print("[dim]Opening file browser… (Esc or q to cancel)[/dim]")
            selected = browse_org_roam(org_roam_dir, SUPPORTED_EXTENSIONS)
            if not selected:
                chat_console.print("[dim]No focus document selected.[/dim]")
                return
            focus_path = selected[0]
        else:
            focus_path = Path(tokens[1]).expanduser() if len(tokens) > 1 else None

        if focus_path is None:
            chat_console.print(
                "[yellow]Usage: /focus <path>|status|off|clear|browse|output <path>[/yellow]"
            )
            return

        resolved_focus_path = focus_path.expanduser().resolve()
        if not resolved_focus_path.exists():
            chat_console.print(f"[red]File not found: {escape(str(resolved_focus_path))}[/red]")
            return
        if not resolved_focus_path.is_file():
            chat_console.print(
                f"[red]Path is not a file: {escape(str(resolved_focus_path))}[/red]"
            )
            return
        if resolved_focus_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
            chat_console.print(
                f"[red]Extension '{resolved_focus_path.suffix}' is not supported. "
                f"Supported: {supported}[/red]"
            )
            return

        engine.clear(ClearStrategy.SOFT)
        ok, msg = engine.load_focus_document(
            resolved_focus_path,
            extensions=SUPPORTED_EXTENSIONS,
        )
        color = "green" if ok else "red"
        chat_console.print(f"[{color}]{escape(msg)}[/{color}]")
        if ok:
            chat_console.print(
                "[dim]Focus mode uses only this document and new focus-mode turns; "
                "ambient Journaler context and retrieval are disabled.[/dim]"
            )
            if (
                org_roam_dir is not None
                and resolved_focus_path.suffix.lower() == ".org"
            ):
                try:
                    assert_org_path_under_roam(resolved_focus_path, org_roam_dir)
                except ValueError:
                    pass
                else:
                    engine.set_roam_edit_target(resolved_focus_path)
                    chat_console.print(
                        "[dim]This org file is also set as the /edit target.[/dim]"
                    )
        return

    if cmd == "/skills":
        from engineering_hub.journaler.chat_server import _handle_skills_command

        msg = _handle_skills_command(delegator)
        chat_console.print(f"[green]{escape(msg)}[/green]")
        return

    if cmd == "/blender":
        from engineering_hub.blender import service as blender_service

        sub = parts[1].lower() if len(parts) > 1 else "status"
        if sub != "status":
            chat_console.print("[yellow]Usage: /blender status[/yellow]")
            return
        chat_console.print(blender_service.format_status_message())
        return

    if cmd == "/horn":
        chat_console.print(Markdown(horn_service.handle_slash_command(raw)))
        return

    if cmd in ("/tasks", "/queue"):
        if export_settings is None:
            chat_console.print(
                "[yellow]/tasks requires workspace settings (pending_tasks_file).[/yellow]"
            )
            return
        from engineering_hub.journaler.task_slash import handle_tasks_slash_command

        msg = handle_tasks_slash_command(
            raw, engine, export_settings.resolved_journaler_pending_tasks_file
        )
        chat_console.print(f"[green]{escape(msg)}[/green]")
        return

    if cmd == "/agent":
        if journal_ctx is None:
            chat_console.print(
                "[yellow]/agent requires journal context; start from a configured workspace.[/yellow]"
            )
            return
        msg = _run_interactive_agent_command(
            raw, delegator, journal_ctx, engine, chat_console, export_settings
        )
        _print_chat_markdown(chat_console, msg)
        return

    if cmd == "/project":
        if export_settings is None:
            chat_console.print(
                "[yellow]/project requires workspace settings.[/yellow]"
            )
            return
        workspace = export_settings.workspace_dir
        if journal_ctx is not None and hasattr(journal_ctx, "workspace_dir"):
            workspace = Path(journal_ctx.workspace_dir)
        msg = handle_project_slash_command(
            raw,
            settings=export_settings,
            delegator=delegator,
            config_path=find_config_file(),
            workspace_dir=workspace,
        )
        _print_chat_markdown(chat_console, msg)
        return

    if cmd == "/history":
        if journal_ctx is None:
            chat_console.print(
                "[yellow]/history requires journal context; start from a configured workspace.[/yellow]"
            )
            return
        from engineering_hub.journaler.chat_server import _handle_history_command

        msg = _handle_history_command(raw, delegator, journal_ctx, engine=engine)
        _print_chat_markdown(chat_console, msg)
        return

    if cmd == "/pipeline":
        if journal_ctx is None:
            chat_console.print(
                "[yellow]/pipeline requires journal context; start from a configured workspace.[/yellow]"
            )
            return
        from engineering_hub.journaler.chat_server import _handle_pipeline_command

        msg = _handle_pipeline_command(raw, delegator, journal_ctx, engine=engine)
        _print_chat_markdown(chat_console, msg)
        return

    if cmd == "/agent_browse":
        if delegator is None:
            chat_console.print(
                "[yellow]/agent_browse requires a configured delegator "
                "(set journaler.agent_backend in config).[/yellow]"
            )
            return

        skills = delegator.list_skills()
        if not skills:
            chat_console.print("[yellow]No agent skills loaded.[/yellow]")
            return

        from engineering_hub.journaler.file_browser import browse_skills

        chat_console.print("[dim]Opening skill picker… (Esc or q to cancel)[/dim]")
        selected_skill = browse_skills(skills)

        if selected_skill is None:
            chat_console.print("[dim]No agent selected.[/dim]")
            return

        chat_console.print(
            f"[cyan]Selected:[/cyan] [bold]{escape(selected_skill.display_name)}[/bold]"
        )
        try:
            description = input(f"Task for {selected_skill.display_name}: ").strip()
        except (KeyboardInterrupt, EOFError):
            chat_console.print("[dim]Cancelled.[/dim]")
            return

        if not description:
            chat_console.print("[yellow]No description provided.[/yellow]")
            return

        result = delegator.delegate(
            agent_type=selected_skill.agent_type,
            description=description,
            journaler_context=engine.build_delegate_context(description),
        )
        _print_chat_markdown(chat_console, result)
        return

    if cmd == "/validate-latex":
        if len(parts) < 2:
            chat_console.print("[yellow]Usage: /validate-latex <path-to-.tex-file>[/yellow]")
            return

        raw_path = " ".join(parts[1:])
        tex_path = Path(raw_path).expanduser()
        if not tex_path.is_absolute() and not tex_path.exists():
            # Try resolving relative to output_dir when available (delegator knows it)
            if delegator is not None and hasattr(delegator, "_output_dir"):
                candidate = delegator._output_dir / tex_path
                if candidate.exists():
                    tex_path = candidate

        from engineering_hub.agents.latex_validator import LatexValidator

        validator = LatexValidator()

        if not validator.is_available():
            chat_console.print(
                "[red]pdflatex not found on PATH.[/red]\n"
                "[dim]Install TeX Live (https://www.tug.org/texlive/) or "
                "MacTeX (https://www.tug.org/mactex/) to enable LaTeX validation.[/dim]"
            )
            return

        if not tex_path.exists():
            chat_console.print(f"[red]File not found: {escape(str(tex_path))}[/red]")
            return

        if tex_path.suffix.lower() != ".tex":
            chat_console.print(
                f"[yellow]Expected a .tex file, got '{tex_path.suffix}'. "
                "Proceeding anyway…[/yellow]"
            )

        chat_console.print(f"[dim]Compiling {escape(tex_path.name)} with pdflatex…[/dim]")

        result = validator.validate(tex_path)

        if result.success:
            pdf_note = f" → {escape(str(result.pdf_path))}" if result.pdf_path else ""
            chat_console.print(f"[green]LaTeX compiled successfully{pdf_note}[/green]")
            if result.warnings:
                chat_console.print(
                    f"[yellow]{len(result.warnings)} warning(s):[/yellow]\n"
                    + result.formatted_warnings()
                )
        else:
            chat_console.print(
                f"[red]Compile failed — {len(result.errors)} error(s):[/red]\n"
                + result.formatted_errors()
            )
            if result.warnings:
                chat_console.print(
                    f"[yellow]{len(result.warnings)} warning(s):[/yellow]\n"
                    + result.formatted_warnings(max_warnings=3)
                )

            # Offer auto-fix via the agent if delegator is configured
            if delegator is not None:
                try:
                    answer = input("Attempt automatic fix with the latex-writer agent? [y/N] ").strip().lower()
                except (KeyboardInterrupt, EOFError):
                    answer = ""
                if answer in ("y", "yes"):
                    chat_console.print("[dim]Running agent correction loop…[/dim]")
                    worker = getattr(delegator, "_worker", None)
                    if worker is None:
                        chat_console.print(
                            "[yellow]Auto-fix requires an AgentWorker on the delegator "
                            "(delegator._worker). Skipping.[/yellow]"
                        )
                    else:
                        fixed = validator.fix_with_agent(tex_path, result, worker)
                        if fixed.success:
                            pdf_note = f" → {escape(str(fixed.pdf_path))}" if fixed.pdf_path else ""
                            chat_console.print(
                                f"[green]Fixed and compiled successfully{pdf_note}[/green]"
                            )
                        else:
                            chat_console.print(
                                f"[red]Auto-fix could not resolve all errors "
                                f"({len(fixed.errors)} remaining):[/red]\n"
                                + fixed.formatted_errors()
                            )
        return

    if cmd == "/export":
        if export_settings is None or export_config is None or export_spec is None:
            chat_console.print(
                "[yellow]/export requires workspace config; if you see this, file a bug.[/yellow]"
            )
            return
        try:
            ex_args = _parse_slash_export_args(raw)
        except _ExportSlashHelp:
            chat_console.print(_export_slash_usage())
            return
        except ValueError as exc:
            chat_console.print(f"[red]{escape(str(exc))}[/red]")
            return
        _execute_journaler_export(
            ex_args,
            settings=export_settings,
            config=export_config,
            spec=export_spec,
            log=chat_console,
            body_to_stdout=False,
            chat_default_roam_export=True,
        )
        return

    if cmd == "/zettel":
        if export_settings is None:
            chat_console.print(
                "[yellow]/zettel requires workspace config; "
                "start from a configured workspace.[/yellow]"
            )
            return
        action = parts[1].lower() if len(parts) >= 2 else "status"
        state_path = default_state_path(export_settings.workspace_dir)
        state = ZettelkastenState.load(state_path)
        if action == "propose":
            days = int(parts[2]) if len(parts) >= 3 and parts[2].isdigit() else None
            memory_service = getattr(journal_ctx, "memory_service", None)
            code, msg = _propose_zettelkasten_notes(
                export_settings,
                memory_service=memory_service,
                lookback_days=days,
            )
            color = "green" if code == 0 else "red"
            for line in msg.splitlines():
                chat_console.print(f"[{color}]{escape(line)}[/{color}]")
            return
        if action == "apply":
            if len(parts) < 3:
                chat_console.print("[yellow]Usage: /zettel apply <proposal-json>[/yellow]")
                return
            batch = load_proposal_batch(Path(" ".join(parts[2:])))
            created = apply_proposal_batch(
                batch,
                roam_dir=export_settings.org_journal_dir.parent,
                state=state,
            )
            state.save(state_path)
            chat_console.print(f"[green]Applied {len(created)} Zettelkasten note(s).[/green]")
            for path in created:
                chat_console.print(f"  [cyan]{path}[/cyan]")
            return
        if action == "status":
            chat_console.print(
                f"[cyan]Zettelkasten state:[/cyan] {len(state.processed_hashes)} "
                f"processed span(s), {len(state.proposal_batches)} proposal batch(es)."
            )
            chat_console.print(
                f"[dim]Proposal dir: {export_settings.zettelkasten_resolved_proposal_dir}[/dim]"
            )
            return
        chat_console.print(
            "[yellow]Usage: /zettel {propose [days]|apply <json>|status}[/yellow]"
        )
        return

    if cmd == "/help":
        write_cmds = (
            "\n  [bold]File operations (requires org-roam dir):[/bold]\n"
            "  [cyan]/task <description>[/cyan]          Add a TODO to today's journal\n"
            "  [cyan]/done <fragment>[/cyan]             Mark a matching TODO as done\n"
            "  [cyan]/timesheet <hours> project \"<project>\" :: <desc>[/cyan]\n"
            "                                 Log hours grouped by project\n"
            "  [cyan]/note <heading> :: <text>[/cyan]   Append text under "
            "a heading in today's journal\n"
            "  [cyan]/open[/cyan]                       Show current /edit target\n"
            "  [cyan]/open clear[/cyan]                  Clear /edit target\n"
            "  [cyan]/open today[/cyan]                  Target today's daily journal\n"
            "  [cyan]/open <path>[/cyan]                  Target a .org file under org-roam\n"
            "  [cyan]/open <title fragment>[/cyan]        Target unique #+title: match\n"
            "  [cyan]/edit <heading> :: <text>[/cyan]   Append under a heading in /open target\n"
            "  [cyan]/edit_browse[/cyan]               Browse org-roam files to set /edit target\n"
            "  [cyan]/find <title fragment>[/cyan]       Search org-roam files by title\n"
        ) if org_roam_dir else ""

        chat_console.print(
            "\n[bold cyan]Slash commands:[/bold cyan]\n"
            "  [cyan]/load <path> [-r][/cyan]          Load a file or directory into context\n"
            "                                 (-r / --recursive scans subdirectories)\n"
            "  [cyan]/load_recent [N] [--days D] [--list][/cyan]  Load most recently created workspace files\n"
            "  [cyan]/load_browse[/cyan]               Choose org-roam or system, then pick files to load\n"
            "  [cyan]/focus <path>[/cyan]               Focus chat on one technical document\n"
            "  [cyan]/focus status|off[/cyan]           Show or leave focus writing mode\n"
            "  [cyan]/focus output <path>[/cyan]        Set intended edited-output path\n"
            "  [cyan]/model[/cyan]                     Show active MLX model / profile\n"
            "  [cyan]/model <profile>[/cyan]           Switch to a named journaler.models profile\n"
            "  [cyan]/model path <id-or-path>[/cyan]   Load a Hugging Face id or local path\n"
            "  [cyan]/model_browse[/cyan]              Browse mlx-community models and profiles\n"
            "  [cyan]/files[/cyan]                     List loaded files\n"
            "  [cyan]/files clear[/cyan]               Remove all loaded files from context\n"
            "  [cyan]/clear[/cyan]                     Clear conversation history (keeps context snapshot)\n"
            "  [cyan]/clear --summarize[/cyan]         Compress history into a summary, then clear\n"
            "  [cyan]/clear --hard[/cyan]              Full reset: conversation + scan state\n"
            "  [cyan]/status[/cyan]                    Show context pressure and token usage\n"
            "  [cyan]/budget[/cyan]                    Show token budget breakdown\n"
            "  [cyan]/output[/cyan]                    Show/set output-limit policy (summarize/continue/stop)\n"
            "  [cyan]/topic[/cyan]                     Show currently detected conversation topic\n"
            "  [cyan]/convo[/cyan]                     Browse/switch named conversations (picker)\n"
            "  [cyan]/convo new|list|status|…[/cyan]   Manage conversation sessions\n"
            "  [cyan]/agent <type> <desc>[/cyan]      Delegate to a named agent (see README)\n"
            "                                 (code-engineer prompts for --project on failure)\n"
            "  [cyan]/project[/cyan]                  List code-engineer repos; new/scratch to add one\n"
            "  [cyan]/project new <name> <path>[/cyan]  Register an existing directory [--git-init]\n"
            "  [cyan]/project scratch [name][/cyan]   Create a scratch git dir for drafting\n"
            "  [cyan]/history <query>[/cyan]           Retrieve prior chat excerpts\n"
            "  [cyan]/history --agent <type> <query>[/cyan]  Have an agent review retrieved history\n"
            "  [cyan]/agent_browse[/cyan]              Browse and pick an agent skill\n"
            "  [cyan]/skills[/cyan]                    List agent delegation skills / personas\n"
            "  [cyan]/integrate [status][/cyan]       Task-Integrator cycle / status\n"
            "  [cyan]/topics [find|status][/cyan]     Topic Finder cycle / taxonomy status\n"
            "  [cyan]/validate-latex <path>[/cyan]    Compile a .tex file and report errors\n"
            "                                 (prompts to auto-fix via agent on failure)\n"
            "  [cyan]/export[/cyan]                    Export transcript (`/export --help`)\n"
            "  [cyan]/zettel propose [days][/cyan]     Create reviewable "
            "atomic-note proposals\n"
            "  [cyan]/zettel apply <json>[/cyan]       Apply approved proposals into org-roam\n"
            + write_cmds +
            "  [cyan]/exit[/cyan], [cyan]/quit[/cyan]          Leave chat "
            "(or type exit, quit, :q)\n"
            "  [cyan]/help[/cyan]                      Show this help\n"
        )
        return

    if cmd == "/timesheet":
        if journal_dir is None:
            chat_console.print("[yellow]/timesheet requires a daily journal directory.[/yellow]")
            return
        msg = handle_timesheet_slash_command(
            raw,
            journal_dir,
            export_template=(
                export_settings.resolved_timesheet_export_template
                if export_settings is not None
                else None
            ),
        )
        chat_console.print(f"[green]{escape(msg)}[/green]")
        return

    if cmd == "/files":
        # /files clear — remove all loaded files
        if len(parts) >= 2 and parts[1].lower() == "clear":
            engine.clear_loaded_files()
            chat_console.print("[green]Loaded files cleared.[/green]")
            return
        # /files — list loaded files
        entries = engine.list_loaded_files()
        if not entries:
            chat_console.print("[dim]No files loaded.[/dim]")
        else:
            chat_console.print(f"\n[bold]Loaded files ({len(entries)}):[/bold]")
            for label, char_count in entries:
                chat_console.print(f"  [cyan]{label}[/cyan]  ({char_count:,} chars)")
            chat_console.print()
        return

    if cmd == "/convo":
        from engineering_hub.journaler.convo_slash import handle_convo_command
        from engineering_hub.journaler.file_browser import _NEW_CONVERSATION, browse_conversations

        conv_cfg = (
            export_config.get_conversations_config()
            if export_config is not None and hasattr(export_config, "get_conversations_config")
            else None
        )
        default_project = conv_cfg.default_project if conv_cfg else None

        def _run_picker() -> str:
            store = engine.conversation_store
            if store is None:
                return "Multi-conversation mode is disabled."
            chat_console.print("[dim]Opening conversation picker...[/dim]")
            choice = browse_conversations(store.list(), resolve_project=None)
            if choice is None:
                return "Conversation picker cancelled."
            if choice == _NEW_CONVERSATION:
                try:
                    title = input("Title for new conversation: ").strip()
                except (KeyboardInterrupt, EOFError):
                    return "Cancelled."
                if not title:
                    return "Cancelled."
                conv = store.create(title, project_id=default_project)
                return engine.switch_session(conv)
            return engine.switch_session(choice)

        def _confirm_delete(target_id: str) -> bool:
            try:
                ans = input(f"Delete conversation '{target_id}'? [y/N] ").strip().lower()
            except (KeyboardInterrupt, EOFError):
                return False
            return ans in ("y", "yes")

        result = handle_convo_command(
            raw,
            engine,
            default_project=default_project,
            interactive_picker=_run_picker if len(parts) == 1 else None,
            confirm_delete=_confirm_delete,
        )
        if result:
            chat_console.print(f"[green]{escape(result)}[/green]")
        return

    if cmd == "/clear":
        flags = {p.lower() for p in parts[1:]}
        if "--hard" in flags:
            strategy = ClearStrategy.HARD
        elif "--summarize" in flags:
            strategy = ClearStrategy.SUMMARIZE
        else:
            strategy = ClearStrategy.SOFT
        msg = engine.clear(strategy)
        chat_console.print(f"[green]{escape(msg)}[/green]")
        return

    if cmd == "/summarize":
        if export_config is None:
            chat_console.print(
                "[yellow]/summarize requires workspace config; if you see this, file a bug.[/yellow]"
            )
            return
        from engineering_hub.journaler.daemon import _end_of_day_clear

        chat_console.print("[bold]Generating daily summary and archiving history...[/bold]")
        try:
            _end_of_day_clear(engine, export_config)
            summary_path = export_config.state_dir / "daily_summaries"
            chat_console.print(
                f"[green]Daily summary written to[/green] [cyan]{summary_path}[/cyan]"
            )
        except Exception as exc:
            chat_console.print(f"[red]Summary generation failed:[/red] {escape(str(exc))}")
        return

    if cmd == "/status":
        status = engine.get_status()
        table = Table(title="Context Status")
        table.add_column("Field", style="cyan")
        table.add_column("Value", style="green")
        for key, val in status.items():
            table.add_row(key.replace("_", " ").title(), str(val))
        chat_console.print(table)
        return

    if cmd == "/budget":
        engine.budget.history_tokens = engine.history.total_tokens
        engine._sync_loaded_files_budget()
        b = engine.budget
        table = Table(title="Token Budget")
        table.add_column("Component", style="cyan")
        table.add_column("Tokens", justify="right", style="green")
        table.add_row("Context window", f"{b.window_size:,}")
        table.add_row("System prompt", f"{b.system_prompt_tokens:,}")
        table.add_row("Context snapshot", f"{b.context_snapshot_tokens:,}")
        table.add_row("Loaded files", f"{b.loaded_files_tokens:,}")
        table.add_row("Corpus injection", f"{b.corpus_injection_tokens:,}")
        table.add_row("Conversation history", f"{b.history_tokens:,}")
        table.add_row("Reserved for generation", f"{b.reserved_for_generation:,}")
        table.add_row("─" * 20, "─" * 10)
        table.add_row("[bold]Used[/bold]", f"[bold]{b.used:,}[/bold]")
        table.add_row("[bold]Available[/bold]", f"[bold]{b.available:,}[/bold]")
        gen_headroom = max(
            0,
            b.window_size - b.used - engine.get_output_limit().headroom_safety_tokens,
        )
        table.add_row(
            "[bold]Generation headroom (est.)[/bold]", f"[bold]{gen_headroom:,}[/bold]"
        )
        table.add_row("[bold]Utilization[/bold]", f"[bold]{b.utilization:.0%}[/bold]")
        chat_console.print(table)
        return

    if cmd == "/output":
        _handle_output_command(parts, engine, chat_console)
        return

    if cmd == "/topic":
        topic = engine.topic_tracker.current_topic
        if topic:
            chat_console.print(f"[cyan]Current topic:[/cyan] {topic}")
        else:
            chat_console.print("[dim]No topic detected yet.[/dim]")
        return

    if cmd == "/persona":
        action = parts[1].lower() if len(parts) >= 2 else ""

        if action == "reset":
            note = engine.reset_persona()
            chat_console.print(f"[green]{escape(note)}[/green]")
            return

        if action == "list":
            if delegator is not None and hasattr(delegator, "list_skills"):
                skills = delegator.list_skills()
                domain_skills = [s for s in skills if s.domain]
                if domain_skills:
                    chat_console.print("[bold]Domain-aware personas:[/bold]")
                    for s in sorted(domain_skills, key=lambda x: x.domain):
                        active_marker = (
                            " [green](active)[/green]"
                            if s.name == engine.active_persona
                            else ""
                        )
                        chat_console.print(
                            f"  [cyan]{s.name}[/cyan]{active_marker} "
                            f"[dim](domain: {s.domain})[/dim] — "
                            f"{s.description.splitlines()[0]}"
                        )
                else:
                    chat_console.print(
                        "[dim]No skills with domain fields loaded. "
                        "Add 'domain:' to skill YAML files to enable routing.[/dim]"
                    )
            else:
                chat_console.print("[dim]Delegator not available.[/dim]")
            return

        if not action:
            if engine.active_persona:
                chat_console.print(
                    f"[cyan]Active persona:[/cyan] [bold]{engine.active_persona}[/bold]"
                )
                if engine.domain_shift_detector is not None:
                    chat_console.print(
                        f"[dim]Active domain:[/dim] "
                        f"{engine.domain_shift_detector.active_domain or '—'}"
                    )
            else:
                chat_console.print("[dim]No persona active (default Journaler).[/dim]")
                if engine.domain_shift_detector is not None:
                    chat_console.print(
                        "[dim]Use /persona list to see domain-aware personas, "
                        "/persona <name> to switch.[/dim]"
                    )
            return

        # /persona <name> — immediate swap
        skill_name = action
        skill_def = None
        if delegator is not None and hasattr(delegator, "list_skills"):
            skill_def = next(
                (s for s in delegator.list_skills() if s.name == skill_name),
                None,
            )
            if skill_def is None:
                # Try alias resolution
                resolved = delegator.resolve_agent_type(skill_name) if hasattr(delegator, "resolve_agent_type") else None
                if resolved:
                    skill_def = next(
                        (s for s in delegator.list_skills() if s.name == resolved),
                        None,
                    )

        if skill_def is not None:
            note = engine.swap_persona(
                skill_def.name,
                skill_def.display_name,
                skill_def.description,
            )
            chat_console.print(f"[green]{escape(note)}[/green]")
        else:
            available = (
                ", ".join(
                    s.name for s in delegator.list_skills() if s.domain
                )
                if delegator is not None and hasattr(delegator, "list_skills")
                else "none"
            )
            chat_console.print(
                f"[yellow]Unknown persona '{skill_name}'.[/yellow] "
                f"Available domain personas: {available or '(none loaded)'}\n"
                "[dim]Use /persona list to see all options.[/dim]"
            )
        return

    if cmd == "/load":
        try:
            parsed = parse_load_slash(raw)
        except ValueError as exc:
            chat_console.print(f"[yellow]{escape(str(exc))}[/yellow]")
            return

        recursive = parsed.recursive
        path = parsed.path

        if path.is_dir():
            ok, msg = engine.load_directory(
                path,
                extensions=SUPPORTED_EXTENSIONS,
                recursive=recursive,
            )
        else:
            ok, msg = engine.load_file(path, extensions=SUPPORTED_EXTENSIONS)

        color = "green" if ok else "red"
        for line in msg.splitlines():
            chat_console.print(f"[{color}]{escape(line)}[/{color}]")
        return

    if cmd == "/load_recent":
        from datetime import datetime as _dt

        from engineering_hub.journaler.recent_files import (
            collect_recent_files,
            default_recent_roots,
        )

        list_only = "--list" in parts
        default_limit = int(
            getattr(export_settings, "journaler_load_recent_max_files", 5) or 5
        )
        default_days = getattr(export_settings, "journaler_load_recent_days", 30)

        limit = default_limit
        days: int | None = default_days
        positional = [p for p in parts[1:] if not p.startswith("-")]
        if positional:
            try:
                limit = int(positional[0])
            except ValueError:
                chat_console.print(
                    "[yellow]Usage: /load_recent [N] [--days D] [--list][/yellow]"
                )
                return
        if "--days" in parts:
            idx = parts.index("--days")
            try:
                days = int(parts[idx + 1])
            except (IndexError, ValueError):
                chat_console.print("[yellow]--days expects an integer[/yellow]")
                return

        roots = default_recent_roots(export_config, export_settings)
        if not roots:
            chat_console.print(
                "[yellow]/load_recent could not resolve any scan roots "
                "(start with 'journaler chat').[/yellow]"
            )
            return

        files = collect_recent_files(
            roots,
            extensions=SUPPORTED_EXTENSIONS,
            limit=limit,
            days=days,
        )
        if not files:
            window = f" in the last {days} day(s)" if days else ""
            chat_console.print(f"[dim]No recent files found{window}.[/dim]")
            return

        if list_only:
            chat_console.print(
                f"[bold]Most recently created files (top {len(files)}):[/bold]"
            )
            for i, rf in enumerate(files, 1):
                created = _dt.fromtimestamp(rf.created_ts).strftime("%Y-%m-%d %H:%M")
                chat_console.print(
                    f"  [cyan]{i}.[/cyan] [dim]{created}[/dim] "
                    f"[magenta]{rf.root_label}[/magenta] {escape(str(rf.path))}"
                )
            chat_console.print("[dim]Run /load_recent without --list to load them.[/dim]")
            return

        for rf in files:
            created = _dt.fromtimestamp(rf.created_ts).strftime("%Y-%m-%d %H:%M")
            chat_console.print(
                f"[dim]({rf.root_label}, created {created})[/dim] {escape(str(rf.path))}"
            )
            ok, msg = engine.load_file(rf.path, extensions=SUPPORTED_EXTENSIONS)
            color = "green" if ok else "red"
            for line in msg.splitlines():
                chat_console.print(f"[{color}]{escape(line)}[/{color}]")
        return

    if cmd == "/load_browse":
        if org_roam_dir is None:
            chat_console.print(
                "[yellow]/load_browse requires org-roam dir "
                "(set journaler.org_journal_dir or start with 'journaler chat')[/yellow]"
            )
            return

        chat_console.print("[dim]Opening file browser… (Esc or q to cancel)[/dim]")
        selected = browse_load_files(org_roam_dir, SUPPORTED_EXTENSIONS)

        if not selected:
            chat_console.print("[dim]No files selected.[/dim]")
            return

        for file_path in selected:
            ok, msg = engine.load_file(file_path, extensions=SUPPORTED_EXTENSIONS)
            color = "green" if ok else "red"
            for line in msg.splitlines():
                chat_console.print(f"[{color}]{escape(line)}[/{color}]")
        return

    if cmd == "/find":
        if org_roam_dir is None:
            chat_console.print("[yellow]/find requires org_roam_dir (start with 'journaler start' or 'journaler chat')[/yellow]")
            return
        if len(parts) < 2:
            chat_console.print("[yellow]Usage: /find <title fragment>[/yellow]")
            return
        fragment = " ".join(parts[1:])
        ok, matches = find_org_by_title(org_roam_dir, fragment)
        if not ok:
            chat_console.print(f"[red]Could not search: {org_roam_dir}[/red]")
        elif not matches:
            chat_console.print(f"[dim]No org files found matching '{fragment}'.[/dim]")
        else:
            chat_console.print(f"\n[bold]Found {len(matches)} file(s):[/bold]")
            for p in matches:
                chat_console.print(f"  [cyan]{p}[/cyan]")
            chat_console.print()
        return

    if cmd == "/capture_list":
        from engineering_hub.capture.loader import (
            _default_capture_templates_dir,
            load_capture_templates,
        )
        ct_dir = _default_capture_templates_dir()
        templates = load_capture_templates(ct_dir)
        if not templates:
            chat_console.print("[dim]No capture templates found.[/dim]")
        else:
            table = Table(title="Capture Templates")
            table.add_column("Name", style="cyan")
            table.add_column("Key", style="yellow")
            table.add_column("Description")
            table.add_column("Fields", justify="right")
            for tpl in templates.values():
                table.add_row(
                    tpl.display_name, tpl.key,
                    tpl.description[:50], str(len(tpl.fields)),
                )
            chat_console.print(table)
        return

    if cmd == "/capture_browse":
        from engineering_hub.capture.loader import (
            _default_capture_templates_dir,
            load_capture_templates,
        )
        from engineering_hub.journaler.file_browser import browse_capture_templates

        ct_dir = _default_capture_templates_dir()
        templates = load_capture_templates(ct_dir)
        if not templates:
            chat_console.print("[dim]No capture templates to browse.[/dim]")
            return

        selected = browse_capture_templates(list(templates.values()))
        if selected is None:
            chat_console.print("[dim]Cancelled.[/dim]")
            return

        from engineering_hub.capture.applicator import apply_template, prompt_for_fields

        chat_console.print(f"[bold]Applying: {selected.display_name}[/bold]")
        values = prompt_for_fields(selected.fields)

        roam_dir = org_roam_dir or Path.home() / "org-roam"

        ok, msg = apply_template(selected, roam_dir, values, journal_dir=journal_dir)
        if ok:
            chat_console.print(f"[green]{msg}[/green]")
        else:
            chat_console.print(f"[red]{msg}[/red]")
        return

    if cmd == "/capture":
        from engineering_hub.capture.applicator import apply_template, prompt_for_fields
        from engineering_hub.capture.loader import (
            _default_capture_templates_dir,
            load_capture_templates,
        )

        ct_dir = _default_capture_templates_dir()
        templates = load_capture_templates(ct_dir)

        if len(parts) < 2:
            chat_console.print("[yellow]Usage: /capture <name> [field=value ...][/yellow]")
            if templates:
                names = ", ".join(sorted(templates.keys()))
                chat_console.print(f"  Available: {names}")
            return

        tpl_name = parts[1]
        if tpl_name not in templates:
            chat_console.print(f"[red]Template '{tpl_name}' not found.[/red]")
            if templates:
                names = ", ".join(sorted(templates.keys()))
                chat_console.print(f"  Available: {names}")
            return

        tpl = templates[tpl_name]
        preset: dict[str, str] = {}
        for kv in parts[2:]:
            if "=" in kv:
                k, v = kv.split("=", 1)
                preset[k] = v

        values = prompt_for_fields(tpl.fields, preset)

        roam_dir = org_roam_dir or Path.home() / "org-roam"

        ok, msg = apply_template(tpl, roam_dir, values, journal_dir=journal_dir)
        if ok:
            chat_console.print(f"[green]{msg}[/green]")
        else:
            chat_console.print(f"[red]{msg}[/red]")
        return

    if cmd == "/task":
        if journal_dir is None:
            chat_console.print("[yellow]/task requires org-roam dir (start with 'journaler chat')[/yellow]")
            return
        if len(parts) < 2:
            chat_console.print("[yellow]Usage: /task <description>[/yellow]")
            return
        description = " ".join(parts[1:])
        ok, msg = add_todo_to_journal(journal_dir, description)
        color = "green" if ok else "red"
        chat_console.print(f"[{color}]{escape(msg)}[/{color}]")
        return

    if cmd == "/done":
        if journal_dir is None:
            chat_console.print("[yellow]/done requires org-roam dir (start with 'journaler chat')[/yellow]")
            return
        if len(parts) < 2:
            chat_console.print("[yellow]Usage: /done <description fragment>[/yellow]")
            return
        fragment = " ".join(parts[1:])
        ok, msg = mark_done_in_journal(journal_dir, fragment)
        color = "green" if ok else "red"
        chat_console.print(f"[{color}]{escape(msg)}[/{color}]")
        return

    if cmd == "/note":
        if journal_dir is None:
            chat_console.print("[yellow]/note requires org-roam dir (start with 'journaler chat')[/yellow]")
            return
        # Syntax: /note <heading> :: <text>
        rest = raw[len("/note"):].strip()
        if " :: " not in rest:
            chat_console.print("[yellow]Usage: /note <heading> :: <text>[/yellow]")
            return
        heading, _, text = rest.partition(" :: ")
        heading = heading.strip()
        text = text.strip()
        if not heading or not text:
            chat_console.print("[yellow]Usage: /note <heading> :: <text>[/yellow]")
            return
        from engineering_hub.journaler.org_writer import _create_journal_file, _today_journal_path
        today_path = _today_journal_path(journal_dir)
        _create_journal_file(today_path)
        ok, msg = append_to_heading(today_path, heading, text, create_heading_if_missing=True)
        color = "green" if ok else "red"
        chat_console.print(f"[{color}]{escape(msg)}[/{color}]")
        return

    if cmd == "/open":
        rest = raw[len("/open"):].strip()
        if not rest:
            t = engine.get_roam_edit_target()
            if t:
                chat_console.print(f"[cyan]Current edit target:[/cyan] {t}")
            else:
                chat_console.print(
                    "[dim]No edit target set. Use /open today, a .org path under org-roam, "
                    "or a unique title fragment.[/dim]"
                )
            return
        if rest.lower() == "clear":
            engine.set_roam_edit_target(None)
            chat_console.print("[green]Edit target cleared.[/green]")
            return
        if org_roam_dir is None:
            chat_console.print(
                "[yellow]/open requires org-roam dir (start with journaler chat / config)[/yellow]"
            )
            return
        if rest.lower() == "today":
            from engineering_hub.journaler.org_writer import (
                _create_journal_file,
                _today_journal_path,
            )

            today_path = _today_journal_path(journal_dir)
            created = _create_journal_file(today_path)
            engine.set_roam_edit_target(today_path)
            resolved = engine.get_roam_edit_target()
            if resolved is None or not resolved.exists():
                chat_console.print(
                    f"[red]Could not open today's journal: {today_path}[/red]"
                )
                engine.set_roam_edit_target(None)
                return
            verb = "Created" if created else "Opened"
            chat_console.print(
                f"[green]{verb} today's journal for /edit:[/green] {resolved}"
            )
            return
        path_candidate = Path(rest).expanduser()
        is_path_like = path_candidate.suffix.lower() == ".org" or path_candidate.is_file()
        if is_path_like:
            ok_path, res = assert_org_path_under_roam(path_candidate, org_roam_dir)
            if not ok_path:
                chat_console.print(f"[red]{escape(str(res))}[/red]")
                return
            if isinstance(res, Path):
                engine.set_roam_edit_target(res)
            chat_console.print(f"[green]Opened for /edit:[/green] {res}")
            return
        fragment = rest
        ok_find, matches = find_org_by_title(org_roam_dir, fragment)
        if not ok_find:
            chat_console.print(f"[red]Could not search: {org_roam_dir}[/red]")
            return
        if not matches:
            chat_console.print(f"[dim]No org files found matching title '{fragment}'.[/dim]")
            return
        if len(matches) > 1:
            chat_console.print(
                f"[yellow]{len(matches)} files match '{fragment}'; narrow the title or use a path:[/yellow]"
            )
            for i, p in enumerate(matches, start=1):
                chat_console.print(f"  [cyan]{i}.[/cyan] {p}")
            chat_console.print()
            return
        engine.set_roam_edit_target(matches[0])
        chat_console.print(f"[green]Opened for /edit:[/green] {matches[0]}")
        return

    if cmd == "/edit":
        target = engine.get_roam_edit_target()
        if target is None:
            chat_console.print(
                "[yellow]No edit target. Use /open (today, path, or unique title) first.[/yellow]\n"
                "[dim]Usage: /edit <heading> :: <text>[/dim]"
            )
            return
        rest = raw[len("/edit"):].strip()
        if " :: " not in rest:
            chat_console.print("[yellow]Usage: /edit <heading> :: <text>[/yellow]")
            return
        heading, _, text = rest.partition(" :: ")
        heading = heading.strip()
        text = text.strip()
        if not heading or not text:
            chat_console.print("[yellow]Usage: /edit <heading> :: <text>[/yellow]")
            return
        ok, msg = append_to_heading(target, heading, text, create_heading_if_missing=True)
        color = "green" if ok else "red"
        chat_console.print(f"[{color}]{escape(msg)}[/{color}]")
        return

    if cmd == "/edit_browse":
        if org_roam_dir is None:
            chat_console.print(
                "[yellow]/edit_browse requires org-roam dir "
                "(set journaler.org_journal_dir or start with 'journaler chat')[/yellow]"
            )
            return

        from engineering_hub.journaler.file_browser import browse_org_file

        chat_console.print("[dim]Opening file browser… (Esc or q to cancel)[/dim]")
        selected = browse_org_file(org_roam_dir)

        if selected is None:
            chat_console.print("[dim]No file selected.[/dim]")
            return

        ok_path, res = assert_org_path_under_roam(selected, org_roam_dir)
        if not ok_path:
            chat_console.print(f"[red]{escape(str(res))}[/red]")
            return
        if isinstance(res, Path):
            engine.set_roam_edit_target(res)
            chat_console.print(f"[green]Opened for /edit:[/green] {res}")
        return

    if cmd == "/integrate":
        if task_integrator is None:
            chat_console.print(
                "[yellow]/integrate requires a configured Task-Integrator "
                "(start from a configured workspace).[/yellow]"
            )
            return
        sub = parts[1].lower() if len(parts) > 1 else ""
        if sub == "status":
            chat_console.print(f"[green]{escape(task_integrator.status_summary())}[/green]")
            return
        chat_console.print("[dim]Running Task-Integrator cycle…[/dim]")
        result = task_integrator.run_cycle()
        chat_console.print(f"[green]{escape(result.summary())}[/green]")
        chat_console.print(
            f"[dim]Review and reply inline under "
            f"'* {task_integrator.conversation_section}' in today's journal.[/dim]"
        )
        return

    if cmd == "/topics":
        if topic_finder is None:
            chat_console.print(
                "[yellow]/topics requires a configured Topic Finder "
                "(start from a configured workspace).[/yellow]"
            )
            return
        sub = parts[1].lower() if len(parts) > 1 else ""
        if sub in ("", "status"):
            chat_console.print(f"[green]{escape(topic_finder.status_summary())}[/green]")
            return
        if sub != "find":
            chat_console.print("[yellow]Usage: /topics [find|status][/yellow]")
            return
        from engineering_hub.journaler.topic_finder import heuristic_seeds_from_context

        chat_console.print("[dim]Running Topic Finder cycle…[/dim]")
        result = topic_finder.run_cycle(
            heuristic_seeds=heuristic_seeds_from_context(journal_ctx)
        )
        chat_console.print(f"[green]{escape(result.summary())}[/green]")
        chat_console.print(
            f"[dim]Review and reply inline under "
            f"'* {topic_finder.conversation_section}' in today's journal.[/dim]"
        )
        return

    chat_console.print(
        f"[yellow]Unknown command '{cmd}'. Type /help for available commands.[/yellow]"
    )


def cmd_journaler(args: argparse.Namespace) -> int:
    """Journaler daemon commands."""
    sub = getattr(args, "journaler_command", None)
    if sub is None:
        console.print(
            "[yellow]Usage: engineering-hub journaler"
            " {start|chat|tui|briefing|summarize|export|status|scan|clear|download|pipeline}[/yellow]"
        )
        return 1

    settings = load_settings(args.config)
    _configure_director_gate(settings)

    needs_model = sub in ("start", "chat", "tui", "summarize") or (
        sub == "briefing" and not getattr(args, "latest", False)
    ) or (sub == "export" and getattr(args, "summarize", False))

    try:
        spec = resolve_journaler_model_spec(
            settings,
            cli_model=getattr(args, "journaler_model", None),
            cli_profile=getattr(args, "journaler_profile", None),
        )
    except ValueError as exc:
        console.print(f"[red]Error:[/red] {exc}")
        return 1

    had_empty_path = not (spec.model_path or "").strip()
    spec = ensure_spec_model_path(spec, DEFAULT_JOURNALER_MLX_MODEL_ID)
    model_path = spec.model_path

    if had_empty_path and needs_model:
        console.print(
            "[dim]No [cyan]journaler.model_path[/cyan], [cyan]mlx.model_path[/cyan], or "
            "[cyan]journaler.models[/cyan] model_path in config; "
            f"using default Hugging Face id [cyan]{model_path}[/cyan].[/dim]"
        )

    if needs_model and not _is_model_cached(model_path):
        console.print(
            f"[yellow]Model [cyan]{model_path}[/cyan] is not in the local HF cache.[/yellow]\n"
            "  Run [bold cyan]engineering-hub journaler download[/bold cyan] first to pre-fetch it\n"
            "  (recommended — ~17GB for a 32B 4-bit checkpoint), or continue and it will\n"
            "  download automatically now (may take several minutes on a slow connection)."
        )

    from engineering_hub.corpus_service_factory import build_corpus_service_from_settings
    from engineering_hub.journaler.context import JournalContext
    from engineering_hub.journaler.conversations_config import conversations_config_from_settings
    from engineering_hub.journaler.daemon import (
        JournalerConfig,
        generate_briefing_now,
        output_limit_config_from_settings,
        pressure_config_from_settings,
        run_daemon,
    )

    memory_service = None
    if settings.memory_enabled:
        try:
            from engineering_hub.memory.service import MemoryService

            memory_service = MemoryService.from_workspace(
                workspace_dir=settings.workspace_dir,
                ollama_host=settings.ollama_host,
                ollama_model=settings.ollama_embed_model,
                enabled=settings.memory_enabled,
            )
        except Exception as exc:
            console.print(f"[yellow]Warning:[/yellow] Memory service unavailable: {exc}")

    corpus_service = build_corpus_service_from_settings(settings)
    web_search_provider = build_agent_search_provider_from_settings(settings)

    config = JournalerConfig(
        model_path=spec.model_path,
        org_roam_dir=settings.org_journal_dir.parent,
        journal_dir=settings.org_journal_dir,
        workspace_dir=settings.workspace_dir,
        state_dir=settings.journaler_state_dir,
        scan_interval_min=settings.journaler_scan_interval_min,
        briefing_enabled=settings.journaler_briefing_enabled,
        briefing_time=settings.journaler_briefing_time,
        briefing_output_dir=settings.journaler_briefing_output_dir,
        briefing_append_to_journal=settings.journaler_briefing_append_to_journal,
        chat_enabled=settings.journaler_chat_enabled,
        chat_host=settings.journaler_chat_host,
        chat_port=settings.journaler_chat_port,
        slack_enabled=settings.journaler_slack_enabled,
        slack_webhook_url=settings.journaler_slack_webhook_url,
        max_conversation_history=settings.journaler_max_conversation_history,
        max_tokens=spec.max_tokens,
        max_thinking_tokens=spec.max_thinking_tokens,
        model_context_window=spec.model_context_window,
        context_management=pressure_config_from_settings(
            settings,
            model_context_window=spec.model_context_window,
            max_history_turns=settings.journaler_max_conversation_history,
        ),
        output_limit=output_limit_config_from_settings(settings),
        temp=spec.temp,
        top_p=spec.top_p,
        min_p=spec.min_p,
        repetition_penalty=spec.repetition_penalty,
        enable_thinking=spec.enable_thinking,
        mlx_backend=spec.mlx_backend,
        memory_service=memory_service,
        corpus_service=corpus_service,
        web_search_provider=web_search_provider,
        web_search_enabled=settings.agent_web_search_enabled,
        web_search_max_results=settings.agent_web_search_max_results,
        web_search_max_chars=settings.agent_web_search_max_chars,
        web_search_anthropic_backup_enabled=settings.agent_web_search_anthropic_backup_enabled,
        web_search_anthropic_tool_version=settings.agent_web_search_anthropic_tool_version,
        web_search_anthropic_max_uses=settings.agent_web_search_anthropic_max_uses,
        load_max_context_fraction=settings.journaler_load_max_context_fraction,
        load_max_chars_absolute=settings.journaler_load_max_chars_absolute,
        load_min_chars=settings.journaler_load_min_chars,
        load_slack_tokens=settings.journaler_load_slack_tokens,
        agent_backend=settings.journaler_agent_backend,
        skills_dir=settings.journaler_skills_dir,
        mlx_server_enabled=settings.mlx_server_enabled,
        mlx_server_base_url=settings.mlx_server_base_url,
        mlx_server_api_key=settings.mlx_server_api_key,
        mlx_server_timeout_s=settings.mlx_server_timeout_s,
        mlx_server_offer_start=settings.mlx_server_offer_start,
        watch_dirs=list(settings.journaler_watch_dirs)
        if settings.journaler_watch_dirs
        else None,
        scan_org_roam_tree=settings.journaler_scan_org_roam_tree,
        journal_lookback_days=settings.journaler_journal_lookback_days,
        journal_max_files=settings.journaler_journal_max_files,
        pending_tasks_file=settings.resolved_journaler_pending_tasks_file,
        conversation_lookback_days=settings.journaler_conversation_lookback_days,
        conversation_summary_excerpt_chars=(
            settings.journaler_conversation_summary_excerpt_chars
        ),
        roam_task_lookback_days=settings.journaler_roam_task_lookback_days,
        roam_task_max_files=settings.journaler_roam_task_max_files,
        prose_completion_detection=settings.journaler_prose_completion_detection,
        org_link_on_relation=settings.journaler_org_link_on_relation,
        discussion_briefing_enabled=settings.journaler_discussion_briefing_enabled,
        discussion_briefing_time=settings.journaler_discussion_briefing_time,
        personas_dir=settings.journaler_personas_dir,
        discussion_persona_lookback_days=settings.journaler_discussion_persona_lookback_days,
        discussion_max_tokens_per_persona=settings.journaler_discussion_max_tokens_per_persona,
        coordination_scan_enabled=settings.journaler_coordination_scan_enabled,
        coordination_scan_interval_min=settings.journaler_coordination_scan_interval_min,
        proactive_topic_scout_enabled=settings.journaler_proactive_topic_scout_enabled,
        proactive_topic_scout_max_tokens=settings.journaler_proactive_topic_scout_max_tokens,
        background_work_enabled=settings.journaler_background_work_enabled,
        background_work_interval_min=settings.journaler_background_work_interval_min,
        background_work_max_tasks_per_day=settings.journaler_background_work_max_tasks_per_day,
        background_work_auto_approve=settings.journaler_background_work_auto_approve,
        background_work_agent_backend=settings.journaler_background_work_agent_backend,
        background_work_chat_lookback_days=settings.journaler_background_work_chat_lookback_days,
        task_integrator_enabled=settings.journaler_task_integrator_enabled,
        task_integrator_interval_min=settings.journaler_task_integrator_interval_min,
        task_integrator_conversation_section=settings.journaler_task_integrator_conversation_section,
        task_integrator_output_section=settings.journaler_task_integrator_output_section,
        task_integrator_excluded_sections=list(
            settings.journaler_task_integrator_excluded_sections
        ),
        task_integrator_max_questions=settings.journaler_task_integrator_max_questions,
        task_integrator_weekdays_only=settings.journaler_task_integrator_weekdays_only,
        task_integrator_max_tokens=settings.journaler_task_integrator_max_tokens,
        topic_finder_enabled=settings.journaler_topic_finder_enabled,
        topic_finder_interval_min=settings.journaler_topic_finder_interval_min,
        topic_finder_conversation_section=settings.journaler_topic_finder_conversation_section,
        topic_finder_map_section=settings.journaler_topic_finder_map_section,
        topic_finder_max_questions=settings.journaler_topic_finder_max_questions,
        topic_finder_max_tokens=settings.journaler_topic_finder_max_tokens,
        conversations=conversations_config_from_settings(settings),
    )

    if sub == "start":
        console.print("[bold green]Starting Journaler daemon...[/bold green]")
        console.print(f"  Model: {config.model_path}")
        console.print(f"  Org-roam: {config.org_roam_dir}")
        console.print(f"  Daily journals: {config.journal_dir}")
        console.print(f"  Scan interval: {config.scan_interval_min}min")
        console.print(
            f"  Org scan: {'full roam tree' if config.scan_org_roam_tree else 'journal + watch_dirs only'}"
        )
        if config.briefing_enabled:
            console.print(f"  Briefing at: {config.briefing_time}")
        if config.discussion_briefing_enabled:
            console.print(f"  Discussion briefing at: {config.discussion_briefing_time}")
        if config.coordination_scan_enabled and config.coordination_scan_interval_min > 0:
            console.print(
                f"  Coordination scan every: {config.coordination_scan_interval_min}min"
            )
        if config.chat_enabled:
            console.print(f"  Chat: http://{config.chat_host}:{config.chat_port}")
        try:
            run_daemon(config, settings)
        except KeyboardInterrupt:
            console.print("\n[yellow]Journaler stopped.[/yellow]")
        except Exception as exc:
            console.print(f"[red]Error:[/red] {exc}")
            return 1
        return 0

    elif sub == "chat":
        from engineering_hub.journaler.chat_repl import (
            _PALETTE_SENTINEL,
            COMMAND_CATALOG,
            configure_chat_readline,
            prompt_line,
            set_pending_insertion,
        )
        from engineering_hub.code.pi_executor import build_pi_executor
        from engineering_hub.journaler.delegator import build_delegator
        from engineering_hub.journaler.engine import ConversationEngine
        from engineering_hub.journaler.file_browser import browse_commands
        from engineering_hub.journaler.prompts import (
            build_skills_block,
            build_workspace_layout,
            format_system_prompt,
            load_system_prompt,
        )

        chat_model_ctx = JournalerChatModelContext(settings, spec)
        console.print("[bold]Loading Journaler model for interactive chat...[/bold]")
        from engineering_hub.agents.mlx_server import offer_start_mlx_server_if_needed

        _herdr_resume = ["engineering-hub", *sys.argv[1:]]
        herdr_status.configure(agent="journaler", resume_argv=_herdr_resume)
        offer_start_mlx_server_if_needed(
            settings,
            chat_model_ctx.spec.model_path,
            console=console,
            state_dir=config.state_dir,
        )
        backend = build_journaler_mlx_backend(chat_model_ctx.spec, settings=settings)
        ctx = JournalContext(
            org_roam_dir=config.org_roam_dir,
            journal_dir=config.journal_dir,
            workspace_dir=config.workspace_dir,
            memory_service=config.memory_service,
            state_dir=config.state_dir,
            watch_dirs=config.watch_dirs,
            scan_org_roam_tree=config.scan_org_roam_tree,
            journal_lookback_days=config.journal_lookback_days,
            journal_max_files=config.journal_max_files,
            pending_tasks_file=settings.resolved_journaler_pending_tasks_file,
            conversation_lookback_days=config.conversation_lookback_days,
            conversation_summary_excerpt_chars=config.conversation_summary_excerpt_chars,
        )
        ctx.scan()

        system_template = load_system_prompt(config.state_dir)
        workspace_map = build_workspace_layout(
            config.org_roam_dir, config.workspace_dir, config.journal_dir
        )
        system_prompt = format_system_prompt(
            system_template,
            ctx.get_current_context(),
            workspace_map=workspace_map,
        )
        pressure_cfg_chat = config.get_pressure_config()
        engine = ConversationEngine(
            backend=backend,
            system_prompt=system_prompt,
            log_dir=config.state_dir,
            max_history=config.max_conversation_history,
            max_tokens=config.max_tokens,
            max_thinking_tokens=config.max_thinking_tokens,
            pressure_config=pressure_cfg_chat,
            output_limit=config.get_output_limit(),
            model_context_window=config.model_context_window,
            corpus_service=config.corpus_service,
            load_file_budget=config.get_load_file_budget(),
            memory_service=config.memory_service,
            journal_dir=config.journal_dir,
            relation_threshold=pressure_cfg_chat.conversation_relation_threshold,
            org_link_on_relation=config.org_link_on_relation,
            web_search_provider=config.web_search_provider,
            web_search_enabled=config.web_search_enabled,
            web_search_max_results=config.web_search_max_results,
            web_search_max_chars=config.web_search_max_chars,
            web_search_anthropic_backup_enabled=config.web_search_anthropic_backup_enabled,
            web_search_anthropic_tool_version=config.web_search_anthropic_tool_version,
            web_search_anthropic_max_uses=config.web_search_anthropic_max_uses,
        )
        # Interactive truncation recovery menu for output_limit.policy == "prompt".
        engine.set_output_choice_provider(_interactive_output_choice(console))

        from engineering_hub.journaler.conversations_config import attach_conversations_to_engine

        conv_status = attach_conversations_to_engine(engine, config)
        if conv_status:
            console.print(f"[dim]{escape(conv_status)}[/dim]")
        herdr_status.configure(
            agent="journaler",
            resume_argv=_herdr_resume,
            session_id_provider=lambda: (
                engine.active_conversation.id
                if engine.active_conversation is not None
                else None
            ),
        )

        delegator = build_delegator(
            backend,
            anthropic_api_key=settings.journaler_delegation_api_key(),
            skills_dir=config.skills_dir,
            default_backend=config.agent_backend,
            output_dir=config.workspace_dir / "outputs",
            pi_executor=build_pi_executor(settings),
            proposal_dir=settings.zettelkasten_resolved_proposal_dir,
            zettel_state_path=settings.journaler_state_dir / "zettelkasten_state.json",
            org_journal_dir=settings.org_journal_dir,
            profile_registry=_profile_registry(settings),
            corpus_service=config.corpus_service,
            memory_service=config.memory_service,
        )
        if delegator is not None:
            skills_text = build_skills_block(delegator)
            if skills_text:
                engine._system_prompt = engine._system_prompt.rstrip() + "\n\n" + skills_text
            # Sync base_system_prompt so persona swaps preserve the skills block.
            engine.base_system_prompt = engine._system_prompt

        from engineering_hub.director.conductor import build_conductor, format_reply

        conductor = build_conductor(settings, delegator=delegator)
        if conductor is not None:
            console.print(
                "[dim]Director mode: ask for reviews, agents and queue actions in plain "
                "language.[/dim]"
            )
            # Wire domain-shift detection to the loaded skills.
            from engineering_hub.journaler.context_manager import DomainShiftDetector
            skills_map = {s.name: s for s in delegator.list_skills()}
            engine.domain_shift_detector = DomainShiftDetector(skills_map)

        from engineering_hub.journaler.task_integrator import build_task_integrator
        from engineering_hub.journaler.topic_finder import build_topic_finder

        task_integrator = build_task_integrator(config, engine, delegator)
        topic_finder = build_topic_finder(config, engine)

        configure_chat_readline(
            config.state_dir,
            conversation_jsonl=engine._log_file,
        )

        transcript_path = engine._log_file
        max_hist = config.max_conversation_history
        console.print(
            "[green]Journaler ready. "
            "Type your questions (Ctrl-C, /exit, or exit to leave).[/green]\n"
            "[dim]Tip: /agent and /skills for agent personas; /model_browse to switch model; "
            "/load for files; /load_browse to browse; /help for commands.[/dim]\n"
            "[dim]Ctrl+P opens the command palette. Tab completes slash commands.[/dim]\n"
            "[dim]Context: /status, /budget, /topic — "
            "Clear: /clear, /clear --summarize, /clear --hard[/dim]\n"
            "[dim]Input: Up/Down recall previous lines (saved under .journaler). "
            f"Full transcript: {transcript_path}. "
            f"Longer model memory: raise journaler.max_conversation_history "
            f"(now {max_hist}).[/dim]\n"
        )
        console.print(
            _build_status_bar(
                engine, journaler_model_display_label(chat_model_ctx.spec)
            )
        )
        log = logging.getLogger(__name__)
        try:
            while True:
                herdr_status.report("idle", "waiting for input", agent="journaler")
                try:
                    user_input = prompt_line("You: ")
                except (KeyboardInterrupt, EOFError):
                    raise
                if not user_input:
                    continue
                if user_input.lower() == _PALETTE_SENTINEL:
                    selected = browse_commands(COMMAND_CATALOG)
                    if selected:
                        set_pending_insertion(selected)
                    continue
                if user_input.lower() in ("exit", "quit", ":q"):
                    break
                herdr_status.report("working", "responding", agent="journaler")
                if user_input.startswith("/"):
                    try:
                        _handle_chat_slash_command(
                            user_input,
                            engine,
                            console,
                            org_roam_dir=config.org_roam_dir,
                            daily_journal_dir=settings.org_journal_dir,
                            journaler_model_ctx=chat_model_ctx,
                            journal_ctx=ctx,
                            delegator=delegator,
                            export_settings=settings,
                            export_config=config,
                            export_spec=spec,
                            task_integrator=task_integrator,
                            topic_finder=topic_finder,
                        )
                    except JournalerChatExit:
                        break
                    except Exception as exc:
                        log.exception("Journaler slash command failed")
                        console.print(
                            f"[red]Command failed:[/red] {escape(str(exc))}\n"
                            "[dim]Type /help for commands. You can keep chatting.[/dim]\n"
                        )
                    console.print(
                        _build_status_bar(
                            engine,
                            journaler_model_display_label(chat_model_ctx.spec),
                        )
                    )
                    continue
                try:
                    from engineering_hub.journaler.chat_router import (
                        hub_action_runner,
                        route_natural_language_task,
                    )

                    if conductor is not None and not engine.focus_is_active():
                        reply = conductor.handle(user_input)
                        if not reply.passed:
                            shown = format_reply(reply)
                            console.print("\n[bold]Director:[/bold]")
                            _print_chat_markdown(console, shown)
                            console.print()
                            engine.inject_turn(user_input, reply.text or shown)
                            console.print(
                                _build_status_bar(
                                    engine,
                                    journaler_model_display_label(chat_model_ctx.spec),
                                )
                            )
                            continue

                    mode = (settings.journaler_default_task_mode or "immediate").lower()
                    if conductor is not None:
                        routed_result = None  # the conductor already found nothing to run
                    elif ctx is not None and not engine.focus_is_active():
                        routed_result = route_natural_language_task(
                            user_input,
                            engine=engine,
                            delegator=delegator,
                            mode=mode,
                            pending_tasks_file=settings.resolved_journaler_pending_tasks_file,
                            run_agent_command=lambda cmd: _run_interactive_agent_command(
                                cmd, delegator, ctx, engine, console, settings
                            ),
                            run_action=hub_action_runner(settings, delegator),
                        )
                    else:
                        routed_result = None

                    if routed_result is not None:
                        console.print("\n[bold]Journaler:[/bold]")
                        _print_chat_markdown(console, routed_result.response)
                        console.print()
                        console.print(
                            _build_status_bar(
                                engine,
                                journaler_model_display_label(chat_model_ctx.spec),
                            )
                        )
                        continue

                    # Observe the message for domain shifts before the model call.
                    if engine.domain_shift_detector is not None:
                        engine.domain_shift_detector.observe(user_input)

                    if chat_model_ctx.spec.streaming:
                        console.print("\n[bold]Journaler:[/bold]")
                        _chunks: list[str] = []
                        for _tok in engine.stream_chat(user_input):
                            console.print(_tok, end="", highlight=False)
                            _chunks.append(_tok)
                        console.print()
                        raw_response = "".join(_chunks)
                    else:
                        raw_response = engine.chat(user_input)
                except Exception as exc:
                    log.exception("Journaler chat turn failed")
                    console.print(
                        f"\n[red]Something went wrong:[/red] {escape(str(exc))}\n"
                        "[dim]You can try again, or type /exit to leave.[/dim]\n"
                    )
                    continue

                from engineering_hub.journaler.chat_server import (
                    _extract_dispatch,
                )

                response, dispatch_cmd = _extract_dispatch(raw_response)
                if not chat_model_ctx.spec.streaming:
                    console.print("\n[bold]Journaler:[/bold]")
                    _print_chat_markdown(console, response)
                else:
                    # In streaming mode the tokens were already printed above;
                    # still parse for dispatch commands but skip re-printing.
                    pass
                console.print()

                if dispatch_cmd and ctx is not None:
                    console.print(
                        f"[cyan]Proposed dispatch:[/cyan] {escape(dispatch_cmd)}\n"
                    )
                    herdr_status.report("blocked", "Run it?", agent="journaler")
                    try:
                        confirm = input("Run it? [y/N]: ").strip().lower()
                    except (KeyboardInterrupt, EOFError):
                        confirm = ""
                    finally:
                        herdr_status.report("working", "responding", agent="journaler")
                    if confirm == "y":
                        console.print("[dim]Running agent…[/dim]")
                        try:
                            agent_result = _run_interactive_agent_command(
                                dispatch_cmd, delegator, ctx, engine, console, settings
                            )
                        except Exception as exc:
                            log.exception("Agent dispatch failed")
                            agent_result = f"Agent dispatch failed: {exc}"
                        console.print()
                        _print_chat_markdown(console, agent_result)
                        console.print()
                        engine.inject_turn(
                            user=dispatch_cmd, assistant=agent_result
                        )
                    else:
                        console.print("[dim]Dispatch cancelled.[/dim]\n")

                # Domain shift confirmation — propose persona swap when warranted.
                if (
                    engine.domain_shift_detector is not None
                    and engine.domain_shift_detector.pending_shift is not None
                ):
                    _handle_domain_shift_confirmation(
                        engine, delegator, console
                    )

                console.print(
                    _build_status_bar(
                        engine, journaler_model_display_label(chat_model_ctx.spec)
                    )
                )
        except (KeyboardInterrupt, EOFError):
            pass
        herdr_status.report("idle", "waiting for input", agent="journaler")
        console.print("\n[dim]Chat ended.[/dim]")
        return 0

    elif sub == "tui":
        from engineering_hub.journaler.delegator import build_delegator
        from engineering_hub.journaler.engine import ConversationEngine
        from engineering_hub.journaler.prompts import (
            build_skills_block,
            build_workspace_layout,
            format_system_prompt,
            load_system_prompt,
        )

        console.print("[bold]Loading Journaler for TUI mode...[/bold]")
        from engineering_hub.agents.mlx_server import offer_start_mlx_server_if_needed

        _herdr_resume = ["engineering-hub", *sys.argv[1:]]
        herdr_status.configure(agent="journaler", resume_argv=_herdr_resume)
        offer_start_mlx_server_if_needed(
            settings,
            spec.model_path,
            console=console,
            state_dir=config.state_dir,
        )
        backend = build_journaler_mlx_backend(spec, settings=settings)
        ctx = JournalContext(
            org_roam_dir=config.org_roam_dir,
            journal_dir=config.journal_dir,
            workspace_dir=config.workspace_dir,
            memory_service=config.memory_service,
            state_dir=config.state_dir,
            watch_dirs=config.watch_dirs,
            scan_org_roam_tree=config.scan_org_roam_tree,
            journal_lookback_days=config.journal_lookback_days,
            journal_max_files=config.journal_max_files,
            pending_tasks_file=settings.resolved_journaler_pending_tasks_file,
            conversation_lookback_days=config.conversation_lookback_days,
            conversation_summary_excerpt_chars=config.conversation_summary_excerpt_chars,
        )
        ctx.scan()

        system_template = load_system_prompt(config.state_dir)
        workspace_map = build_workspace_layout(
            config.org_roam_dir, config.workspace_dir, config.journal_dir
        )
        system_prompt = format_system_prompt(
            system_template,
            ctx.get_current_context(),
            workspace_map=workspace_map,
        )
        pressure_cfg_tui = config.get_pressure_config()
        engine = ConversationEngine(
            backend=backend,
            system_prompt=system_prompt,
            log_dir=config.state_dir,
            max_history=config.max_conversation_history,
            max_tokens=config.max_tokens,
            pressure_config=pressure_cfg_tui,
            model_context_window=config.model_context_window,
            corpus_service=config.corpus_service,
            load_file_budget=config.get_load_file_budget(),
            memory_service=config.memory_service,
            journal_dir=config.journal_dir,
            relation_threshold=pressure_cfg_tui.conversation_relation_threshold,
            org_link_on_relation=config.org_link_on_relation,
            web_search_provider=config.web_search_provider,
            web_search_enabled=config.web_search_enabled,
            web_search_max_results=config.web_search_max_results,
            web_search_max_chars=config.web_search_max_chars,
            web_search_anthropic_backup_enabled=config.web_search_anthropic_backup_enabled,
            web_search_anthropic_tool_version=config.web_search_anthropic_tool_version,
            web_search_anthropic_max_uses=config.web_search_anthropic_max_uses,
        )

        from engineering_hub.journaler.conversations_config import attach_conversations_to_engine

        attach_conversations_to_engine(engine, config)
        herdr_status.configure(
            agent="journaler",
            resume_argv=_herdr_resume,
            session_id_provider=lambda: (
                engine.active_conversation.id
                if engine.active_conversation is not None
                else None
            ),
        )

        delegator = build_delegator(
            backend,
            anthropic_api_key=settings.journaler_delegation_api_key(),
            skills_dir=config.skills_dir,
            default_backend=config.agent_backend,
            output_dir=config.workspace_dir / "outputs",
            proposal_dir=settings.zettelkasten_resolved_proposal_dir,
            zettel_state_path=settings.journaler_state_dir / "zettelkasten_state.json",
            org_journal_dir=settings.org_journal_dir,
            profile_registry=_profile_registry(settings),
            corpus_service=config.corpus_service,
            memory_service=config.memory_service,
        )
        if delegator is not None:
            skills_text = build_skills_block(delegator)
            if skills_text:
                engine._system_prompt = engine._system_prompt.rstrip() + "\n\n" + skills_text

        chat_model_ctx = JournalerChatModelContext(settings, spec)
        model_label = spec.profile_name or Path(spec.model_path).name

        from engineering_hub.journaler.tui import run_tui

        run_tui(
            engine=engine,
            delegator=delegator,
            config=config,
            model_label=model_label,
            settings=settings,
            model_ctx=chat_model_ctx,
        )
        return 0

    elif sub == "briefing":
        briefing_dir = config.briefing_output_dir or (config.state_dir / "briefings")

        if getattr(args, "latest_discussion", False):
            if briefing_dir and briefing_dir.exists():
                files = sorted(briefing_dir.glob("discussion-*.md"), reverse=True)
                if files:
                    console.print(files[0].read_text(encoding="utf-8"))
                    return 0
            console.print("[dim]No discussion briefings available yet.[/dim]")
            return 0

        if args.latest:
            if briefing_dir and briefing_dir.exists():
                # Exclude discussion-*.md files from standard --latest
                files = sorted(
                    [f for f in briefing_dir.glob("*.md") if not f.name.startswith("discussion-")],
                    reverse=True,
                )
                if files:
                    console.print(files[0].read_text(encoding="utf-8"))
                    return 0
            console.print("[dim]No briefings available yet.[/dim]")
            return 0

        if getattr(args, "coordination_scan", False):
            from engineering_hub.journaler.daemon import (
                _coordination_scan,
                generate_briefing_now,
            )

            console.print("[bold]Running Coordination Analyst scan...[/bold]")
            try:
                # Build minimal context + engine via generate_briefing_now's bootstrap path
                from engineering_hub.journaler.context import JournalContext

                ptf = config.pending_tasks_file
                if ptf is None:
                    ptf = config.workspace_dir / ".journaler" / "pending-tasks.org"
                ctx = JournalContext(
                    org_roam_dir=config.org_roam_dir,
                    journal_dir=config.journal_dir,
                    workspace_dir=config.workspace_dir,
                    memory_service=config.memory_service,
                    state_dir=config.state_dir,
                    watch_dirs=config.watch_dirs,
                    scan_org_roam_tree=config.scan_org_roam_tree,
                    journal_lookback_days=config.journal_lookback_days,
                    journal_max_files=config.journal_max_files,
                    pending_tasks_file=ptf,
                    conversation_lookback_days=config.conversation_lookback_days,
                    conversation_summary_excerpt_chars=config.conversation_summary_excerpt_chars,
                )
                ctx.scan()
                backend = build_journaler_mlx_backend(
                    spec_from_journaler_config(config),
                    settings=config,
                )
                from engineering_hub.journaler.delegator import build_delegator

                delegator = build_delegator(
                    backend,
                    anthropic_api_key=settings.journaler_delegation_api_key(),
                    skills_dir=config.skills_dir,
                    default_backend=config.agent_backend,
                    output_dir=config.workspace_dir / "outputs",
                    proposal_dir=settings.zettelkasten_resolved_proposal_dir,
                    zettel_state_path=settings.journaler_state_dir / "zettelkasten_state.json",
                    org_journal_dir=settings.org_journal_dir,
                    profile_registry=_profile_registry(settings),
                    corpus_service=config.corpus_service,
                    memory_service=config.memory_service,
                )
                _coordination_scan(config=config, context=ctx, delegator=delegator)
                output_dir = config.state_dir / "outputs" / "coordination"
                from datetime import date as _date
                today_str = _date.today().isoformat()
                output_path = output_dir / f"{today_str}.md"
                if output_path.exists():
                    console.print(f"\n{escape(output_path.read_text(encoding='utf-8'))}")
                else:
                    console.print("[yellow]Coordination scan completed but produced no output.[/yellow]")
            except Exception as exc:
                console.print(f"[red]Error:[/red] {exc}")
                return 1
            return 0

        if getattr(args, "discussion", False):
            from engineering_hub.journaler.daemon import generate_discussion_now

            console.print("[bold]Generating Topics Discussion Briefing...[/bold]")
            try:
                discussion = generate_discussion_now(config)
                console.print(f"\n{escape(discussion)}")
            except Exception as exc:
                console.print(f"[red]Error:[/red] {exc}")
                return 1
            return 0

        console.print("[bold]Generating briefing on demand...[/bold]")
        try:
            briefing = generate_briefing_now(config)
            console.print(f"\n{escape(briefing)}")
        except Exception as exc:
            console.print(f"[red]Error:[/red] {exc}")
            return 1
        return 0

    elif sub == "summarize":
        from engineering_hub.journaler.daemon import generate_summary_now

        console.print("[bold]Generating daily summary from today's conversation history...[/bold]")
        try:
            summary_path = generate_summary_now(config)
            console.print(f"[green]Daily summary written to[/green] [cyan]{summary_path}[/cyan]")
        except ValueError as exc:
            console.print(f"[yellow]{escape(str(exc))}[/yellow]")
            return 0
        except Exception as exc:
            console.print(f"[red]Error:[/red] {exc}")
            return 1
        return 0

    elif sub == "status":
        state_file = config.state_dir / "state.json"
        if state_file.exists():
            import json

            data = json.loads(state_file.read_text(encoding="utf-8"))
            table = Table(title="Journaler Status")
            table.add_column("Setting", style="cyan")
            table.add_column("Value", style="green")
            table.add_row("Model", config.model_path)
            table.add_row("State Dir", str(config.state_dir))
            table.add_row("Last Scan", data.get("last_scan", "never"))
            table.add_row("Tracked Files", str(len(data.get("file_mtimes", {}))))
            table.add_row("Chat Endpoint", f"http://{config.chat_host}:{config.chat_port}")
            console.print(table)
        else:
            console.print("[dim]Journaler has not run yet. No state file found.[/dim]")
            console.print(f"  Expected at: {state_file}")
        return 0

    elif sub == "scan":
        console.print("[bold]Running scan...[/bold]")
        ctx = JournalContext(
            org_roam_dir=config.org_roam_dir,
            journal_dir=config.journal_dir,
            workspace_dir=config.workspace_dir,
            memory_service=config.memory_service,
            state_dir=config.state_dir,
            watch_dirs=config.watch_dirs,
            scan_org_roam_tree=config.scan_org_roam_tree,
            journal_lookback_days=config.journal_lookback_days,
            journal_max_files=config.journal_max_files,
            pending_tasks_file=settings.resolved_journaler_pending_tasks_file,
            conversation_lookback_days=config.conversation_lookback_days,
            conversation_summary_excerpt_chars=config.conversation_summary_excerpt_chars,
        )
        snapshot = ctx.scan()
        console.print(f"  Last scan: {snapshot.last_scan}")
        console.print(f"  Pending tasks: {len(snapshot.pending_tasks)}")
        console.print(f"  Completed tasks: {len(snapshot.completed_tasks)}")
        console.print(f"  Changes: {snapshot.change_summary}")
        return 0

    elif sub == "clear":
        from engineering_hub.journaler.context_manager import ClearStrategy
        from engineering_hub.journaler.engine import ConversationEngine

        hard = getattr(args, "hard", False)
        summarize = getattr(args, "summarize", False)

        if hard:
            strategy = ClearStrategy.HARD
        elif summarize:
            strategy = ClearStrategy.SUMMARIZE
        else:
            strategy = ClearStrategy.SOFT

        if strategy == ClearStrategy.SUMMARIZE:
            console.print("[bold]Loading model to compress history before clearing...[/bold]")
            backend = build_journaler_mlx_backend(spec, settings=settings)
        else:
            backend = None  # type: ignore[assignment]

        # Build a temporary engine pointed at the existing state dir
        # (history is loaded from conversation.jsonl — this is a best-effort
        # in-process clear; primary effect is the JSONL audit trail)
        if backend is not None:
            engine = ConversationEngine(
                backend=backend,
                system_prompt="",
                log_dir=config.state_dir,
                max_tokens=config.max_tokens,
                pressure_config=config.get_pressure_config(),
                model_context_window=config.model_context_window,
                load_file_budget=config.get_load_file_budget(),
            )
            msg = engine.clear(strategy)
        else:
            from engineering_hub.journaler.context_manager import (
                ContextCompressor,
                ConversationHistory,
                execute_clear,
            )
            history = ConversationHistory()
            compressor = ContextCompressor(engine_call=lambda p, t: "")
            msg = execute_clear(strategy, history, compressor)

        console.print(f"[green]{escape(msg)}[/green]")

        if strategy == ClearStrategy.HARD:
            state_file = config.state_dir / "state.json"
            context_cache = config.state_dir / "context_cache.json"
            for f in (state_file, context_cache):
                if f.exists():
                    f.unlink()
                    console.print(f"[dim]Removed {f.name}[/dim]")

        return 0

    elif sub == "download":
        resolved_local = Path(model_path).expanduser()
        if resolved_local.is_dir():
            console.print(f"[green]Model is a local directory — nothing to download:[/green] {resolved_local}")
            return 0

        if _is_model_cached(model_path):
            try:
                from huggingface_hub import try_to_load_from_cache

                cached_path = try_to_load_from_cache(model_path, "config.json")
                parent = Path(cached_path).parent if cached_path else "HF cache"
            except Exception:
                parent = "HF cache"
            console.print(f"[green]Model already cached:[/green] {parent}")
            return 0

        console.print(f"[bold]Downloading Journaler model:[/bold] {model_path}")
        console.print("[dim](This may take several minutes for a ~34GB 8-bit checkpoint)[/dim]\n")
        try:
            from huggingface_hub import snapshot_download

            local_dir = snapshot_download(repo_id=model_path)
            console.print(f"\n[bold green]Download complete.[/bold green] Cached at: {local_dir}")
        except ImportError:
            console.print(
                "[red]Error:[/red] huggingface_hub is not installed. "
                "Install with: pip install 'engineering-hub[mlx]'"
            )
            return 1
        except Exception as exc:
            console.print(f"[red]Download failed:[/red] {exc}")
            return 1
        return 0

    elif sub == "export":
        return _execute_journaler_export(
            args,
            settings=settings,
            config=config,
            spec=spec,
            log=console,
            body_to_stdout=True,
        )

    elif sub == "pipeline":
        pipeline_cmd = getattr(args, "pipeline_command", None)
        if pipeline_cmd != "draft-section":
            console.print(
                "[yellow]Usage: engineering-hub journaler pipeline draft-section "
                '--section "<section>" [--project <id>] [--backend auto|mlx|claude] '
                "[--loop-limit <n>][/yellow]"
            )
            return 1

        from engineering_hub.context.data_gatherer import DataGatherer
        from engineering_hub.orchestration.pipeline import AgentPipeline

        section = args.section
        project_id: int | str | None = None
        if args.pipeline_project_id is not None:
            try:
                project_id = int(args.pipeline_project_id)
            except ValueError:
                project_id = args.pipeline_project_id

        backend = getattr(args, "pipeline_backend", "auto")
        loop_limit = getattr(args, "pipeline_loop_limit", None)

        output_dir = settings.workspace_dir / "outputs"
        gatherer = DataGatherer(output_dir=output_dir)
        pid_for_gather = project_id if project_id is not None else "unknown"

        console.print(f"[bold]Gathering data files for section:[/bold] {section}")
        bundle = gatherer.gather(project_id=pid_for_gather, section_hint=section)
        console.print(f"  Files found: {bundle.summary_line()}")

        if bundle.is_empty:
            console.print(
                "[yellow]Warning:[/yellow] No pre-processed result files found in staging directory.\n"
                "  Ensure external scripts have written their output to:\n"
                f"  {output_dir / 'staging' / f'project-{pid_for_gather}'}\n"
                "  Continuing with empty data bundle."
            )

        # Build a lightweight delegator from settings for CLI use
        from engineering_hub.journaler.delegator import build_delegator

        api_key = settings.anthropic_api_key or ""

        try:

            mlx_backend = build_journaler_mlx_backend(spec, settings=settings)
            delegator = build_delegator(
                mlx_backend,
                anthropic_api_key=api_key,
                output_dir=output_dir,
                proposal_dir=settings.zettelkasten_resolved_proposal_dir,
                zettel_state_path=settings.journaler_state_dir / "zettelkasten_state.json",
                org_journal_dir=settings.org_journal_dir,
                profile_registry=_profile_registry(settings),
            )
        except Exception as exc:
            console.print(f"[red]Error:[/red] Could not initialise agent delegator: {exc}")
            return 1

        if delegator is None:
            console.print(
                "[red]Error:[/red] No agent backend available. "
                "Configure 'anthropic.api_key' or ensure the MLX model is loaded."
            )
            return 1

        pipeline = AgentPipeline(output_dir=output_dir / "pipeline")
        console.print("[bold]Running drafting pipeline…[/bold]")

        try:
            result = pipeline.run(
                section=section,
                data_bundle=bundle,
                delegator=delegator,
                project_id=project_id,
                backend=backend,
                loop_limit=loop_limit,
            )
        except Exception as exc:
            console.print(f"[red]Pipeline error:[/red] {exc}")
            return 1

        if result.artifact_path:
            console.print(f"\n[bold green]Pipeline complete.[/bold green] Artifact: {result.artifact_path}")
        if result.failed:
            console.print(f"[red]Pipeline failed:[/red] {result.failure_reason}")
            return 1

        console.print(result.format_summary())
        return 0

    console.print("[yellow]Unknown journaler command.[/yellow]")
    return 1


def cmd_template(args: argparse.Namespace) -> int:
    """Template analysis, listing, and report drafting commands."""
    sub = getattr(args, "template_command", None)
    if sub is None:
        console.print(
            "[yellow]Usage: engineering-hub template {analyze|list|draft}[/yellow]"
        )
        return 1

    settings = load_settings(args.config)

    if sub == "analyze":
        from engineering_hub.templates.analyzer import TemplateAnalyzer

        docx_dir = Path(args.docx_dir).expanduser().resolve()
        if not docx_dir.is_dir():
            console.print(f"[red]Error:[/red] Directory not found: {docx_dir}")
            return 1

        output_dir = settings.resolved_templates_dir / args.name.lower().replace(" ", "-")
        console.print(f"[bold]Analyzing .docx files in: {docx_dir}[/bold]")

        try:
            analyzer = TemplateAnalyzer(docx_dir, name=args.name)
            skeleton = analyzer.analyze(output_dir)
        except FileNotFoundError as exc:
            console.print(f"[red]Error:[/red] {exc}")
            return 1
        except Exception as exc:
            console.print(f"[red]Error:[/red] Analysis failed: {exc}")
            return 1

        console.print("[bold green]Template analysis complete![/bold green]")
        console.print(f"  Name: {skeleton.name}")
        console.print(f"  Source docs: {skeleton.source_doc_count}")
        console.print(f"  Sections: {len(skeleton.sections)}")
        console.print(f"  Table patterns: {len(skeleton.table_patterns)}")
        console.print(f"  Styles: {len(skeleton.styles)}")
        console.print(f"  Output: {output_dir}")
        return 0

    elif sub == "list":
        templates_dir = settings.resolved_templates_dir
        if not templates_dir.exists():
            console.print("[dim]No templates directory found.[/dim]")
            console.print(f"  Expected at: {templates_dir}")
            console.print(
                "  Run [bold cyan]engineering-hub template analyze <dir>[/bold cyan] to create one."
            )
            return 0

        from engineering_hub.templates.models import ReportSkeleton

        skeletons_found = 0
        table = Table(title="Available Report Templates")
        table.add_column("Name", style="cyan")
        table.add_column("Source Docs", justify="right")
        table.add_column("Sections", justify="right")
        table.add_column("Tables", justify="right")
        table.add_column("Path", style="dim")

        for skeleton_file in sorted(templates_dir.rglob("skeleton.json")):
            try:
                sk = ReportSkeleton.load(skeleton_file)
                table.add_row(
                    sk.name,
                    str(sk.source_doc_count),
                    str(len(sk.sections)),
                    str(len(sk.table_patterns)),
                    str(skeleton_file.parent.relative_to(templates_dir)),
                )
                skeletons_found += 1
            except Exception as exc:
                console.print(f"[yellow]Warning:[/yellow] Could not load {skeleton_file}: {exc}")

        if skeletons_found:
            console.print(table)
        else:
            console.print("[dim]No template skeletons found.[/dim]")
            console.print(
                "  Run [bold cyan]engineering-hub template analyze <dir>[/bold cyan] to create one."
            )
        return 0

    elif sub == "draft":
        from engineering_hub.templates.assembler import ReportAssembler
        from engineering_hub.templates.models import ReportSkeleton
        from engineering_hub.templates.org_context import parse_org_note

        skeleton_name = args.skeleton.lower().replace(" ", "-")
        skeleton_path = settings.resolved_templates_dir / skeleton_name / "skeleton.json"
        if not skeleton_path.exists():
            console.print(f"[red]Error:[/red] Skeleton not found: {skeleton_path}")
            console.print("  Run [bold cyan]engineering-hub template list[/bold cyan] to see available templates.")
            return 1

        skeleton = ReportSkeleton.load(skeleton_path)

        project_note = Path(args.project_note).expanduser().resolve()
        if not project_note.exists():
            console.print(f"[red]Error:[/red] Project note not found: {project_note}")
            return 1

        console.print(f"[bold]Drafting report from template: {skeleton.name}[/bold]")
        console.print(f"  Project note: {project_note}")

        context = parse_org_note(project_note)
        context.metadata["template_skeleton_block"] = skeleton.format_for_agent()
        context.metadata["template_reference_docx"] = skeleton.reference_docx_path

        from engineering_hub.context.formatters import ContextFormatter
        from engineering_hub.core.constants import AgentType

        formatted_context = ContextFormatter.format(context, AgentType.TECHNICAL_WRITER)

        if err := _validate_llm_settings(settings):
            return err

        from engineering_hub.agents.backends import create_backend
        from engineering_hub.agents.worker import AgentWorker
        from engineering_hub.core.models import ParsedTask

        backend = create_backend(settings)
        worker = AgentWorker(
            backend=backend,
            prompts_dir=settings.prompts_dir,
            output_dir=settings.output_dir,
        )

        task = ParsedTask(
            agent="technical-writer",
            status="PENDING",
            project_id=context.project.id or None,
            description=f"Draft {skeleton.name} report for {context.project.title}",
            start_line=0,
            end_line=0,
            raw_block="",
        )

        console.print("[bold]Running technical writer agent...[/bold]")
        try:
            result = worker.execute(task, formatted_context)
        except Exception as exc:
            console.print(f"[red]Error:[/red] Agent execution failed: {exc}")
            return 1

        if not result.success:
            console.print(f"[red]Error:[/red] {result.error_message}")
            return 1

        md_output = result.agent_response or ""
        console.print(f"[green]Markdown draft generated ({len(md_output)} chars)[/green]")

        if args.output:
            output_path = Path(args.output).expanduser()
        else:
            output_path = settings.output_dir / "docs" / f"{skeleton_name}-draft.docx"

        if output_path.suffix.lower() == ".docx":
            assembler = ReportAssembler(skeleton)
            assembler.assemble(md_output, output_path)
            console.print("[bold green]Report assembled![/bold green]")
            console.print(f"  Output: {output_path}")

            md_path = output_path.with_suffix(".md")
            md_path.write_text(md_output, encoding="utf-8")
            console.print(f"  Markdown: {md_path}")
        else:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(md_output, encoding="utf-8")
            console.print("[bold green]Draft saved![/bold green]")
            console.print(f"  Output: {output_path}")

        return 0

    console.print("[yellow]Unknown template command.[/yellow]")
    return 1


def cmd_capture(args: argparse.Namespace) -> int:
    """Hub capture template management commands."""
    sub = getattr(args, "capture_command", None)
    if sub is None:
        console.print(
            "[yellow]Usage: engineering-hub capture {list|apply|create|import|export-elisp|sync}[/yellow]"
        )
        return 1

    settings = load_settings(args.config)

    from engineering_hub.capture.applicator import apply_template, prompt_for_fields
    from engineering_hub.capture.elisp_generator import generate_elisp
    from engineering_hub.capture.elisp_parser import parse_emacs_config
    from engineering_hub.capture.loader import (
        load_capture_templates,
        save_capture_template,
    )
    from engineering_hub.capture.models import (
        AgentDispatchSpec,
        CaptureTemplate,
        DispatchTrigger,
        FieldSpec,
        FieldType,
        HeadingSpec,
        TemplateType,
    )

    templates_dir = settings.resolved_capture_templates_dir

    if sub == "list":
        hub_templates = load_capture_templates(templates_dir)
        emacs_templates: list[CaptureTemplate] = []
        if settings.emacs_config_path.exists():
            emacs_templates = parse_emacs_config(settings.emacs_config_path)

        table = Table(title="Capture Templates")
        table.add_column("Name", style="cyan")
        table.add_column("Key", style="yellow")
        table.add_column("Type", style="dim")
        table.add_column("Description")
        table.add_column("Fields", justify="right")
        table.add_column("Source", style="dim")

        for tpl in hub_templates.values():
            table.add_row(
                tpl.display_name,
                tpl.key,
                tpl.template_type.value,
                tpl.description[:60],
                str(len(tpl.fields)),
                "yaml",
            )

        for tpl in emacs_templates:
            table.add_row(
                tpl.display_name,
                tpl.key,
                tpl.template_type.value,
                tpl.description[:60],
                str(len(tpl.fields)),
                "emacs",
            )

        console.print(table)
        console.print(
            f"\n[dim]{len(hub_templates)} hub template(s), "
            f"{len(emacs_templates)} Emacs template(s)[/dim]"
        )
        return 0

    elif sub == "apply":
        all_templates = load_capture_templates(templates_dir)
        name = args.template_name
        if name not in all_templates:
            console.print(f"[red]Error:[/red] Template '{name}' not found.")
            console.print("  Available: " + ", ".join(sorted(all_templates.keys())))
            return 1

        tpl = all_templates[name]
        console.print(f"[bold]Applying capture template: {tpl.display_name}[/bold]")

        preset: dict[str, str] = {}
        for kv in (args.field_values or []):
            if "=" in kv:
                k, v = kv.split("=", 1)
                preset[k] = v

        values = prompt_for_fields(tpl.fields, preset)

        org_roam_dir = settings.org_journal_dir.parent
        journal_dir = settings.org_journal_dir

        ok, msg = apply_template(tpl, org_roam_dir, values, journal_dir=journal_dir)
        if ok:
            console.print(f"[green]{msg}[/green]")
            return 0
        else:
            console.print(f"[red]Error:[/red] {msg}")
            return 1

    elif sub == "create":
        console.print("[bold]Create a new hub capture template[/bold]\n")

        name = input("Template name (slug, e.g. 'meeting-notes'): ").strip()
        if not name:
            console.print("[red]Name is required.[/red]")
            return 1

        display_name = input(f"Display name [{name}]: ").strip() or name
        key = input("Emacs key binding (e.g. 'mn'): ").strip()
        description = input("Description: ").strip()

        ttype = input("Type (roam-capture / org-capture) [roam-capture]: ").strip()
        template_type = TemplateType(ttype) if ttype else TemplateType.ROAM_CAPTURE

        target_dir = input("Target directory (relative to org-roam, e.g. 'projects/'): ").strip()
        title_pattern = input("Title pattern (use ${field} placeholders) [${title}]: ").strip() or "${title}"

        tags_raw = input("Filetags (comma-separated): ").strip()
        filetags = [t.strip() for t in tags_raw.split(",") if t.strip()] if tags_raw else []

        # Fields
        fields: list[FieldSpec] = []
        console.print("\n[bold]Define prompted fields (empty name to finish):[/bold]")
        while True:
            fname = input("  Field name: ").strip()
            if not fname:
                break
            fprompt = input(f"  Prompt [{fname}]: ").strip() or fname
            ftype_raw = input("  Type (text/number/date/choice) [text]: ").strip()
            ftype = FieldType(ftype_raw) if ftype_raw else FieldType.TEXT
            fdefault = input("  Default value: ").strip()
            fchoices_raw = input("  Choices (comma-separated, for choice type): ").strip()
            fchoices = [c.strip() for c in fchoices_raw.split(",") if c.strip()] if fchoices_raw else []
            fields.append(FieldSpec(name=fname, prompt=fprompt, type=ftype, default=fdefault, choices=fchoices))

        # Headings
        headings: list[HeadingSpec] = []
        console.print("\n[bold]Define headings (empty title to finish):[/bold]")
        while True:
            htitle = input("  Heading title: ").strip()
            if not htitle:
                break
            hbody = input("  Body text (optional): ").strip()
            headings.append(HeadingSpec(title=htitle, level=1, body=hbody))

        # Agent dispatch
        agent_dispatch = None
        if input("\nAdd agent dispatch? (y/n) [n]: ").strip().lower() == "y":
            atype = input("  Agent type (e.g. 'research'): ").strip()
            adesc = input("  Description template (use ${field} placeholders): ").strip()
            atrigger = input("  Trigger (on_capture/manual/weekly) [manual]: ").strip()
            agent_dispatch = AgentDispatchSpec(
                agent_type=atype,
                description_template=adesc,
                on=DispatchTrigger(atrigger) if atrigger else DispatchTrigger.MANUAL,
            )

        tpl = CaptureTemplate(
            name=name,
            display_name=display_name,
            key=key,
            description=description,
            template_type=template_type,
            target_dir=target_dir,
            title_pattern=title_pattern,
            filetags=filetags,
            fields=fields,
            headings=headings,
            agent_dispatch=agent_dispatch,
        )

        path = save_capture_template(tpl, templates_dir)
        console.print(f"\n[green]Template saved to: {path}[/green]")
        return 0

    elif sub == "import":
        config_path = settings.emacs_config_path
        if not config_path.exists():
            console.print(f"[red]Error:[/red] Emacs config not found: {config_path}")
            return 1

        console.print(f"[bold]Importing from: {config_path}[/bold]")
        emacs_templates = parse_emacs_config(config_path)

        if not emacs_templates:
            console.print("[dim]No capture templates found in config.el[/dim]")
            return 0

        table = Table(title="Templates Found")
        table.add_column("Key", style="yellow")
        table.add_column("Name")
        table.add_column("Type", style="dim")
        for tpl in emacs_templates:
            table.add_row(tpl.key, tpl.display_name, tpl.template_type.value)
        console.print(table)

        if input(f"\nSave {len(emacs_templates)} template(s) to {templates_dir}? (y/n): ").strip().lower() != "y":
            console.print("[dim]Cancelled.[/dim]")
            return 0

        for tpl in emacs_templates:
            save_capture_template(tpl, templates_dir)
            console.print(f"  [green]Saved:[/green] {tpl.name}.yaml")

        console.print(f"\n[bold green]Imported {len(emacs_templates)} template(s).[/bold green]")
        return 0

    elif sub == "export-elisp":
        all_templates = load_capture_templates(templates_dir)
        if not all_templates:
            console.print("[dim]No hub templates to export.[/dim]")
            return 0

        elisp = generate_elisp(list(all_templates.values()))

        if args.output:
            out_path = Path(args.output).expanduser()
            out_path.write_text(elisp, encoding="utf-8")
            console.print(f"[green]Elisp written to: {out_path}[/green]")
        else:
            print(elisp)

        return 0

    elif sub == "sync":
        config_path = settings.emacs_config_path
        console.print("[bold]Capture template sync[/bold]")

        # Import from Emacs
        emacs_templates: list[CaptureTemplate] = []
        if config_path.exists():
            emacs_templates = parse_emacs_config(config_path)
            console.print(f"  Emacs: {len(emacs_templates)} template(s) found")

        # Load hub templates
        hub_templates = load_capture_templates(templates_dir)
        console.print(f"  Hub:   {len(hub_templates)} template(s) loaded")

        # Merge: Emacs templates that don't exist in hub get imported
        imported = 0
        for tpl in emacs_templates:
            if tpl.name not in hub_templates:
                save_capture_template(tpl, templates_dir)
                console.print(f"  [green]+[/green] Imported: {tpl.name}")
                imported += 1

        # Export all hub templates to elisp
        all_templates = load_capture_templates(templates_dir)
        elisp = generate_elisp(list(all_templates.values()))

        elisp_path = templates_dir / "generated-capture-templates.el"
        elisp_path.write_text(elisp, encoding="utf-8")
        console.print(f"\n  Elisp exported to: {elisp_path}")
        console.print(
            f"\n[bold green]Sync complete.[/bold green] "
            f"{imported} imported, {len(all_templates)} total."
        )
        return 0

    console.print("[yellow]Unknown capture command.[/yellow]")
    return 1


def cmd_diagnostic(args: argparse.Namespace) -> int:
    if args.diagnostic_command == "context-pipeline":
        return cmd_diagnostic_context_pipeline(args)
    return 1


def cmd_diagnostic_context_pipeline(args: argparse.Namespace) -> int:
    """Run synthetic tasks through ContextManager + optional AgentWorker; write artifacts."""
    setup_logging(args.verbose)
    settings = _apply_cli_overrides(load_settings(args.config), args)
    settings = settings.model_copy(
        update={
            "context_pipeline_diagnostic_enabled": True,
            "diagnostic_context_audit_prompt": getattr(
                args, "context_audit_prompt", False
            ),
        }
    )
    tasks_path = Path(args.tasks).expanduser().resolve()
    if not tasks_path.is_file():
        console.print(f"[red]Error:[/red] Tasks file not found: {tasks_path}")
        return 1
    if not args.dry_run_context_only:
        if err := _validate_llm_settings(settings):
            return err

    from engineering_hub.diagnostics.runner import run_context_pipeline_diagnostic

    code, run_root = run_context_pipeline_diagnostic(
        settings,
        tasks_path,
        max_tasks=args.max_tasks,
        dry_run_context_only=args.dry_run_context_only,
    )
    console.print(
        f"[bold green]Diagnostic run complete.[/bold green] "
        f"Artifacts under:\n  {run_root}"
    )
    return code


def cmd_memory(args: argparse.Namespace) -> int:
    """Query or inspect the local memory database."""
    setup_logging(args.verbose)
    settings = load_settings(args.config)

    from engineering_hub.memory import MemoryService

    svc = MemoryService.from_workspace(
        workspace_dir=settings.workspace_dir,
        ollama_host=settings.ollama_host,
        ollama_model=settings.ollama_embed_model,
        enabled=settings.memory_enabled,
    )

    if args.memory_command == "stats":
        stats = svc.get_stats()
        console.print_json(data=stats)

    elif args.memory_command == "search":
        results = svc.search(query=args.query, k=args.k)
        if not results:
            console.print("[dim]No results.[/dim]")
        for r in results:
            console.print(r.as_context_snippet())
            console.print()

    elif args.memory_command == "recent":
        rows = svc.browse_recent(limit=args.limit)
        if not rows:
            console.print("[dim]No memories stored yet.[/dim]")
        for r in rows:
            date_str = (r.get("created_at") or "")[:10]
            console.print(f"[cyan]{date_str}[/cyan] [{r['source']}] {r['content'][:120]}")

    else:
        console.print("[yellow]Usage: engineering-hub memory {stats|search|recent}[/yellow]")

    svc.db.close()
    return 0


def cmd_docker(args: argparse.Namespace) -> int:
    """Docker container management commands."""
    sub = getattr(args, "docker_command", None)
    if sub is None:
        console.print("[yellow]Usage:[/yellow] engineering-hub docker {build|status|prune}")
        return 0

    setup_logging(args.verbose)
    settings = load_settings(args.config)

    from engineering_hub.container.docker_executor import DockerExecutor, DockerExecutorError

    if sub == "build":
        try:
            executor = DockerExecutor(settings)
            context_dir = Path.cwd()
            console.print(f"[bold]Building image {settings.docker_task_image}...[/bold]")
            executor.build_image(context_dir)
            console.print(f"[green]Image built successfully: {settings.docker_task_image}[/green]")
            return 0
        except DockerExecutorError as e:
            console.print(f"[red]Error:[/red] {e}")
            return 1
        except Exception as e:
            console.print(f"[red]Build failed:[/red] {e}")
            return 1

    if sub == "status":
        executor = DockerExecutor(settings)
        info = executor.status()

        table = Table(title="Docker Status")
        table.add_column("Key", style="cyan")
        table.add_column("Value")

        table.add_row("Image", info.get("image", "n/a"))
        table.add_row("Image available", str(info.get("image_available", False)))
        if info.get("image_size"):
            table.add_row("Image size", info["image_size"])
        table.add_row("Network", info.get("network", "n/a"))
        table.add_row("Provider", info.get("provider", "n/a"))
        table.add_row("Max concurrent", str(info.get("max_concurrent", "n/a")))

        running = info.get("running_containers", [])
        table.add_row("Running containers", str(len(running)))
        for c in running:
            table.add_row(f"  {c['name']}", c.get("status", ""))

        console.print(table)
        return 0

    if sub == "prune":
        executor = DockerExecutor(settings)
        console.print("[bold]Pruning stopped task containers...[/bold]")
        output = executor.prune_containers()
        if output:
            console.print(output)
        console.print("[green]Done.[/green]")
        return 0

    return 0


def cmd_load(args: argparse.Namespace) -> int:
    """Load a file or directory into the persistent memory store."""
    setup_logging(args.verbose)
    settings = load_settings(args.config)

    path = Path(args.path).expanduser().resolve()
    if not path.exists():
        console.print(f"[red]Error:[/red] Path not found: {path}")
        return 1

    from engineering_hub.memory.service import MemoryService

    svc = MemoryService.from_workspace(
        workspace_dir=settings.workspace_dir,
        ollama_host=settings.ollama_host,
        ollama_model=settings.ollama_embed_model,
        enabled=settings.memory_enabled,
    )

    if not settings.memory_enabled:
        console.print(
            "[yellow]Warning:[/yellow] Memory is disabled in config. "
            "Enable it with `memory.enabled: true`."
        )
        return 1

    extra_tags: list[str] = list(args.tag) if args.tag else []
    project_id: int | None = args.project

    def _collect_files(root: Path) -> list[Path]:
        if root.is_file():
            return [root]
        pattern = "**/*" if args.recursive else "*"
        return sorted(
            p for p in root.glob(pattern)
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
        )

    candidates = _collect_files(path)
    if not candidates:
        console.print(
            f"[yellow]No supported files found at:[/yellow] {path}\n"
            f"Supported extensions: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )
        return 1

    console.print(f"[bold]Loading {len(candidates)} file(s) into memory...[/bold]")

    stored = 0
    skipped = 0
    for file_path in candidates:
        try:
            content = read_path_content_for_load(file_path)
        except Exception as exc:
            console.print(f"  [red]✗[/red] {file_path.name}: {exc}")
            skipped += 1
            continue

        tags = ["manual", f"file:{file_path.name}"] + extra_tags
        row_id = svc.capture(
            content=content,
            source="manual",
            project_id=project_id,
            tags=tags,
        )
        if row_id is not None:
            size_kb = len(content) / 1024
            console.print(f"  [green]✓[/green] {file_path.name} ({size_kb:.1f} KB) → memory #{row_id}")
            stored += 1
        else:
            console.print(f"  [yellow]![/yellow] {file_path.name}: stored without embedding (Ollama unavailable?)")
            stored += 1

    svc.db.close()
    console.print(
        f"\n[bold green]Done.[/bold green] {stored} file(s) captured, {skipped} skipped."
    )
    return 0 if skipped == 0 else 1


def _zettel_memory_service(settings: Settings) -> object | None:
    """Build memory service for link suggestions when memory is enabled."""
    if not settings.memory_enabled:
        return None

    return MemoryService.from_workspace(
        workspace_dir=settings.workspace_dir,
        ollama_host=settings.ollama_host,
        ollama_model=settings.ollama_embed_model,
        enabled=settings.memory_enabled,
    )


def _propose_zettelkasten_notes(
    settings: Settings,
    *,
    memory_service: object | None = None,
    lookback_days: int | None = None,
) -> tuple[int, str]:
    if not settings.zettelkasten_enabled:
        return 1, "Zettelkasten workflow is disabled in config."

    state_path = default_state_path(settings.workspace_dir)
    state = ZettelkastenState.load(state_path)
    days = lookback_days or settings.zettelkasten_journal_lookback_days
    candidates = detect_candidates(
        settings.org_journal_dir,
        markers=settings.zettelkasten_markers,
        lookback_days=days,
    )
    batch = create_proposal_batch(
        candidates,
        state=state,
        memory_service=memory_service,
        link_top_k=settings.zettelkasten_link_top_k,
        link_threshold=settings.zettelkasten_link_similarity_threshold,
    )
    if not batch.notes:
        return 0, (
            f"No new Zettelkasten candidates found in the last {days} day(s). "
            f"Scanned {len(candidates)} marked span(s)."
        )

    json_path, org_path = write_proposal_batch(
        batch,
        settings.zettelkasten_resolved_proposal_dir,
        state=state,
    )
    state.save(state_path)
    return 0, (
        f"Created {len(batch.notes)} proposed note(s).\n"
        f"Review: {org_path}\n"
        f"Apply JSON: {json_path}"
    )


def _profile_registry(settings):
    """The ``llm_profiles`` registry, or None when no profiles are configured."""
    if not getattr(settings, "llm_profiles", None):
        return None
    from engineering_hub.llm.profiles import ProfileRegistry

    return ProfileRegistry.from_settings(settings)


def _vault_backend(args: argparse.Namespace, settings, *, use: bool = True):
    """Backend factory and label for a vault command.

    ``--model <profile>`` picks a named ``llm_profiles`` entry (cloud profiles
    also turn on the private-note guard, even for ``--dry-run``); otherwise the
    global ``llm_provider`` is used.  Returns ``(factory, label, error_code)``.
    """
    if not use:
        return None, "", None
    name = getattr(args, "model", None)
    if name:
        from engineering_hub.llm.profiles import ProfileRegistry

        registry = ProfileRegistry.from_settings(settings)
        if name not in registry:
            known = ", ".join(registry.names()) or "none configured"
            console.print(f"[red]Error:[/red] unknown model profile {name!r} (profiles: {known})")
            return None, "", 1
        factory = registry.factory(name)
        return factory, factory.profile.label, None
    if getattr(args, "dry_run", False):
        return None, settings.llm_provider, None
    if err := _validate_llm_settings(settings):
        return None, "", err
    from engineering_hub.agents.backends import create_backend

    def backend_factory():
        return create_backend(settings)

    return backend_factory, settings.llm_provider, None


def cmd_vault(args: argparse.Namespace) -> int:
    """Vault health report and on-demand LLM note review (read-only on notes)."""
    from engineering_hub.vault.commands import run_health, run_note_review

    sub = getattr(args, "vault_command", None)
    if sub == "search" and getattr(args, "json", False):
        # Keep stdout pure JSON: swallow the "Loading config from" line.
        with console.capture():
            settings = _apply_cli_overrides(load_settings(args.config), args)
    else:
        settings = _apply_cli_overrides(load_settings(args.config), args)
    roam_dir = (
        Path(args.roam_dir).expanduser()
        if getattr(args, "roam_dir", None)
        else settings.org_journal_dir.parent
    )

    def _out(text: str) -> None:
        console.print(escape(text), highlight=False)

    if sub == "health":
        snapshot_dir = settings.journaler_state_dir / "vault_health" if args.save else None
        return run_health(
            roam_dir,
            json_path=Path(args.json) if args.json else None,
            snapshot_dir=snapshot_dir,
            top=args.top,
            out=_out,
        )

    if sub == "review":
        backend_factory, model_label, err = _vault_backend(args, settings, use=True)
        if err:
            return err

        out_dir = (
            Path(args.out_dir).expanduser()
            if args.out_dir
            else settings.output_dir / "note-reviews"
        )
        return run_note_review(
            roam_dir,
            args.note,
            out_dir=out_dir,
            backend_factory=backend_factory,
            prompts_dir=settings.prompts_dir,
            heading=args.heading,
            part=args.part,
            all_parts=args.all_parts,
            max_context_tokens=args.max_context_tokens,
            response_tokens=args.response_tokens,
            dry_run=args.dry_run,
            prompt_out=Path(args.prompt_out) if args.prompt_out else None,
            model_label=model_label,
            out=_out,
        )

    if sub == "postmortem":
        return _cmd_vault_postmortem(args, settings, roam_dir, _out)

    if sub == "links":
        return _cmd_vault_links(args, settings, roam_dir, _out)

    if sub == "librarian":
        return _cmd_vault_librarian(args, settings, roam_dir, _out)

    if sub == "discuss":
        return _cmd_vault_discuss(args, settings, roam_dir, _out)

    if sub == "suggest":
        return _cmd_vault_suggest(args, settings, roam_dir, _out)

    if sub == "eval":
        return _cmd_vault_eval(args, settings, roam_dir, _out)

    if sub == "qualify":
        return _cmd_vault_qualify(args, settings, roam_dir, _out)

    if sub == "usage":
        return _cmd_vault_usage(settings, _out)

    if sub == "export-index":
        return _cmd_vault_export_index(args, roam_dir, _out)

    if sub == "db":
        return _cmd_vault_db(args, settings, roam_dir, _out)

    if sub == "search":
        return _cmd_vault_search(args, settings, roam_dir, _out)

    if sub == "label":
        return _cmd_vault_label(args, settings, roam_dir, _out)

    if sub == "embed":
        return _cmd_vault_embed(args, settings, roam_dir, _out)

    if sub == "check":
        from engineering_hub.vault.check import main as check_main

        argv = ["--root", str(roam_dir)]
        if args.base:
            argv += ["--base", args.base]
        for flag in ("all", "strict", "json", "github"):
            if getattr(args, flag):
                argv.append(f"--{flag}")
        return check_main(argv)

    console.print(
        "[yellow]Usage:[/yellow] engineering-hub vault "
        "{health|review|postmortem|links|librarian|discuss|suggest|eval|qualify|usage|export-index|db|"
        "search|embed|label|check}"
    )
    return 1


def _cmd_vault_eval(args: argparse.Namespace, settings, roam_dir: Path, _out) -> int:
    """``vault eval``: same notes, several model profiles, one side-by-side file."""
    from engineering_hub.llm.profiles import ProfileRegistry, parse_model_list
    from engineering_hub.vault.model_eval import run_model_eval

    registry = ProfileRegistry.from_settings(settings)
    names = parse_model_list(args.models)
    unknown = [n for n in names if n not in registry]
    if unknown:
        known = ", ".join(registry.names()) or "none configured"
        console.print(
            f"[red]Error:[/red] unknown model profile(s): {', '.join(unknown)} (profiles: {known})"
        )
        return 1
    out_dir = Path(args.out_dir).expanduser() if args.out_dir else settings.output_dir / "model-evals"
    return run_model_eval(
        roam_dir,
        args.note,
        models={n: registry.factory(n) for n in names},
        out_dir=out_dir,
        prompts_dir=settings.prompts_dir,
        max_context_tokens=args.max_context_tokens,
        response_tokens=args.response_tokens,
        seed=args.seed,
        out=_out,
    )


def _cmd_vault_qualify(args: argparse.Namespace, settings, roam_dir: Path, _out) -> int:
    """``vault qualify cases|run|review|agree``: test local models on your own tasks."""
    import json as _json
    from datetime import datetime

    from engineering_hub.llm.profiles import ProfileRegistry, parse_model_list
    from engineering_hub.vault import discuss, hub_suggest, qualify
    from engineering_hub.vault.index import VaultIndex
    from engineering_hub.vault.sensitivity import LocalModel, NotLocalError
    from engineering_hub.vault.topic_hubs import read_topic_hubs

    base = settings.output_dir / "model-qualify"
    cases_path = base / qualify.CASES_FILENAME
    now = datetime.now()
    step = getattr(args, "qualify_command", None)

    def cloud_view(factory):
        full = VaultIndex.build(roam_dir)
        return hub_suggest.cleared_index(full, factory, read_topic_hubs(roam_dir))

    if step == "cases":
        if cases_path.exists() and not args.force:
            _out(f"{cases_path} exists. Use --force to replace it: older runs keep their own copy.")
            return 1
        people = discuss.load_discussion_personas(settings.journaler_personas_dir)
        cases = qualify.build_cases(roam_dir, people, now.date(), args.max_context_tokens)
        if not cases:
            _out("No cases: no hub has new journal passages that are cleared.")
            return 1
        qualify.save_cases(cases_path, cases, now)
        _out(f"{len(cases)} cases in {cases_path}")
        return 0

    if step == "run":
        if not cases_path.exists():
            _out("No cases yet: run `engineering-hub vault qualify cases` first.")
            return 1
        registry = ProfileRegistry.from_settings(settings)
        models = {}
        for name in parse_model_list(args.models):
            model, _, url = name.partition("@")
            if name in registry:
                models[name] = registry.factory(name)
            elif "/" in model:
                try:
                    found = LocalModel(model, url or settings.llm_label_url, timeout=900.0)
                except NotLocalError as exc:
                    _out(f"Error: {exc}")
                    return 1
                models[name] = lambda found=found: found
            else:
                known = ", ".join(registry.names()) or "none configured"
                _out(f"Error: {name!r} is not a model profile ({known}) or a model ID with a /")
                return 1
        cases = qualify.load_cases(cases_path)
        cloud = [f for f in models.values() if getattr(f, "profile", None) and f.profile.is_cloud]
        for factory in cloud:
            view = cloud_view(factory)
            cases = [c for c in cases if qualify.still_cleared(c, view)]
        extra = {}
        if args.prompts:
            extra = _json.loads(Path(args.prompts).expanduser().read_text(encoding="utf-8"))
        if not args.no_quiz:
            cases += qualify.quiz_cases()
        run_dir = base / "runs" / f"{now:%Y%m%d-%H%M%S}"
        data = qualify.run_models(
            cases, models, run_dir, repeat=args.repeat, extra=extra, now=now, out=_out
        )
        _out(f"Scorecard: {run_dir / 'scorecard.org'}")
        return 0 if any(r["answered"] for r in data["results"]) else 1

    run_dir = Path(args.run).expanduser() if getattr(args, "run", None) else None
    run_dir = run_dir or qualify.latest_run(base)
    if step not in ("review", "agree"):
        _out("Usage: engineering-hub vault qualify {cases|run|review|agree}")
        return 1
    if run_dir is None or not (run_dir / "results.json").exists():
        _out("No run found: run `engineering-hub vault qualify run` first.")
        return 1
    data = _json.loads((run_dir / "results.json").read_text(encoding="utf-8"))

    if step == "review":
        factory, label, err = _vault_backend(args, settings)
        if err:
            return err
        plan = qualify.plan_review(data, cloud_view(factory), all_rounds=args.all_rounds)
        if plan.left_out:
            _out(f"Left out, changed or no longer cleared: {', '.join(plan.left_out)}")
        if not plan.rows:
            _out("Nothing left to review.")
            return 0
        profile = getattr(factory, "profile", None)
        if profile is None and settings.llm_provider == "anthropic":
            label = settings.anthropic_model
        price_in = args.price_in or getattr(profile, "price_in_per_m", 0.0)
        price_out = args.price_out or getattr(profile, "price_out_per_m", 0.0)
        _out(f"Review by {label}: {plan.describe(price_in, price_out)}")
        if not args.yes:
            _out("Nothing was sent. Add --yes to run it.")
            return 0
        qualify.run_review(run_dir, data, plan, factory(), judge_label=label, out=_out)
        _out(f"Scorecard: {run_dir / 'scorecard.org'}")
        _out(f"Grade a few claims yourself in {run_dir / 'grade.org'}")
        return 0

    grade = run_dir / "grade.org"
    found = qualify.agreement(data, grade.read_text(encoding="utf-8")) if grade.exists() else {}
    if not found or not next(iter(found.values()))[1]:
        _out(f"No grades in {grade} yet.")
        return 1
    for question, (same, total) in found.items():
        _out(f"{question}: you and the reviewer agree on {same} of {total}")
    return 0


def cmd_route(args: argparse.Namespace) -> int:
    """``route``: dry run of where a job would run (local or cloud) and why.

    Nothing is sent to any model; it only measures the job and applies the
    ``llm_routing`` rules, privacy rules and spend caps.
    """
    import json as _json

    from engineering_hub.llm.profiles import ProfileRegistry
    from engineering_hub.llm.routing import RoutingRules, estimate_scope, private_material, route

    settings = load_settings(args.config)
    registry = ProfileRegistry.from_settings(settings)
    rules = registry.routing if registry.routing is not None else RoutingRules()
    if args.force:
        rules.enabled = True

    parts: list[str] = []
    for raw in args.file or []:
        path = Path(raw).expanduser()
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            console.print(f"[red]Error:[/red] cannot read {path}: {exc}")
            return 1
        parts.append(f"### {path}\n```\n{text}\n```")
    context = "\n".join(parts)
    if args.context_tokens:
        context += " " * (args.context_tokens * 3)

    scope = estimate_scope(
        rules,
        args.agent,
        args.task,
        context,
        notes=args.notes if args.notes is not None else len(parts),
        project=args.project,
        private_notes=private_material(context, registry.privacy),
        escalate=args.escalate,
        tool_calls=args.tool_calls,
        output_tokens=args.output_tokens,
    )
    decision = route(scope, rules, registry)

    if args.json:
        print(
            _json.dumps(
                {
                    "tier": decision.tier,
                    "backend": decision.backend,
                    "reasons": decision.reasons,
                    "kept_local_because": decision.kept_local_because,
                    "est_cost_usd": round(decision.est_cost_usd, 4),
                    "needs_confirm": decision.needs_confirm,
                    "input_tokens": scope.input_tokens,
                    "output_tokens": scope.output_tokens,
                    "notes": scope.notes,
                    "tool_calls": scope.tool_calls,
                },
                indent=2,
            )
        )
        return 0
    if not rules.enabled:
        console.print(
            "[yellow]Routing is off[/yellow] (no llm_routing block, or enabled: false); "
            "showing the local default. Use --force to try the rules anyway."
        )
    for line in decision.explain():
        console.print(escape(line), highlight=False)
    return 0


def _vault_access_for_cli(args: argparse.Namespace, settings, roam_dir: Path, *, private: bool):
    """A VaultAccess on the shared vault.db; private notes hidden unless *private*.

    The privacy rules are always passed, so the flags in the shared vault.db stay
    right whichever caller synced it last."""
    from engineering_hub.llm.profiles import PrivacyRules
    from engineering_hub.mcp.vault import vault_db_path
    from engineering_hub.vault.access import VaultAccess
    from engineering_hub.vault.cloud_view import label_key, labels_on
    from engineering_hub.vault.embed import embedder_from_settings

    db = Path(args.db).expanduser() if getattr(args, "db", None) else vault_db_path(settings)
    privacy = PrivacyRules(
        tags=list(settings.llm_private_tags or []),
        dirs=list(settings.llm_private_dirs or []),
    )
    return VaultAccess(
        roam_dir,
        privacy=privacy,
        db_path=db,
        include_private=private,
        embedder=embedder_from_settings(settings),
        cleared_by=label_key(settings) if labels_on(settings) else None,
    )


def _cmd_vault_db(args: argparse.Namespace, settings, roam_dir: Path, _out) -> int:
    """``vault db``: sync (or --rebuild) vault.db and print its counts."""
    access = _vault_access_for_cli(args, settings, roam_dir, private=False)
    _out(access.sync(rebuild=args.rebuild).summary())
    for key, value in access.store.stats().items():
        _out(f"  {key}: {value}")
    sem = access.semantic_status()
    if sem.get("enabled"):
        _out(f"  semantic: {sem['embedded']}/{sem['chunks']} passages embedded ({sem['model']})")
        if sem["embedded"] < sem["chunks"]:
            _out("  run `engineering-hub vault embed` to embed the rest")
    return 0


def _cmd_vault_label(args: argparse.Namespace, settings, roam_dir: Path, _out) -> int:
    """``vault label``: a local model decides which passages the cloud may see."""
    from datetime import date as _date

    from engineering_hub.vault.sensitivity import (
        LabelerUnavailable,
        LocalLabeler,
        NotLocalError,
    )

    try:
        labeler = LocalLabeler(settings.llm_label_model, settings.llm_label_url)
    except NotLocalError as exc:
        _out(f"Error: {exc}")
        return 1
    access = _vault_access_for_cli(args, settings, roam_dir, private=True)
    access.sync()
    if args.topics:
        since = _date.fromisoformat(args.since) if args.since else None
        for topic, kind, n, last in access.store.label_topics(labeler.key, since=since)[:40]:
            _out(f"  {n:4} {kind or '?':9} {last or '-':10} {topic}")
        return 0

    def progress(done: int, total: int) -> None:
        if done == total or done % 100 == 0:
            _out(f"  {done}/{total} passages")

    code = 0
    if not args.status:
        try:
            access.store.label_pending(labeler, limit=args.limit, progress=progress)
        except LabelerUnavailable as exc:
            _out(f"Labelling stopped: {exc}. Labels made so far are kept; run it again.")
            code = 1
    counts = access.store.label_counts(labeler.key)
    _out(
        f"{counts.get('cloud', 0)} cleared for the cloud, {counts.get('private', 0)} private, "
        f"{counts.get('unlabelled', 0)} not labelled yet (withheld)."
    )
    if not settings.llm_local_labels:
        _out("Not enforced yet: set llm_privacy.local_labels: true in config.yaml.")
    return code


def _cmd_vault_embed(args: argparse.Namespace, settings, roam_dir: Path, _out) -> int:
    """``vault embed``: embed passages that have no vector yet (local Ollama)."""
    import time

    from engineering_hub.vault.embed import EmbedderUnavailable

    access = _vault_access_for_cli(args, settings, roam_dir, private=False)
    if access.embedder is None:
        _out("Semantic search is turned off (ENGINEERING_HUB_VAULT_EMBED=0).")
        return 1
    if not access.embedder.is_available():
        _out(
            f"Ollama at {access.embedder.host} is not running or lacks "
            f"{access.embedder.model!r}. Start it (ollama serve) and pull the model."
        )
        return 1
    t0 = time.monotonic()

    def progress(done: int, total: int) -> None:
        if done == total or done % 320 == 0:
            _out(f"  {done}/{total} passages")

    try:
        n = access.embed(progress=progress, limit=args.limit)
    except EmbedderUnavailable as exc:
        _out(f"Embedding stopped: {exc}")
        return 1
    sem = access.semantic_status()
    _out(
        f"Embedded {n} passages in {time.monotonic() - t0:.1f}s; "
        f"{sem['embedded']}/{sem['chunks']} done ({sem['model']})."
    )
    return 0


def _cmd_vault_search(args: argparse.Namespace, settings, roam_dir: Path, _out) -> int:
    """``vault search``: ranked nodes (or passages) for a query."""
    import json as _json
    from datetime import date as _date

    access = _vault_access_for_cli(args, settings, roam_dir, private=args.private)
    since = _date.fromisoformat(args.since) if args.since else None
    if args.passages:
        found = access.passages(
            args.query, limit=args.limit, kind=args.kind, since=since, mode=args.mode
        )
        rows = [
            {**node.to_dict(), "section": c.heading, "line": c.line + 1, "text": c.text}
            for node, c in found
        ]
        if args.json:
            print(_json.dumps(rows, indent=2, ensure_ascii=False))
            return 0
        for r in rows:
            where = f" › {r['section']}" if r["section"] else ""
            _out(f"{r['path']}:{r['line']}{where}\n  {r['link']}\n  " +
                 r["text"][:400].replace("\n", "\n  ") + "\n")
        return 0 if rows else 1
    hits = access.search(
        args.query, kind=args.kind, since=since, limit=args.limit, mode=args.mode
    )
    if args.json:
        print(_json.dumps([h.to_dict() for h in hits], indent=2, ensure_ascii=False))
        return 0
    for h in hits:
        line = f":{h.line + 1}" if h.line is not None else ""
        via = f"  ({h.via})" if h.via else ""
        _out(f"{h.score:6.2f}  {h.node.path}{line}  {h.node.link}{via}\n        {h.snippet}")
    return 0 if hits else 1


def _cmd_vault_export_index(args: argparse.Namespace, roam_dir: Path, _out) -> int:
    """``vault export-index``: write (or --check) the INDEX.md node table."""
    from engineering_hub.vault.access import VaultAccess

    # No privacy filter: INDEX.md lives inside the vault and lists only titles and IDs.
    text = VaultAccess(roam_dir).export_index()
    if args.out == "-":
        print(text, end="")
        return 0
    out_path = Path(args.out).expanduser() if args.out else roam_dir / "INDEX.md"
    current = out_path.read_text(encoding="utf-8") if out_path.exists() else None
    if args.check:
        if current == text:
            _out(f"{out_path} is up to date.")
            return 0
        _out(f"{out_path} is out of date. Run: engineering-hub vault export-index")
        return 1
    if current != text:
        out_path.write_text(text, encoding="utf-8")
        _out(f"Wrote {out_path}.")
    else:
        _out(f"{out_path} already up to date.")
    return 0


def _cmd_vault_usage(settings, _out) -> int:
    """``vault usage``: this month's calls, tokens and estimated cost per profile."""
    from engineering_hub.llm.profiles import ProfileRegistry

    registry = ProfileRegistry.from_settings(settings)
    log = registry.usage_log
    rows = log.summary() if log is not None else {}
    if not rows:
        _out("No metered model calls this month (only --model / model: profile calls are logged).")
        return 0
    for name, r in sorted(rows.items()):
        cap = registry.profiles[name].monthly_cap_usd if name in registry else None
        cap_text = f" of ${cap:.2f} cap" if cap is not None else ""
        _out(
            f"{name}: {int(r['calls'])} calls, {int(r['prompt_tokens'])} in / "
            f"{int(r['output_tokens'])} out tokens, ${r['cost_usd']:.4f}{cap_text}"
        )
    return 0


def _cmd_vault_librarian(args: argparse.Namespace, settings, roam_dir: Path, _out) -> int:
    """``vault librarian`` (writes briefs outside the vault, never edits notes)."""
    from engineering_hub.vault.commands import run_librarian

    use_model = not args.no_llm
    backend_factory, model_label, err = _vault_backend(args, settings, use=use_model)
    if err:
        return err

    out_dir = Path(args.out_dir).expanduser() if args.out_dir else settings.output_dir / "librarian"
    return run_librarian(
        roam_dir,
        out_dir=out_dir,
        backend_factory=backend_factory,
        topics=args.topic,
        since=args.since,
        until=args.until,
        days=args.days,
        limit=args.limit,
        redo=args.redo,
        max_passages=args.passages,
        min_score=args.min_score,
        use_model=use_model,
        prompts_dir=settings.prompts_dir,
        max_context_tokens=args.max_context_tokens,
        response_tokens=args.response_tokens,
        dry_run=args.dry_run,
        prompt_out=Path(args.prompt_out) if args.prompt_out else None,
        model_label=model_label,
        digest_dir=None if args.no_digest or args.topic else settings.journaler_state_dir,
        out=_out,
    )


def _cmd_vault_discuss(args: argparse.Namespace, settings, roam_dir: Path, _out) -> int:
    """``vault discuss``: run ``@discuss`` questions now; results go to the review queue."""
    from engineering_hub.director.queue import ReviewQueue
    from engineering_hub.vault import discuss
    from engineering_hub.vault.cloud_view import labels_on, refresh_labels

    backend_factory, model_label, err = _vault_backend(args, settings)
    if err:
        return err
    if labels_on(settings) and not args.dry_run:
        ok, what = refresh_labels(settings, roam_dir)
        _out(f"Labels: {what}")
    local_factory, local_label = discuss.local_model(settings)
    result = discuss.run_discuss(
        roam_dir,
        state_dir=settings.journaler_state_dir,
        personas=discuss.load_discussion_personas(settings.journaler_personas_dir),
        backend_factory=backend_factory,
        local_factory=local_factory,
        model_label=model_label,
        local_label=local_label,
        limit=args.limit,
        redo=args.redo,
        dry_run=args.dry_run,
        max_context_tokens=args.max_context_tokens,
        response_tokens=args.response_tokens,
        depth=args.depth,
        panel=args.panel,
        out=_out,
    )
    queue = ReviewQueue.for_state_dir(settings.journaler_state_dir)
    for item in result.items:
        queued = queue.add(item)
        short = queued.id[:8]
        _out(f"Queued {short}: read it with `engineering-hub director show {short}`")
    return 1 if result.failed else 0


def _cmd_vault_suggest(args: argparse.Namespace, settings, roam_dir: Path, _out) -> int:
    """``vault suggest``: what agent coworkers would add to a hub note (into the queue)."""
    from engineering_hub.director.queue import ReviewQueue
    from engineering_hub.vault import discuss, hub_suggest
    from engineering_hub.vault.cloud_view import labels_on, refresh_labels

    backend_factory, model_label, err = _vault_backend(args, settings)
    if err:
        return err
    if labels_on(settings) and not args.dry_run:
        ok, what = refresh_labels(settings, roam_dir)
        _out(f"Labels: {what}")
    result = hub_suggest.run_suggest(
        roam_dir,
        state_dir=settings.journaler_state_dir,
        out_dir=settings.output_dir / "hub-suggestions",
        personas=discuss.load_discussion_personas(settings.journaler_personas_dir),
        backend_factory=backend_factory,
        model_label=model_label,
        hub=args.hub or "",
        limit=args.limit,
        days=args.days,
        dry_run=args.dry_run,
        max_context_tokens=args.max_context_tokens,
        response_tokens=args.response_tokens,
        out=_out,
    )
    queue = ReviewQueue.for_state_dir(settings.journaler_state_dir)
    for item in result.items:
        queued = queue.add(item)
        short = queued.id[:8]
        _out(f"Queued {short}: {queued.title} (`engineering-hub director show {short}`)")
    return 1 if result.failed else 0


def _cmd_vault_links(args: argparse.Namespace, settings, roam_dir: Path, _out) -> int:
    """``vault links suggest|accepted`` (writes review files only, never edits notes)."""
    from engineering_hub.vault.commands import run_link_suggest, run_links_accepted

    links_sub = getattr(args, "links_command", None)
    if links_sub == "accepted":
        return run_links_accepted(roam_dir, Path(args.review_file), out=_out)
    if links_sub == "suggest":
        use_model = not args.no_llm
        backend_factory, model_label, err = _vault_backend(args, settings, use=use_model)
        if err:
            return err

        out_dir = (
            Path(args.out_dir).expanduser()
            if args.out_dir
            else settings.output_dir / "link-suggestions"
        )
        kinds = args.kind or ["journal"]
        return run_link_suggest(
            roam_dir,
            out_dir=out_dir,
            backend_factory=backend_factory,
            note_queries=args.note,
            kinds=None if "all" in kinds else kinds,
            since=args.since,
            until=args.until,
            limit=args.limit,
            include_linked=args.include_linked,
            redo=args.redo,
            include_journal_targets=args.journal_targets,
            n_candidates=args.candidates,
            max_links=args.max_links,
            min_words=args.min_words,
            use_model=use_model,
            prompts_dir=settings.prompts_dir,
            max_context_tokens=args.max_context_tokens,
            response_tokens=args.response_tokens,
            dry_run=args.dry_run,
            prompt_out=Path(args.prompt_out) if args.prompt_out else None,
            model_label=model_label,
            out=_out,
        )
    console.print("[yellow]Usage:[/yellow] engineering-hub vault links {suggest|accepted}")
    return 1


def _cmd_vault_postmortem(args: argparse.Namespace, settings, roam_dir: Path, _out) -> int:
    """``vault postmortem new|list|due|draft|patterns`` (never edits existing notes)."""
    from engineering_hub.vault.commands import (
        run_postmortem_draft,
        run_postmortem_list,
        run_postmortem_new,
        run_postmortem_patterns,
    )

    pm_sub = getattr(args, "postmortem_command", None)
    if pm_sub == "new":
        return run_postmortem_new(
            roam_dir,
            args.title,
            kind=args.kind,
            event_date=args.date,
            org=args.org or "",
            keywords=args.keyword,
            link_queries=args.link,
            out_dir=Path(args.dir).expanduser() if args.dir else None,
            quick=args.quick,
            print_only=args.print_only,
            out=_out,
        )
    if pm_sub == "list":
        return run_postmortem_list(roam_dir, out=_out)
    if pm_sub == "due":
        return run_postmortem_list(
            roam_dir, pending_only=True, outcome_after_days=args.outcome_after_days, out=_out
        )
    if pm_sub in ("draft", "patterns"):
        backend_factory, model_label, err = _vault_backend(args, settings, use=True)
        if err:
            return err

        common = dict(
            backend_factory=backend_factory,
            prompts_dir=settings.prompts_dir,
            max_context_tokens=args.max_context_tokens,
            response_tokens=args.response_tokens,
            dry_run=args.dry_run,
            prompt_out=Path(args.prompt_out) if args.prompt_out else None,
            model_label=model_label,
            out=_out,
        )
        if pm_sub == "draft":
            out_dir = (
                Path(args.out_dir).expanduser()
                if args.out_dir
                else settings.output_dir / "postmortem-drafts"
            )
            return run_postmortem_draft(
                roam_dir,
                args.title,
                kind=args.kind,
                event_date=args.date,
                start=args.start,
                end=args.end,
                terms=args.about or [],
                org=args.org or "",
                prep_queries=args.prep,
                out_dir=out_dir,
                **common,
            )
        out_dir = (
            Path(args.out_dir).expanduser()
            if args.out_dir
            else settings.output_dir / "postmortem-reviews"
        )
        return run_postmortem_patterns(
            roam_dir,
            out_dir=out_dir,
            kind=args.kind,
            since=args.since,
            limit=args.limit,
            **common,
        )
    console.print(
        "[yellow]Usage:[/yellow] engineering-hub vault postmortem {new|list|due|draft|patterns}"
    )
    return 1


def cmd_zettel(args: argparse.Namespace) -> int:
    """Mine daily journals for Zettelkasten note proposals."""
    setup_logging(args.verbose)
    settings = load_settings(args.config)
    sub = getattr(args, "zettel_command", None)
    if sub is None:
        console.print("[yellow]Usage:[/yellow] engineering-hub zettel {propose|apply|status}")
        return 1

    state_path = default_state_path(settings.workspace_dir)
    state = ZettelkastenState.load(state_path)

    if sub == "propose":
        memory_service = _zettel_memory_service(settings)
        code, msg = _propose_zettelkasten_notes(
            settings,
            memory_service=memory_service,
            lookback_days=args.days,
        )
        color = "green" if code == 0 else "red"
        for line in msg.splitlines():
            console.print(f"[{color}]{escape(line)}[/{color}]")
        if memory_service is not None and hasattr(memory_service, "db"):
            memory_service.db.close()
        return code

    if sub == "apply":
        batch = load_proposal_batch(Path(args.proposal_json))
        selected = set(args.proposal_id or []) or None
        created = apply_proposal_batch(
            batch,
            roam_dir=settings.org_journal_dir.parent,
            state=state,
            proposal_ids=selected,
        )
        state.save(state_path)
        if not created:
            console.print("[yellow]No proposal notes were applied.[/yellow]")
            return 1
        console.print(f"[bold green]Applied {len(created)} note(s):[/bold green]")
        for path in created:
            console.print(f"  [cyan]{path}[/cyan]")
        return 0

    if sub == "status":
        table = Table(title="Zettelkasten State")
        table.add_column("Field", style="cyan")
        table.add_column("Value", style="green")
        table.add_row("State file", str(state_path))
        table.add_row("Processed spans", str(len(state.processed_hashes)))
        table.add_row("Proposal batches", str(len(state.proposal_batches)))
        table.add_row("Proposal dir", str(settings.zettelkasten_resolved_proposal_dir))
        table.add_row("Markers", ", ".join(settings.zettelkasten_markers))
        console.print(table)
        return 0

    console.print("[yellow]Unknown zettel command.[/yellow]")
    return 1


def cmd_horn(args: argparse.Namespace) -> int:
    """Run horn iterator parametric sweeps and show configured defaults."""
    setup_logging(args.verbose)
    settings = load_settings(args.config)
    sub = getattr(args, "horn_command", None) or "defaults"

    if sub == "defaults":
        console.print(Markdown(horn_service.format_defaults_report(
            horn_service.get_defaults(settings)
        )))
        return 0

    if sub == "sweep":
        overrides: dict[str, float] = {}
        if getattr(args, "step_l", None) is not None:
            overrides["step_l_mm"] = args.step_l
        if getattr(args, "step_wh", None) is not None:
            overrides["step_wh_mm"] = args.step_wh
        if getattr(args, "flare_rate", None) is not None:
            overrides["flare_rate_per_m"] = args.flare_rate

        export_fmt = getattr(args, "export", None)
        if export_fmt:
            result = horn_service.run_sweep_and_export(
                settings=settings, overrides=overrides, fmt=export_fmt
            )
        else:
            result = horn_service.run_sweep(settings=settings, overrides=overrides)

        console.print(Markdown(horn_service.format_sweep_report(result)))
        export = result.get("export")
        if export:
            if export.get("success"):
                console.print(
                    f"[green]Exported {export['rows']} rows -> {export['path']}[/green]"
                )
            else:
                console.print(f"[yellow]Export failed: {export.get('error')}[/yellow]")
        return 0

    console.print("[yellow]Usage:[/yellow] engineering-hub horn {sweep|defaults}")
    return 1


def _parse_action_args(pairs: list[str], raw_json: str | None) -> dict:
    """``key=value`` pairs (and an optional JSON object) → action arguments.

    Values that parse as JSON (numbers, true/false, lists) are used as such;
    anything else is a string.  Repeating a key builds a list.
    """
    import json as _json

    out: dict = {}
    if raw_json:
        loaded = _json.loads(raw_json)
        if not isinstance(loaded, dict):
            raise ValueError("--json must be a JSON object")
        out.update(loaded)
    for pair in pairs:
        key, sep, value = pair.partition("=")
        if not sep or not key:
            raise ValueError(f"expected key=value, got {pair!r}")
        try:
            parsed = _json.loads(value)
        except ValueError:
            parsed = value
        if key in out:
            prev = out[key] if isinstance(out[key], list) else [out[key]]
            out[key] = prev + (parsed if isinstance(parsed, list) else [parsed])
        else:
            out[key] = parsed
    return out


def cmd_action(args: argparse.Namespace) -> int:
    """List or run Hub actions (the registry the director and chat use)."""
    from engineering_hub.director.actions import HubActions

    settings = _apply_cli_overrides(load_settings(args.config), args)
    hub = HubActions(settings)
    sub = getattr(args, "action_command", None) or "list"

    if sub == "list":
        for spec in hub.specs():
            props = spec.parameters.get("properties", {})
            required = set(spec.parameters.get("required", []))
            params = " ".join(
                (f"{name}=…" if name in required else f"[{name}=…]") for name in props
            )
            console.print(f"[bold]{spec.name}[/bold] [dim]({spec.risk})[/dim] {escape(params)}")
            console.print(f"    {escape(spec.description)}", highlight=False)
        return 0

    try:
        action_args = _parse_action_args(args.pairs or [], args.json)
    except ValueError as exc:
        console.print(f"[red]Error:[/red] {escape(str(exc))}")
        return 2

    spec = hub.get(args.name)
    if spec is not None and spec.risk != "read":
        _configure_director_gate(settings)
    result = hub.run(args.name, action_args)
    if not result.ok:
        console.print(f"[red]Error:[/red] {escape(result.text)}")
    elif result.format == "text":
        console.print(escape(result.text), highlight=False)
    else:
        _print_chat_markdown(console, result.text)
    if result.output_path:
        console.print(f"[dim]Saved to {escape(str(result.output_path))}[/dim]")
    return 0 if result.ok else 1


def cmd_director(args: argparse.Namespace) -> int:
    """Scheduled vault jobs and the review queue for agent changes."""
    from engineering_hub.director import commands as dcmd
    from engineering_hub.director.jobs import Director, DirectorState, load_job_specs
    from engineering_hub.director.queue import ReviewQueue

    settings = _apply_cli_overrides(load_settings(args.config), args)
    sub = getattr(args, "director_command", None) or "status"
    queue = ReviewQueue.for_state_dir(settings.journaler_state_dir)

    def _out(text: str) -> None:
        console.print(escape(text), highlight=False)

    if sub == "queue":
        return dcmd.run_queue_list(queue, history=args.history, out=_out)
    if sub == "show":
        return dcmd.run_show(queue, args.item, out=_out)
    if sub == "accept":
        return dcmd.run_accept(
            queue,
            args.items,
            all_items=args.all,
            reports_only=args.reports,
            force=args.force,
            out=_out,
        )
    if sub == "reject":
        return dcmd.run_reject(
            queue,
            args.items,
            all_items=args.all,
            reports_only=args.reports,
            reason=args.reason or "",
            out=_out,
        )

    try:
        specs = load_job_specs(settings.director_jobs)
    except ValueError as exc:
        console.print(f"[red]Error:[/red] {exc}")
        return 1

    roam_dir = (
        Path(args.roam_dir).expanduser()
        if getattr(args, "roam_dir", None)
        else settings.org_journal_dir.parent
    )
    backend_factory = None
    if sub in ("run", "start") and not getattr(args, "dry_run", False):
        needs_global = any(
            s.enabled and s.uses_llm and not s.options.get("model") for s in specs
        )
        if needs_global and _validate_llm_settings(settings) is None:
            from engineering_hub.agents.backends import create_backend

            def backend_factory():
                return create_backend(settings)

    director = Director(
        specs=specs,
        queue=queue,
        state=DirectorState(settings.journaler_state_dir / "director" / "state.json"),
        roam_dir=roam_dir,
        output_dir=settings.output_dir,
        state_dir=settings.journaler_state_dir,
        backend_factory=backend_factory,
        prompts_dir=settings.prompts_dir,
        model_label=settings.llm_provider,
        quiet_seconds=settings.director_quiet_seconds,
        profiles=_profile_registry(settings),
    )

    if sub == "status":
        return dcmd.run_status(director, out=_out)
    if sub == "run":
        return director.run(
            only=args.job or None, force=args.all_jobs, dry_run=args.dry_run, out=_out
        )
    if sub == "start":
        return dcmd.run_loop(director, tick_minutes=settings.director_tick_minutes, out=_out)

    console.print(
        "[yellow]Usage:[/yellow] engineering-hub director {status|run|start|queue|show|accept|reject}"
    )
    return 1


def main() -> int:
    """Main entry point."""
    parser = argparse.ArgumentParser(
        prog="engineering-hub",
        description="Agent-first workspace for acoustic engineering consulting",
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Enable verbose logging",
    )
    parser.add_argument(
        "-c", "--config",
        type=Path,
        help="Path to config file",
    )

    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # start command
    start_parser = subparsers.add_parser("start", help="Start the orchestrator")
    start_parser.add_argument(
        "--docker", action="store_true", default=None,
        help="Run agent tasks in Docker containers (overrides docker.enabled in config)",
    )
    start_parser.add_argument(
        "--no-docker", action="store_false", dest="docker",
        help="Force local execution even if docker.enabled is true",
    )
    start_parser.add_argument(
        "--llm-provider", dest="llm_provider_override",
        choices=["anthropic", "mlx", "ollama"],
        help="Override llm_provider from config",
    )

    # status command
    status_parser = subparsers.add_parser("status", help="Show status")

    # run-once command
    run_parser = subparsers.add_parser(
        "run-once",
        help="Process pending tasks once and exit",
    )
    run_parser.add_argument(
        "--docker", action="store_true", default=None,
        help="Run agent tasks in Docker containers",
    )
    run_parser.add_argument(
        "--no-docker", action="store_false", dest="docker",
        help="Force local execution",
    )
    run_parser.add_argument(
        "--llm-provider", dest="llm_provider_override",
        choices=["anthropic", "mlx", "ollama"],
        help="Override llm_provider from config",
    )

    # init command
    init_parser = subparsers.add_parser("init", help="Initialize workspace")
    init_parser.add_argument(
        "-w", "--workspace",
        type=str,
        default="~/org-roam/engineering-hub",
        help="Workspace directory",
    )
    init_parser.add_argument(
        "-f", "--force",
        action="store_true",
        help="Overwrite existing files",
    )

    # mcp-server command
    mcp_parser = subparsers.add_parser("mcp-server", help="Start local MCP memory server")
    mcp_parser.add_argument(
        "--transport", "-t",
        choices=["stdio", "http"],
        default="stdio",
        help="MCP transport: stdio (default, for Claude Desktop/Cursor) or http (network)",
    )
    mcp_parser.add_argument("--host", default="127.0.0.1", help="Bind address (http only)")
    mcp_parser.add_argument("--port", type=int, default=8000, help="Port number (http only)")

    # weekly-review command
    weekly_parser = subparsers.add_parser(
        "weekly-review",
        help="Run the weekly reviewer agent and produce a synthesis report",
    )
    weekly_parser.add_argument(
        "--days",
        type=int,
        default=7,
        metavar="N",
        help="Number of days to look back (default: 7)",
    )
    weekly_parser.add_argument(
        "--focus",
        type=str,
        default=None,
        metavar="TEXT",
        help="Optional focus area to weight the analysis toward",
    )
    weekly_parser.add_argument(
        "--output",
        type=str,
        default=None,
        metavar="PATH",
        help="Override output file path (default: outputs/reviews/weekly-YYYY-WNN.md)",
    )

    # capture command
    capture_parser = subparsers.add_parser(
        "capture", help="Hub capture template management (org-roam integration)"
    )
    capture_sub = capture_parser.add_subparsers(dest="capture_command")

    capture_sub.add_parser("list", help="List all hub and Emacs capture templates")

    capture_apply_p = capture_sub.add_parser(
        "apply", help="Apply a capture template (prompt for fields, create org node)"
    )
    capture_apply_p.add_argument("template_name", help="Template name (e.g. 'contracting-hours')")
    capture_apply_p.add_argument(
        "field_values", nargs="*", metavar="field=value",
        help="Pre-fill fields (e.g. client=Acme hours=3)",
    )

    capture_sub.add_parser("create", help="Interactive wizard to create a new capture template")

    capture_sub.add_parser(
        "import", help="Import capture templates from Emacs config.el"
    )

    capture_export_p = capture_sub.add_parser(
        "export-elisp", help="Generate Emacs Lisp from hub capture templates"
    )
    capture_export_p.add_argument(
        "-o", "--output", type=str, default=None,
        help="Write elisp to file instead of stdout",
    )

    capture_sub.add_parser(
        "sync", help="Round-trip: import from Emacs, merge with hub YAML, export elisp"
    )

    # template command
    template_parser = subparsers.add_parser(
        "template", help="Report template analysis and drafting"
    )
    template_sub = template_parser.add_subparsers(dest="template_command")

    analyze_p = template_sub.add_parser(
        "analyze",
        help="Analyze a directory of .docx files and produce a report skeleton",
    )
    analyze_p.add_argument(
        "docx_dir",
        help="Directory containing .docx report files to analyze",
    )
    analyze_p.add_argument(
        "--name",
        default="Report",
        metavar="NAME",
        help="Name for the template (default: Report)",
    )

    template_sub.add_parser("list", help="List available report template skeletons")

    draft_p = template_sub.add_parser(
        "draft",
        help="Draft a report using a template skeleton and org-roam project note",
    )
    draft_p.add_argument(
        "skeleton",
        help="Template skeleton name (as shown by 'template list')",
    )
    draft_p.add_argument(
        "--project-note",
        required=True,
        metavar="ORG_FILE",
        help="Path to an org-roam note with project context",
    )
    draft_p.add_argument(
        "--output",
        type=str,
        default=None,
        metavar="PATH",
        help="Output file path (.docx for assembled report, .md for markdown only)",
    )

    # journaler command
    journaler_parser = subparsers.add_parser(
        "journaler", help="Journaler ambient listener daemon"
    )
    journaler_parser.add_argument(
        "--profile",
        dest="journaler_profile",
        default=None,
        metavar="NAME",
        help="Use named journaler.models profile (overrides journaler.model_profile)",
    )
    journaler_parser.add_argument(
        "--model",
        dest="journaler_model",
        default=None,
        metavar="ID_OR_PATH",
        help="Hugging Face model id or local path (highest precedence)",
    )
    journaler_sub = journaler_parser.add_subparsers(dest="journaler_command")
    journaler_sub.add_parser("start", help="Start the Journaler daemon")
    journaler_sub.add_parser("chat", help="Interactive chat with the Journaler model")
    journaler_sub.add_parser(
        "tui", help="Full-screen Textual TUI with sidebar navigation and command menus"
    )

    briefing_p = journaler_sub.add_parser("briefing", help="Generate or view a briefing")
    briefing_p.add_argument(
        "--latest", action="store_true", help="View the latest briefing instead of generating"
    )
    briefing_p.add_argument(
        "--discussion",
        action="store_true",
        help="Generate a Topics Discussion Briefing (multi-persona roundtable) instead of the standard briefing",
    )
    briefing_p.add_argument(
        "--latest-discussion",
        action="store_true",
        help="View the latest discussion briefing instead of generating",
    )
    briefing_p.add_argument(
        "--coordination-scan",
        action="store_true",
        help="Run the Coordination Analyst against recent journal context",
    )

    journaler_sub.add_parser(
        "summarize", help="Generate today's daily summary and archive conversation history"
    )
    journaler_sub.add_parser("status", help="Show Journaler status")
    journaler_sub.add_parser("scan", help="Run a single org-roam scan")
    journaler_sub.add_parser(
        "download", help="Pre-download the Journaler model to local HF cache"
    )

    clear_p = journaler_sub.add_parser(
        "clear", help="Clear conversation history (soft by default)"
    )
    clear_p.add_argument(
        "--hard",
        action="store_true",
        help="Full reset: clear conversation and wipe scan state",
    )
    clear_p.add_argument(
        "--summarize",
        action="store_true",
        help="Compress history into a summary before clearing (requires model load)",
    )

    export_p = journaler_sub.add_parser(
        "export",
        help="Export chat transcript from conversation.jsonl to org (-o, --note, or --new-node)",
    )
    export_p.add_argument(
        "--jsonl",
        type=str,
        default=None,
        metavar="PATH",
        help="Transcript JSONL (default: workspace .journaler/conversation.jsonl)",
    )
    export_p.add_argument(
        "--format",
        dest="export_format",
        choices=["raw"],
        default="raw",
        help="Export format (default: raw per-turn org)",
    )
    export_p.add_argument(
        "--summarize",
        action="store_true",
        help="Use MLX to emit * Summary and * Open TODOs org sections (loads model)",
    )
    export_p.add_argument(
        "-o",
        "--output",
        type=str,
        default=None,
        metavar="PATH",
        help="Write export body to this file",
    )
    export_p.add_argument(
        "--note",
        type=str,
        default=None,
        metavar="PATH",
        help="Append export under --heading in this existing .org file",
    )
    export_p.add_argument(
        "--heading",
        type=str,
        default="Journaler export",
        metavar="TEXT",
        help="Org heading for --note append (default: Journaler export)",
    )
    export_p.add_argument(
        "--find-title",
        dest="find_title",
        type=str,
        default=None,
        metavar="FRAGMENT",
        help="Resolve single org-roam note by #+title substring (cf. org_journal_dir parent)",
    )
    export_p.add_argument(
        "--new-node",
        dest="new_node",
        type=str,
        default=None,
        metavar="TITLE",
        help="Create a new org-roam node with this #+title and export as body",
    )

    # journaler pipeline subcommand
    pipeline_p = journaler_sub.add_parser(
        "pipeline",
        help="Multi-stage report section drafting pipeline",
    )
    pipeline_sub = pipeline_p.add_subparsers(dest="pipeline_command")
    draft_section_p = pipeline_sub.add_parser(
        "draft-section",
        help=(
            "Gather pre-processed data files and run the full drafting pipeline: "
            "technical-writer → standards-checker → technical-reviewer → latex-writer"
        ),
    )
    draft_section_p.add_argument(
        "--section",
        required=True,
        metavar="SECTION",
        help='Report section label (e.g. "6.0 Noise Impacts")',
    )
    draft_section_p.add_argument(
        "--project",
        dest="pipeline_project_id",
        default=None,
        metavar="ID",
        help="Django project ID for staging directory lookup",
    )
    draft_section_p.add_argument(
        "--backend",
        dest="pipeline_backend",
        default="auto",
        choices=["auto", "mlx", "claude"],
        help="Agent backend to use for all stages (default: auto)",
    )
    draft_section_p.add_argument(
        "--loop-limit",
        dest="pipeline_loop_limit",
        type=int,
        default=None,
        metavar="N",
        help="Override max retries for the standards-checker loop-back (default: 2)",
    )

    # docker command
    docker_parser = subparsers.add_parser(
        "docker", help="Docker container management for agent tasks"
    )
    docker_sub = docker_parser.add_subparsers(dest="docker_command")
    docker_sub.add_parser("build", help="Build the task runner Docker image")
    docker_sub.add_parser("status", help="Show Docker image and container status")
    docker_sub.add_parser("prune", help="Remove stopped task containers")

    # load command
    load_parser = subparsers.add_parser(
        "load",
        help="Load a file or directory into the persistent memory store",
    )
    load_parser.add_argument(
        "path",
        help="File or directory to load",
    )
    load_parser.add_argument(
        "-r", "--recursive",
        action="store_true",
        help="Recurse into subdirectories (directory mode only)",
    )
    load_parser.add_argument(
        "--project",
        type=int,
        default=None,
        metavar="PROJECT_ID",
        help="Associate loaded content with a Django project ID",
    )
    load_parser.add_argument(
        "--tag",
        action="append",
        metavar="TAG",
        help="Extra tag to attach (can be used multiple times)",
    )

    # horn command
    horn_parser = subparsers.add_parser(
        "horn",
        help="Parametric exponential-horn sweeps with LVT constraint validation",
    )
    horn_sub = horn_parser.add_subparsers(dest="horn_command")
    horn_sub.add_parser("defaults", help="Show configured LVT constraints and sweep bounds")
    horn_sweep_p = horn_sub.add_parser("sweep", help="Run the parametric horn sweep")
    horn_sweep_p.add_argument("--export", choices=["csv", "org"], default=None,
                              help="Export all rows to the horn_iterator output dir")
    horn_sweep_p.add_argument("--step-l", dest="step_l", type=float, default=None,
                              help="Override exponential-length step (mm)")
    horn_sweep_p.add_argument("--step-wh", dest="step_wh", type=float, default=None,
                              help="Override mouth width/height step (mm)")
    horn_sweep_p.add_argument("--flare-rate", dest="flare_rate", type=float, default=None,
                              help="Override flare rate m (/m)")

    # zettel command
    zettel_parser = subparsers.add_parser(
        "zettel",
        help="Mine org-roam journals for reviewable Zettelkasten note proposals",
    )
    zettel_sub = zettel_parser.add_subparsers(dest="zettel_command")

    zettel_propose = zettel_sub.add_parser(
        "propose",
        help="Create a proposal buffer from marked daily-journal entries",
    )
    zettel_propose.add_argument(
        "--days",
        type=int,
        default=None,
        help="Override zettelkasten.journal_lookback_days",
    )

    zettel_apply = zettel_sub.add_parser(
        "apply",
        help="Apply approved proposals into the org-roam directory",
    )
    zettel_apply.add_argument("proposal_json", help="Proposal batch JSON file")
    zettel_apply.add_argument(
        "--proposal-id",
        action="append",
        default=None,
        help="Apply only this proposal id (can be used multiple times)",
    )

    zettel_sub.add_parser("status", help="Show Zettelkasten proposal state")

    # vault command
    vault_parser = subparsers.add_parser(
        "vault",
        help="Org-roam vault health, note review, post-mortems and link suggestions (never edits notes)",
    )
    vault_sub = vault_parser.add_subparsers(dest="vault_command")

    vault_health = vault_sub.add_parser(
        "health", help="Report link graph health: orphans, hubs, dead links, unlinked mentions"
    )
    vault_health.add_argument(
        "--roam-dir", default=None, help="Org-roam root (default: parent of org_journal_dir)"
    )
    vault_health.add_argument("--json", default=None, help="Also write the metrics as JSON here")
    vault_health.add_argument(
        "--save",
        action="store_true",
        help="Save a dated snapshot under the journaler state dir (vault_health/)",
    )
    vault_health.add_argument("--top", type=int, default=10, help="Rows per list (default 10)")

    vault_review = vault_sub.add_parser(
        "review",
        help="Ask the LLM to review one note and write suggestions to a review file",
    )
    vault_review.add_argument("note", help="Note path, ID, title or alias")
    vault_review.add_argument("--heading", default=None, help="Review only this heading's section")
    vault_review.add_argument(
        "--part", type=int, default=1, help="Which part of a note too large for one pass"
    )
    vault_review.add_argument(
        "--all-parts", action="store_true", help="Review every part, one model call each"
    )
    vault_review.add_argument(
        "--max-context-tokens",
        type=int,
        default=12_000,
        help="Input budget per model call (default 12000)",
    )
    vault_review.add_argument(
        "--response-tokens", type=int, default=2_000, help="Max tokens for the model's answer"
    )
    vault_review.add_argument(
        "--dry-run", action="store_true", help="Build the context and report its size; no model call"
    )
    vault_review.add_argument(
        "--prompt-out", default=None, help="With --dry-run, write the full prompt to this file"
    )
    vault_review.add_argument(
        "--out-dir", default=None, help="Where review files go (default: outputs/note-reviews)"
    )
    vault_review.add_argument(
        "--roam-dir", default=None, help="Org-roam root (default: parent of org_journal_dir)"
    )
    vault_review.add_argument(
        "--llm-provider",
        dest="llm_provider_override",
        choices=["anthropic", "mlx", "ollama"],
        help="Override llm_provider from config",
    )

    vault_pm = vault_sub.add_parser(
        "postmortem",
        help="Post-mortems of interviews, reports and milestones, and patterns across them",
    )
    pm_sub = vault_pm.add_subparsers(dest="postmortem_command")
    _pm_kinds = ["interview", "presentation", "report", "milestone", "project", "other"]

    def _pm_common(p: argparse.ArgumentParser, *, llm: bool) -> None:
        p.add_argument(
            "--roam-dir", default=None, help="Org-roam root (default: parent of org_journal_dir)"
        )
        if not llm:
            return
        p.add_argument(
            "--model",
            default=None,
            help="Model profile from llm_profiles (e.g. deepseek-cloud); default: llm_provider",
        )
        p.add_argument(
            "--max-context-tokens",
            type=int,
            default=12_000,
            help="Input budget for the model call (default 12000)",
        )
        p.add_argument(
            "--response-tokens",
            type=int,
            default=4_000,
            help="Max tokens for the model's answer (default 4000, room for thinking models)",
        )
        p.add_argument(
            "--dry-run", action="store_true", help="Build the context and report its size; no model call"
        )
        p.add_argument(
            "--prompt-out", default=None, help="With --dry-run, write the full prompt to this file"
        )
        p.add_argument("--out-dir", default=None, help="Where output files go")
        p.add_argument(
            "--llm-provider",
            dest="llm_provider_override",
            choices=["anthropic", "mlx", "ollama"],
            help="Override llm_provider from config",
        )

    pm_new = pm_sub.add_parser("new", help="Create a post-mortem note from the template")
    pm_new.add_argument("title", help='Event title, e.g. "Sesame call with Jesse"')
    pm_new.add_argument("--kind", choices=_pm_kinds, default="interview")
    pm_new.add_argument("--date", default=None, help="Event date YYYY-MM-DD (default today)")
    pm_new.add_argument("--org", default=None, help="Company, client or team")
    pm_new.add_argument(
        "--keyword", action="append", help="Word that finds related journal lines (repeatable)"
    )
    pm_new.add_argument(
        "--link", action="append", help="Note to list under Sources (path, ID, title; repeatable)"
    )
    pm_new.add_argument(
        "--quick", action="store_true", help="Short template: what happened, well, improve, impressions, outcome, next time"
    )
    pm_new.add_argument("--dir", default=None, help="Folder for the note (default <roam>/postmortems)")
    pm_new.add_argument(
        "--print", dest="print_only", action="store_true", help="Print the note instead of writing it"
    )
    _pm_common(pm_new, llm=False)

    pm_list = pm_sub.add_parser("list", help="List post-mortem notes")
    _pm_common(pm_list, llm=False)

    pm_due = pm_sub.add_parser(
        "due", help="Post-mortems not written up yet or with a pending outcome (exit 3 if any)"
    )
    pm_due.add_argument(
        "--outcome-after-days",
        type=int,
        default=14,
        help="Flag a pending outcome this many days after the event (default 14)",
    )
    _pm_common(pm_due, llm=False)

    pm_draft = pm_sub.add_parser(
        "draft", help="Ask the LLM to draft a post-mortem from journal entries around an event"
    )
    pm_draft.add_argument("title", help="Event title")
    pm_draft.add_argument("--date", required=True, help="Event date YYYY-MM-DD")
    pm_draft.add_argument("--kind", choices=_pm_kinds, default="interview")
    pm_draft.add_argument("--org", default=None, help="Company, client or team")
    pm_draft.add_argument(
        "--about", action="append", help="Word that marks relevant journal lines (repeatable)"
    )
    pm_draft.add_argument("--from", dest="start", default=None, help="Window start (default date - 14d)")
    pm_draft.add_argument("--to", dest="end", default=None, help="Window end (default date + 14d)")
    pm_draft.add_argument(
        "--prep", action="append", help="Prep note whose heading word counts show prep effort"
    )
    _pm_common(pm_draft, llm=True)

    pm_pat = pm_sub.add_parser(
        "patterns", help="Ask the LLM for patterns across post-mortems; writes a report"
    )
    pm_pat.add_argument("--kind", choices=_pm_kinds, default=None, help="Only this kind of event")
    pm_pat.add_argument("--since", default=None, help="Only events on or after YYYY-MM-DD")
    pm_pat.add_argument(
        "--limit", type=int, default=12, help="Most recent events to include (default 12)"
    )
    _pm_common(pm_pat, llm=True)

    vault_links = vault_sub.add_parser(
        "links",
        help="Propose org-roam links for unlinked notes into a review file (never edits notes)",
    )
    links_sub = vault_links.add_subparsers(dest="links_command")
    links_suggest = links_sub.add_parser(
        "suggest",
        help="Find candidate notes by keywords, let the LLM pick, write a review file",
    )
    links_suggest.add_argument(
        "--note", action="append", help="Only this note (path, ID, title; repeatable)"
    )
    links_suggest.add_argument(
        "--kind",
        action="append",
        choices=["journal", "project", "reference", "root", "other", "all"],
        help="Which notes to suggest links for (repeatable; default journal)",
    )
    links_suggest.add_argument("--since", default=None, help="Only notes dated on or after YYYY-MM-DD")
    links_suggest.add_argument("--until", default=None, help="Only notes dated on or before YYYY-MM-DD")
    links_suggest.add_argument(
        "--limit", type=int, default=10, help="Notes per run, newest first (default 10; 0 = all)"
    )
    links_suggest.add_argument(
        "--include-linked",
        action="store_true",
        help="Also notes that already have links (default: only notes with none)",
    )
    links_suggest.add_argument(
        "--redo", action="store_true", help="Include notes that an earlier run already covered"
    )
    links_suggest.add_argument(
        "--journal-targets",
        action="store_true",
        help="Allow links to journal notes too (default: project, reference and other notes)",
    )
    links_suggest.add_argument(
        "--candidates", type=int, default=12, help="Candidates per note sent to the model (default 12)"
    )
    links_suggest.add_argument(
        "--max-links", type=int, default=5, help="Most links proposed per note (default 5)"
    )
    links_suggest.add_argument(
        "--min-words", type=int, default=15, help="Skip notes shorter than this (default 15)"
    )
    links_suggest.add_argument(
        "--no-llm",
        action="store_true",
        help="Skip the model; propose the strongest keyword candidates",
    )
    links_suggest.add_argument(
        "--max-context-tokens",
        type=int,
        default=8_000,
        help="Input budget per model call (default 8000)",
    )
    links_suggest.add_argument(
        "--response-tokens",
        type=int,
        default=4_000,
        help="Max tokens for each answer (default 4000, room for thinking models)",
    )
    links_suggest.add_argument(
        "--dry-run", action="store_true", help="Show candidates and context sizes; no model call"
    )
    links_suggest.add_argument(
        "--prompt-out", default=None, help="With --dry-run, write each prompt to this file"
    )
    links_suggest.add_argument(
        "--out-dir", default=None, help="Where review files go (default: outputs/link-suggestions)"
    )
    links_suggest.add_argument(
        "--roam-dir", default=None, help="Org-roam root (default: parent of org_journal_dir)"
    )
    links_suggest.add_argument(
        "--llm-provider",
        dest="llm_provider_override",
        choices=["anthropic", "mlx", "ollama"],
        help="Override llm_provider from config",
    )
    links_accepted = links_sub.add_parser(
        "accepted", help="Print the links you ticked in a review file, grouped by note"
    )
    links_accepted.add_argument("review_file", help="A link-suggestions .org file")
    links_accepted.add_argument(
        "--roam-dir", default=None, help="Org-roam root (default: parent of org_journal_dir)"
    )

    vault_lib = vault_sub.add_parser(
        "librarian",
        help="Brief your newest journal topics with back-references from older notes (never edits notes)",
    )
    vault_lib.add_argument(
        "--topic",
        action="append",
        help="Brief this topic instead of reading the journal (repeatable)",
    )
    vault_lib.add_argument(
        "--days", type=int, default=2, help="Journal days to read, ending today (default 2)"
    )
    vault_lib.add_argument("--since", default=None, help="First journal day, YYYY-MM-DD (overrides --days)")
    vault_lib.add_argument("--until", default=None, help="Last journal day, YYYY-MM-DD (default today)")
    vault_lib.add_argument(
        "--limit", type=int, default=5, help="Topics per run, newest first (default 5; 0 = all)"
    )
    vault_lib.add_argument(
        "--redo", action="store_true", help="Brief topics again even if unchanged since their last brief"
    )
    vault_lib.add_argument(
        "--passages", type=int, default=8, help="Most past passages per topic (default 8)"
    )
    vault_lib.add_argument(
        "--min-score",
        type=float,
        default=8.0,
        help="Lowest match score kept (default 8; lower finds more, weaker matches)",
    )
    vault_lib.add_argument(
        "--no-llm", action="store_true", help="Skip the model; list matched passages and flagged lines"
    )
    vault_lib.add_argument(
        "--max-context-tokens", type=int, default=8_000, help="Input budget per model call (default 8000)"
    )
    vault_lib.add_argument(
        "--response-tokens",
        type=int,
        default=4_000,
        help="Max tokens for each answer (default 4000, room for thinking models)",
    )
    vault_lib.add_argument(
        "--dry-run", action="store_true", help="Show topics, matches and context sizes; no model call"
    )
    vault_lib.add_argument(
        "--prompt-out", default=None, help="With --dry-run, write each prompt to this file"
    )
    vault_lib.add_argument(
        "--out-dir", default=None, help="Where briefs go (default: outputs/librarian)"
    )
    vault_lib.add_argument(
        "--no-digest",
        action="store_true",
        help="Don't add today's digest to the Journaler's chat context",
    )
    vault_lib.add_argument(
        "--roam-dir", default=None, help="Org-roam root (default: parent of org_journal_dir)"
    )
    vault_lib.add_argument(
        "--llm-provider",
        dest="llm_provider_override",
        choices=["anthropic", "mlx", "ollama"],
        help="Override llm_provider from config",
    )

    _model_help = "Model profile from llm_profiles (e.g. deepseek-cloud); default: llm_provider"
    vault_discuss = vault_sub.add_parser(
        "discuss",
        help="Run `@discuss <topic>: <question>` lines and your replies (into the review queue)",
    )
    vault_discuss.add_argument(
        "--roam-dir", default=None, help="Org-roam root (default: parent of org_journal_dir)"
    )
    vault_discuss.add_argument(
        "--limit", type=int, default=2, help="Rounds to run at most (default 2)"
    )
    vault_discuss.add_argument(
        "--redo", action="store_true", help="Also run questions whose discussion you rejected"
    )
    vault_discuss.add_argument(
        "--dry-run", action="store_true", help="List what would run and where; no model call"
    )
    vault_discuss.add_argument("--max-context-tokens", type=int, default=8_000)
    vault_discuss.add_argument("--response-tokens", type=int, default=4_000)
    vault_discuss.add_argument(
        "--depth", choices=["short", "standard", "deep"], default="standard",
        help="How much each person writes (a question can set its own: `@discuss X (deep): ...`)",
    )
    vault_discuss.add_argument(
        "--panel", action="store_true",
        help="Bring in everyone from the start (for one question: `@discuss X (panel): ...`)",
    )

    vault_suggest = vault_sub.add_parser(
        "suggest",
        help="What agent coworkers would add to your hub notes (into the review queue)",
    )
    vault_suggest.add_argument(
        "--roam-dir", default=None, help="Org-roam root (default: parent of org_journal_dir)"
    )
    vault_suggest.add_argument(
        "--hub", default=None, help="Only this hub: a journal name or title from Topic hubs"
    )
    vault_suggest.add_argument(
        "--limit", type=int, default=1, help="Hubs to look at, most news first (default 1)"
    )
    vault_suggest.add_argument(
        "--days", type=int, default=90, help="How far back to read the journal (default 90)"
    )
    vault_suggest.add_argument(
        "--dry-run", action="store_true", help="List the hubs with news; no model call"
    )
    vault_suggest.add_argument("--max-context-tokens", type=int, default=12_000)
    vault_suggest.add_argument("--response-tokens", type=int, default=4_000)

    for _p in (vault_review, links_suggest, vault_lib, vault_discuss, vault_suggest):
        _p.add_argument("--model", default=None, help=_model_help)

    vault_qualify = vault_sub.add_parser(
        "qualify", help="Test local models on your own tasks, graded by a stronger model"
    )
    qualify_sub = vault_qualify.add_subparsers(dest="qualify_command")
    q_cases = qualify_sub.add_parser("cases", help="Freeze about ten tasks from your notes")
    q_cases.add_argument("--force", action="store_true", help="Replace the cases you have")
    q_cases.add_argument("--max-context-tokens", type=int, default=12_000)
    q_run = qualify_sub.add_parser("run", help="Give the cases and a quiz to one or more models")
    q_run.add_argument(
        "--models", required=True,
        help="Comma-separated: profile names, or model IDs on the local server "
        "(org/name, or org/name@http://127.0.0.1:PORT/v1 for another port)",
    )
    q_run.add_argument("--repeat", type=int, default=1, help="Rounds per case (default 1)")
    q_run.add_argument("--prompts", default=None, help="Try the prompts.json a review wrote")
    q_run.add_argument("--no-quiz", action="store_true", help="Leave out the known-answer quiz")
    q_review = qualify_sub.add_parser("review", help="Have a stronger model grade a run (paid)")
    q_review.add_argument("--model", default=None, help=_model_help)
    q_review.add_argument("--yes", action="store_true", help="Send it; without this, only estimate")
    q_review.add_argument(
        "--all-rounds", action="store_true", help="Grade every round, not only the first"
    )
    q_review.add_argument("--price-in", type=float, default=0.0, help="$ per million tokens in")
    q_review.add_argument("--price-out", type=float, default=0.0, help="$ per million tokens out")
    q_agree = qualify_sub.add_parser("agree", help="Compare the review with your own grades")
    for _p in (q_review, q_agree):
        _p.add_argument("--run", default=None, help="Run folder (default: the latest)")
    for _p in (q_cases, q_run, q_review, q_agree):
        _p.add_argument("--roam-dir", default=None, help="Org-roam root")

    vault_eval = vault_sub.add_parser(
        "eval",
        help="Review the same notes with several model profiles, side by side (blind A/B)",
    )
    vault_eval.add_argument(
        "--note", action="append", required=True, help="Note path, ID, title or alias (repeatable)"
    )
    vault_eval.add_argument(
        "--models",
        required=True,
        help="Comma-separated profile names from llm_profiles, e.g. qwen-local,deepseek-cloud",
    )
    vault_eval.add_argument(
        "--max-context-tokens",
        type=int,
        default=12_000,
        help="Input budget, the same for every model (default 12000)",
    )
    vault_eval.add_argument(
        "--response-tokens", type=int, default=4_000, help="Max tokens for each answer"
    )
    vault_eval.add_argument("--seed", type=int, default=None, help="Fix the A/B shuffle")
    vault_eval.add_argument(
        "--out-dir", default=None, help="Where eval files go (default: outputs/model-evals)"
    )
    vault_eval.add_argument(
        "--roam-dir", default=None, help="Org-roam root (default: parent of org_journal_dir)"
    )

    vault_usage = vault_sub.add_parser(
        "usage", help="This month's model calls, tokens and estimated cost per profile"
    )
    vault_usage.add_argument(
        "--roam-dir", default=None, help=argparse.SUPPRESS
    )

    vault_export = vault_sub.add_parser(
        "export-index",
        help="Write INDEX.md: a grep-able table of every node (ID, title, path, tags, aliases)",
    )
    vault_export.add_argument(
        "--roam-dir", default=None, help="Org-roam root (default: parent of org_journal_dir)"
    )
    vault_export.add_argument(
        "--out", default=None, help="Output file (default: <roam-dir>/INDEX.md; '-' for stdout)"
    )
    vault_export.add_argument(
        "--check",
        action="store_true",
        help="Write nothing; exit 1 if the existing file is out of date (for CI)",
    )

    vault_db = vault_sub.add_parser(
        "db",
        help="Sync the vault.db search cache (incremental) and show what it holds",
    )
    vault_db.add_argument(
        "--roam-dir", default=None, help="Org-roam root (default: parent of org_journal_dir)"
    )
    vault_db.add_argument(
        "--db", default=None, help="Cache file (default: <workspace>/.journaler/vault.db)"
    )
    vault_db.add_argument(
        "--rebuild", action="store_true", help="Drop the cache and rebuild it from the notes"
    )

    vault_check = vault_sub.add_parser(
        "check",
        help="Check changes since a git base against the vault's editing rules (CI)",
    )
    vault_check.add_argument(
        "--roam-dir", default=None, help="Org-roam root (default: parent of org_journal_dir)"
    )
    vault_check.add_argument(
        "--base", default=None, help="Base ref (default: the PR base in Actions, else origin/main)"
    )
    vault_check.add_argument(
        "--all", action="store_true", help="Report standing problems in the whole vault"
    )
    vault_check.add_argument("--strict", action="store_true", help="With --all, fail on errors")
    vault_check.add_argument("--json", action="store_true", help="JSON output")
    vault_check.add_argument(
        "--github", action="store_true", help="GitHub Actions annotations (default in Actions)"
    )

    vault_embed = vault_sub.add_parser(
        "embed",
        help="Embed vault passages locally with Ollama for semantic search (only new ones)",
    )
    vault_embed.add_argument(
        "--roam-dir", default=None, help="Org-roam root (default: parent of org_journal_dir)"
    )
    vault_embed.add_argument(
        "--db", default=None, help="Cache file (default: <workspace>/.journaler/vault.db)"
    )
    vault_embed.add_argument(
        "--limit", type=int, default=None, help="Embed at most this many (newest first)"
    )

    vault_label = vault_sub.add_parser(
        "label",
        help="Label passages cloud/private with a model on this machine (only new ones)",
    )
    vault_label.add_argument(
        "--roam-dir", default=None, help="Org-roam root (default: parent of org_journal_dir)"
    )
    vault_label.add_argument(
        "--db", default=None, help="Cache file (default: <workspace>/.journaler/vault.db)"
    )
    vault_label.add_argument(
        "--limit", type=int, default=None, help="Label at most this many (newest first)"
    )
    vault_label.add_argument("--status", action="store_true", help="Only show the counts")
    vault_label.add_argument(
        "--topics", action="store_true", help="List topics found, private ones included"
    )
    vault_label.add_argument("--since", default=None, help="With --topics: from YYYY-MM-DD")

    vault_search = vault_sub.add_parser(
        "search",
        help="Full-text search of the vault (same ranking as the vault_search MCP tool)",
    )
    vault_search.add_argument("query", help="Words to search for")
    vault_search.add_argument(
        "--roam-dir", default=None, help="Org-roam root (default: parent of org_journal_dir)"
    )
    vault_search.add_argument(
        "--db", default=None, help="Cache file (default: <workspace>/.journaler/vault.db)"
    )
    vault_search.add_argument("--kind", default=None, help="journal | project | reference | ...")
    vault_search.add_argument("--since", default=None, help="Journals on or after YYYY-MM-DD")
    vault_search.add_argument("--limit", type=int, default=10)
    vault_search.add_argument(
        "--passages", action="store_true", help="Print matching passages instead of nodes"
    )
    vault_search.add_argument("--json", action="store_true", help="JSON output")
    vault_search.add_argument(
        "--mode",
        default="auto",
        choices=["auto", "hybrid", "lexical", "semantic"],
        help="auto: hybrid once passages are embedded (vault embed), else full-text",
    )
    vault_search.add_argument(
        "--private",
        action="store_true",
        help="Include notes covered by llm_privacy (left out by default, as for MCP)",
    )

    # route command (dry run of the cloud hand-off rules)
    route_parser = subparsers.add_parser(
        "route",
        help="Dry run: would this job stay on the local model or go to the cloud, and why",
    )
    route_parser.add_argument("task", help="Task description, as you'd give it to /agent")
    route_parser.add_argument(
        "--agent", default="research", help="Agent type (default: research)"
    )
    route_parser.add_argument("--project", default=None, help="Client project id or name")
    route_parser.add_argument(
        "--file", action="append", help="A file the job would read (repeatable)"
    )
    route_parser.add_argument(
        "--notes", type=int, default=None, help="Number of notes the job reads (default: files)"
    )
    route_parser.add_argument(
        "--context-tokens", type=int, default=0, help="Extra context size to assume, in tokens"
    )
    route_parser.add_argument("--tool-calls", type=int, default=None, help="Expected tool calls")
    route_parser.add_argument(
        "--output-tokens", type=int, default=None, help="Expected answer length in tokens"
    )
    route_parser.add_argument(
        "--escalate", action="store_true", help="As if the local model asked for a hand-off"
    )
    route_parser.add_argument(
        "--force", action="store_true", help="Apply the rules even when llm_routing is off"
    )
    route_parser.add_argument("--json", action="store_true", help="Print the decision as JSON")

    # memory command
    memory_parser = subparsers.add_parser("memory", help="Inspect the local memory database")
    memory_sub = memory_parser.add_subparsers(dest="memory_command")

    memory_sub.add_parser("stats", help="Show memory statistics")

    recent_p = memory_sub.add_parser("recent", help="Browse recent memories")
    recent_p.add_argument("--limit", type=int, default=20, help="Number of entries")

    search_p = memory_sub.add_parser("search", help="Semantic search")
    search_p.add_argument("query", help="Search query")
    search_p.add_argument("--k", type=int, default=5, help="Max results")

    # action command
    action_parser = subparsers.add_parser(
        "action",
        help="List or run Hub actions (weekly review, agents, review queue, jobs, vault search)",
    )
    action_sub = action_parser.add_subparsers(dest="action_command")
    action_sub.add_parser("list", help="Show every action, its risk level and arguments")
    a_run = action_sub.add_parser("run", help="Run one action: action run NAME key=value ...")
    a_run.add_argument("name", help="Action name (see: action list)")
    a_run.add_argument("pairs", nargs="*", metavar="key=value", help="Action arguments")
    a_run.add_argument("--json", default=None, help="Arguments as a JSON object")

    # director command
    director_parser = subparsers.add_parser(
        "director",
        help="Scheduled vault jobs and one review queue for agent changes to your notes",
    )
    director_sub = director_parser.add_subparsers(dest="director_command")

    director_sub.add_parser("status", help="Jobs, when they last ran and what is queued")

    d_run = director_sub.add_parser(
        "run", help="Run jobs that are due now (for cron/launchd), then exit"
    )
    d_run.add_argument("--job", action="append", help="Run this job now, due or not (repeatable)")
    d_run.add_argument("--all-jobs", action="store_true", help="Run every enabled job now")
    d_run.add_argument(
        "--dry-run", action="store_true", help="Say what would run; no model calls, nothing queued"
    )
    d_run.add_argument(
        "--roam-dir", default=None, help="Org-roam root (default: parent of org_journal_dir)"
    )
    d_run.add_argument(
        "--llm-provider",
        dest="llm_provider_override",
        choices=["anthropic", "mlx", "ollama"],
        help="Override llm_provider from config",
    )

    d_start = director_sub.add_parser(
        "start", help="Keep running and run jobs as they come due (director.tick_minutes)"
    )
    d_start.add_argument(
        "--roam-dir", default=None, help="Org-roam root (default: parent of org_journal_dir)"
    )
    d_start.add_argument(
        "--llm-provider",
        dest="llm_provider_override",
        choices=["anthropic", "mlx", "ollama"],
        help="Override llm_provider from config",
    )

    d_queue = director_sub.add_parser("queue", help="List what is waiting for you")
    d_queue.add_argument("--history", action="store_true", help="Show recently resolved items")

    d_show = director_sub.add_parser("show", help="Show one queued item in full")
    d_show.add_argument("item", help="Item id (the first few characters are enough)")

    for name, verb in (("accept", "Apply"), ("reject", "Drop")):
        p = director_sub.add_parser(
            name,
            help=f"{verb} queued items"
            + (" (journal text is written; reports are marked read)" if name == "accept" else ""),
        )
        p.add_argument("items", nargs="*", help="Item ids")
        p.add_argument("--all", action="store_true", help="Every pending item")
        p.add_argument("--reports", action="store_true", help="Every pending report")
        if name == "accept":
            p.add_argument(
                "--force",
                action="store_true",
                help="Write even if Emacs shows unsaved changes to the file",
            )
        else:
            p.add_argument("--reason", default=None, help="Why, kept in the history")

    diag_parser = subparsers.add_parser(
        "diagnostic",
        help="Diagnostic utilities (context pipeline, etc.)",
    )
    diag_sub = diag_parser.add_subparsers(dest="diagnostic_command", required=True)
    _repo_root = Path(__file__).resolve().parents[2]
    cp_parser = diag_sub.add_parser(
        "context-pipeline",
        help="Run context pipeline tasks; write formatted context, checklist, and optional agent output",
    )
    cp_parser.add_argument(
        "--tasks",
        type=Path,
        default=_repo_root / "diagnostics" / "context_pipeline_tasks.yaml",
        help="YAML file with a top-level 'tasks' list",
    )
    cp_parser.add_argument(
        "--max-tasks",
        type=int,
        default=10,
        help="Maximum number of tasks to run from the file",
    )
    cp_parser.add_argument(
        "--dry-run-context-only",
        action="store_true",
        help="Build and persist context only (no LLM calls)",
    )
    cp_parser.add_argument(
        "--context-audit-prompt",
        action="store_true",
        dest="context_audit_prompt",
        help="Append CONTEXT AUDIT diagnostic block to agent system prompts",
    )
    cp_parser.add_argument(
        "--docker",
        action="store_true",
        default=None,
        help="Run agent tasks in Docker (overrides docker.enabled)",
    )
    cp_parser.add_argument(
        "--no-docker",
        action="store_false",
        dest="docker",
        help="Force local agent execution",
    )
    cp_parser.add_argument(
        "--llm-provider",
        dest="llm_provider_override",
        choices=["anthropic", "mlx", "ollama"],
        help="Override llm_provider from config",
    )

    args = parser.parse_args()
    setup_logging(args.verbose)

    if args.command is None:
        parser.print_help()
        return 0

    if args.command == "diagnostic":
        return cmd_diagnostic(args)

    commands = {
        "start": cmd_start,
        "status": cmd_status,
        "run-once": cmd_run_once,
        "init": cmd_init,
        "mcp-server": cmd_mcp_server,
        "capture": cmd_capture,
        "template": cmd_template,
        "journaler": cmd_journaler,
        "docker": cmd_docker,
        "load": cmd_load,
        "zettel": cmd_zettel,
        "vault": cmd_vault,
        "director": cmd_director,
        "action": cmd_action,
        "route": cmd_route,
        "horn": cmd_horn,
        "memory": cmd_memory,
        "weekly-review": cmd_weekly_review,
    }

    return commands[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
