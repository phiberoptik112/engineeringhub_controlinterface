"""Lightweight HTTP chat endpoint for the Journaler daemon.

Uses stdlib http.server to avoid adding framework dependencies.
Runs in a daemon thread so the main scheduler loop stays unblocked.

Endpoints:
    POST /chat     — {"message": "..."} → {"response": "..."}
    GET  /status   — {"model_loaded", "last_scan", "uptime", "history"}
    GET  /briefing — latest morning briefing as markdown text

Slash commands (parsed before reaching the LLM):
    /model [path] <...>
        Show active model, switch named profile, or load a HF id/path (daemon).
    /agent <type> <description> [--project <id>] [--backend mlx|claude]
        Delegate a task to a named agent and return the result inline.
        Default backend follows journaler.agent_backend (defaults to mlx).
    Falls back to writing to the journal if no delegator is configured.
    /project [list|new <name> <path> [--git-init]|scratch [name]]
        List or register code-engineer repos; scratch creates a git dir for drafting.
    /skills
        List available agent delegation skills.
    /history [--agent <type>] [--backend mlx|claude] <query>
        Retrieve prior Journaler chat excerpts, optionally dispatching an agent
        to review the retrieved transcript context.
    /pipeline draft-section --section "<section>" [--project <id>] [--backend mlx|claude] [--loop-limit <n>]
        Run the multi-stage report drafting pipeline:
        DataGatherer → technical-writer → standards-checker (loop) → technical-reviewer → latex-writer.
        All numeric data must be pre-computed; the pipeline drafts prose only.
    /timesheet <hours> project "<project>" :: <description>
        Log hours to today's journal under * Timesheet, grouped by project.
    /timesheet export --month YYYY-MM --project "<project>" [--project-id <id>]
        Export a final monthly timesheet org file from the configured template.
"""

from __future__ import annotations

import json
import logging
import re
import shlex
import threading
import time
from collections.abc import Callable
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import TYPE_CHECKING

from engineering_hub.config.loader import find_config_file
from engineering_hub.journaler.chat_router import (
    hub_action_runner,
    route_natural_language_task,
)
from engineering_hub.journaler.code_project_recovery import (
    CodeProjectRecovery,
    recover_unknown_code_project,
)
from engineering_hub.journaler.model_profiles import journaler_slash_model_command
from engineering_hub.journaler.org_writer import add_todo_to_journal
from engineering_hub.journaler.project_slash import handle_project_slash_command
from engineering_hub.journaler.session_retrieval import (
    format_past_session_block,
    retrieve_past_sessions,
)
from engineering_hub.journaler.timesheet_slash import handle_timesheet_slash_command

if TYPE_CHECKING:
    from engineering_hub.journaler.context import JournalContext
    from engineering_hub.journaler.delegator import AgentDelegator
    from engineering_hub.journaler.engine import ConversationEngine
    from engineering_hub.journaler.model_profiles import JournalerChatModelContext

logger = logging.getLogger(__name__)

# Matches a DISPATCH sentinel line the LLM emits to propose an agent execution.
# Must appear as its own line: "DISPATCH: /agent <type> <description> ..."
_DISPATCH_SENTINEL_RE = re.compile(
    r"^DISPATCH:\s*(/agent\s+\S+.+)$",
    re.IGNORECASE | re.MULTILINE,
)
# The local model asks to hand a job to the cloud: "ESCALATE: /agent <type> ...".
# It is proposed like a DISPATCH line, with --escalate so routing weighs it.
_ESCALATE_SENTINEL_RE = re.compile(
    r"^ESCALATE:\s*(/agent\s+\S+.+)$",
    re.IGNORECASE | re.MULTILINE,
)
_ESCALATE_FLAG_RE = re.compile(r"--escalate\b", re.IGNORECASE)

# Regex to parse: /agent <type> <description> [--project <id>] [--backend <name>]
_AGENT_CMD_RE = re.compile(
    r"^/agent\s+(?P<agent_type>\S+)\s+(?P<description>.+?)$",
    re.IGNORECASE | re.DOTALL,
)
_PROJECT_FLAG_RE = re.compile(r"--project\s+(\S+)", re.IGNORECASE)
# mlx, claude, auto, or an llm_profiles name such as deepseek-cloud
_BACKEND_FLAG_RE = re.compile(r"--backend\s+([A-Za-z0-9][\w.:-]*)", re.IGNORECASE)
_WEB_FLAG_RE = re.compile(r"--web\b", re.IGNORECASE)
_NO_WEB_FLAG_RE = re.compile(r"--no-web\b", re.IGNORECASE)
# The whole message has to be a yes: "not sure where to start" is not one.
_DISPATCH_CONFIRM_RE = re.compile(
    r"\s*(?:(?:y|yes|yep|yeah|yup|ok|okay|sure|please|please do|sounds good|go|go ahead|"
    r"(?:run|dispatch|do|execute|start)(?: it)?)(?:[\s,.!]+|$))+",
    re.IGNORECASE,
)

# Regex to parse: /pipeline draft-section [flags]
_PIPELINE_CMD_RE = re.compile(r"^/pipeline\s+draft-section\b", re.IGNORECASE)
_SECTION_FLAG_RE = re.compile(r'--section\s+"([^"]+)"|--section\s+(\S+)', re.IGNORECASE)
_LOOP_LIMIT_FLAG_RE = re.compile(r"--loop-limit\s+(\d+)", re.IGNORECASE)


class ChatServer:
    """HTTP server for ad-hoc Journaler interaction."""

    def __init__(
        self,
        engine: ConversationEngine,
        context: JournalContext,
        host: str = "127.0.0.1",
        port: int = 18790,
        start_time: datetime | None = None,
        delegator: AgentDelegator | None = None,
        model_context: JournalerChatModelContext | None = None,
        pending_tasks_file: Path | None = None,
        task_integrator: object | None = None,
        topic_finder: object | None = None,
    ) -> None:
        self.engine = engine
        self.context = context
        self.host = host
        self.port = port
        self.start_time = start_time or datetime.now()
        self.delegator = delegator
        self.model_context = model_context
        self.task_integrator = task_integrator
        self.topic_finder = topic_finder
        self.pending_tasks_file = (
            pending_tasks_file.expanduser().resolve()
            if pending_tasks_file is not None
            else (context.workspace_dir / ".journaler" / "pending-tasks.org").resolve()
        )
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def start_background(self) -> None:
        """Start the HTTP server in a daemon thread."""
        handler = _make_handler(
            self.engine,
            self.context,
            self.start_time,
            self.delegator,
            self.model_context,
            self.pending_tasks_file,
            self.task_integrator,
            self.topic_finder,
        )
        self._server = ThreadingHTTPServer((self.host, self.port), handler)
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            name="journaler-chat",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        """Shut down the server gracefully."""
        if self._server:
            self._server.shutdown()
            logger.info("Chat server stopped")


def _make_handler(
    engine: ConversationEngine,
    context: JournalContext,
    start_time: datetime,
    delegator: AgentDelegator | None = None,
    model_context: JournalerChatModelContext | None = None,
    pending_tasks_file: Path | None = None,
    task_integrator: object | None = None,
    topic_finder: object | None = None,
) -> type[BaseHTTPRequestHandler]:
    """Create a request handler class with access to the engine and context."""

    resolved_pending = (
        pending_tasks_file.expanduser().resolve()
        if pending_tasks_file is not None
        else (context.workspace_dir / ".journaler" / "pending-tasks.org").resolve()
    )

    from engineering_hub.director.conductor import build_conductor, format_reply

    conductor = (
        build_conductor(model_context.settings, delegator=delegator)
        if model_context is not None
        else None
    )
    conductor_lock = threading.Lock()  # one conversation; requests take turns
    proposed: list[str] = []  # the agent run the last answer proposed, if any

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            if self.path == "/chat":
                self._handle_chat()
            else:
                self._send_json({"error": "not found"}, 404)

        def do_GET(self) -> None:
            if self.path == "/status":
                self._handle_status()
            elif self.path == "/briefing":
                self._handle_briefing()
            elif self.path == "/skills":
                self._handle_skills()
            else:
                self._send_json({"error": "not found"}, 404)

        def do_OPTIONS(self) -> None:
            self.send_response(200)
            self._set_cors_headers()
            self.end_headers()

        def _handle_chat(self) -> None:
            try:
                body = self._read_body()
                message = body.get("message", "").strip()
                if not message:
                    self._send_json({"error": "message is required"}, 400)
                    return

                t0 = time.monotonic()
                # A proposal stands for one message: yes runs it, anything else drops it.
                offer = proposed.pop() if proposed else None
                if offer and _message_confirms_dispatch(message):
                    logger.info("Running the confirmed DISPATCH: %s", offer[:80])
                    agent_result = run_agent_command(offer, delegator, context, engine=engine)
                    engine.inject_turn(user=offer, assistant=agent_result)
                    self._send_json({
                        "response": agent_result,
                        "agent_result": agent_result,
                        "dispatched": True,
                        "elapsed_seconds": round(time.monotonic() - t0, 2),
                    })
                    return

                # Route slash commands before they reach the LLM.
                mlow = message.lower()
                if mlow.startswith("/model"):
                    if model_context is None:
                        response = (
                            "Model context is not available on this server instance."
                        )
                    else:
                        response = journaler_slash_model_command(
                            message,
                            settings=model_context.settings,
                            model_ctx=model_context,
                            engine=engine,
                            delegator=delegator,
                        )
                elif mlow.startswith("/agent "):
                    response = run_agent_command(
                        message, delegator, context, engine=engine
                    )
                elif mlow == "/project" or mlow.startswith("/project "):
                    settings_obj = (
                        model_context.settings if model_context is not None else None
                    )
                    if settings_obj is None:
                        response = "/project requires workspace settings on this server."
                    else:
                        response = handle_project_slash_command(
                            message,
                            settings=settings_obj,
                            delegator=delegator,
                            config_path=find_config_file(),
                            workspace_dir=context.workspace_dir,
                        )
                elif mlow.startswith("/pipeline "):
                    response = _handle_pipeline_command(
                        message, delegator, context, engine=engine
                    )
                elif mlow == "/skills":
                    response = _handle_skills_command(delegator)
                elif mlow.startswith("/blender"):
                    response = _handle_blender_command(message)
                elif mlow.startswith("/horn"):
                    response = _handle_horn_command(message)
                elif mlow.startswith("/integrate"):
                    if task_integrator is None:
                        response = (
                            "Task-Integrator is not available on this server instance."
                        )
                    elif mlow.strip() == "/integrate status":
                        response = task_integrator.status_summary()
                    else:
                        result = task_integrator.run_cycle()
                        response = result.summary()
                elif mlow == "/topics" or mlow.startswith("/topics "):
                    if topic_finder is None:
                        response = (
                            "Topic Finder is not available on this server instance."
                        )
                    elif mlow.strip() in ("/topics", "/topics status"):
                        response = topic_finder.status_summary()
                    elif mlow.strip() == "/topics find":
                        from engineering_hub.journaler.topic_finder import (
                            heuristic_seeds_from_context,
                        )

                        result = topic_finder.run_cycle(
                            heuristic_seeds=heuristic_seeds_from_context(context)
                        )
                        response = result.summary()
                    else:
                        response = "Usage: /topics [find|status]"
                elif mlow.startswith("/history"):
                    response = _handle_history_command(
                        message, delegator, context, engine=engine
                    )
                elif mlow.startswith("/tasks") or mlow.startswith("/queue"):
                    from engineering_hub.journaler.task_slash import (
                        handle_tasks_slash_command,
                    )

                    response = handle_tasks_slash_command(
                        message, engine, resolved_pending
                    )
                elif mlow.startswith("/timesheet"):
                    export_template = None
                    if model_context is not None and hasattr(
                        model_context, "settings"
                    ) and hasattr(
                        model_context.settings, "resolved_timesheet_export_template"
                    ):
                        export_template = (
                            model_context.settings.resolved_timesheet_export_template
                        )
                    response = handle_timesheet_slash_command(
                        message,
                        context.journal_dir,
                        export_template=export_template,
                    )
                elif mlow.startswith("/convo"):
                    from engineering_hub.journaler.convo_slash import handle_convo_command

                    conv_cfg = None
                    if model_context is not None and hasattr(
                        model_context.settings, "journaler_conversations_default_project"
                    ):
                        from engineering_hub.journaler.conversations_config import (
                            conversations_config_from_settings,
                        )

                        conv_cfg = conversations_config_from_settings(model_context.settings)
                    response = handle_convo_command(
                        message,
                        engine,
                        default_project=conv_cfg.default_project if conv_cfg else None,
                    ) or "Unknown /convo command."
                else:
                    settings_obj = (
                        model_context.settings if model_context is not None else None
                    )
                    mode = (
                        (settings_obj.journaler_default_task_mode or "immediate")
                        if settings_obj is not None
                        else "immediate"
                    ).lower()

                    if conductor is not None and not engine.focus_is_active():
                        with conductor_lock:
                            reply = conductor.handle(message)
                        if not reply.passed:
                            shown = format_reply(reply)
                            engine.inject_turn(message, reply.text or shown)
                            self._send_json({
                                "response": shown,
                                "elapsed_seconds": round(time.monotonic() - t0, 2),
                                "director": True,
                                "awaiting_confirmation": reply.awaiting_confirmation,
                                "actions": [
                                    {"name": name, "ok": ok} for name, ok in reply.actions
                                ],
                            })
                            return

                    if engine.focus_is_active() or conductor is not None:
                        routed = None
                    else:
                        routed = route_natural_language_task(
                            message,
                            engine=engine,
                            delegator=delegator,
                            mode=mode,
                            pending_tasks_file=resolved_pending,
                            run_agent_command=lambda cmd: run_agent_command(
                                cmd, delegator, context, engine=engine
                            ),
                            run_action=(
                                hub_action_runner(settings_obj, delegator)
                                if settings_obj is not None
                                else None
                            ),
                        )
                    if routed is not None:
                        elapsed = time.monotonic() - t0
                        body = {
                            "response": routed.response,
                            "elapsed_seconds": round(elapsed, 2),
                        }
                        if routed.agent_result is not None:
                            body["agent_result"] = routed.agent_result
                        if routed.dispatched:
                            body["dispatched"] = True
                        self._send_json(body)
                        return

                    raw_response = engine.chat(message)
                    response, dispatch_cmd = _extract_dispatch(raw_response)
                    if dispatch_cmd:
                        elapsed = time.monotonic() - t0
                        proposed[:] = [dispatch_cmd]
                        self._send_json({
                            "response": response,
                            "proposed_dispatch": dispatch_cmd,
                            "dispatched": False,
                            "elapsed_seconds": round(elapsed, 2),
                        })
                        return

                elapsed = time.monotonic() - t0

                self._send_json({
                    "response": response,
                    "elapsed_seconds": round(elapsed, 2),
                })
            except Exception as exc:
                logger.error(f"Chat request failed: {exc}")
                self._send_json({"error": str(exc)}, 500)

        def _handle_status(self) -> None:
            uptime = datetime.now() - start_time
            hours, remainder = divmod(int(uptime.total_seconds()), 3600)
            minutes, seconds = divmod(remainder, 60)
            uptime_str = f"{hours}h {minutes}m {seconds}s"

            snapshot = context._snapshot
            self._send_json({
                "model_loaded": engine._backend.is_loaded(),
                "last_scan": snapshot.last_scan,
                "uptime": uptime_str,
                "pending_tasks": len(snapshot.pending_tasks),
                "completed_tasks": len(snapshot.completed_tasks),
                "history": engine.get_history_summary(),
            })

        def _handle_briefing(self) -> None:
            # Find and return the latest briefing file
            state_dir = context.state_dir
            briefing_dirs = [
                state_dir / "briefings",
                context.workspace_dir / ".journaler" / "briefings",
            ]
            latest: Path | None = None
            for bdir in briefing_dirs:
                if bdir.exists():
                    files = sorted(bdir.glob("*.md"), reverse=True)
                    if files:
                        latest = files[0]
                        break

            if latest:
                self.send_response(200)
                self.send_header("Content-Type", "text/markdown; charset=utf-8")
                self._set_cors_headers()
                self.end_headers()
                self.wfile.write(latest.read_bytes())
            else:
                self._send_json({"error": "no briefing available"}, 404)

        def _handle_skills(self) -> None:
            if delegator is None:
                self._send_json({"skills": [], "message": "No delegator configured."})
                return
            skills = [
                {
                    "name": s.name,
                    "display_name": s.display_name,
                    "agent_type": s.agent_type,
                    "description": s.description.splitlines()[0] if s.description else "",
                    "invocation_examples": s.invocation_examples[:2],
                }
                for s in delegator.list_skills()
            ]
            self._send_json({"skills": skills})

        def _read_body(self) -> dict:
            length = int(self.headers.get("Content-Length", 0))
            raw = self.rfile.read(length)
            return json.loads(raw) if raw else {}

        def _send_json(self, data: dict, status: int = 200) -> None:
            body = json.dumps(data).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self._set_cors_headers()
            self.end_headers()
            self.wfile.write(body)

        def _set_cors_headers(self) -> None:
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")

        def log_message(self, format: str, *args: object) -> None:
            logger.debug(f"ChatServer: {format % args}")

    return Handler


# ---------------------------------------------------------------------------
# Slash command handlers (module-level for clarity)
# ---------------------------------------------------------------------------


def _extract_dispatch(response: str) -> tuple[str, str | None]:
    """Scan an LLM response for an embedded DISPATCH sentinel.

    The LLM emits a line of the form::

        DISPATCH: /agent technical-writer <description> [--project <id>]

    when it wants to propose an agent execution for user confirmation.

    Returns:
        A ``(clean_response, dispatch_cmd)`` tuple.  ``clean_response`` has the
        sentinel line stripped and trailing whitespace trimmed.  ``dispatch_cmd``
        is the ``/agent …`` portion, or ``None`` when no sentinel was found.
    """
    m = _DISPATCH_SENTINEL_RE.search(response)
    if not m:
        e = _ESCALATE_SENTINEL_RE.search(response)
        if not e:
            return response, None
        cmd = e.group(1).strip()
        if not _ESCALATE_FLAG_RE.search(cmd):
            cmd += " --escalate"
        return _ESCALATE_SENTINEL_RE.sub("", response).rstrip(), cmd

    dispatch_cmd = m.group(1).strip()
    clean = _DISPATCH_SENTINEL_RE.sub("", response)
    clean = _ESCALATE_SENTINEL_RE.sub("", clean).rstrip()
    return clean, dispatch_cmd


def _message_confirms_dispatch(message: str) -> bool:
    """Return True when the message is a yes to the proposed run and nothing else."""
    return bool(_DISPATCH_CONFIRM_RE.fullmatch(message))


def run_agent_command(
    message: str,
    delegator: AgentDelegator | None,
    context: JournalContext,
    engine: ConversationEngine | None = None,
    *,
    choose_project: Callable[[CodeProjectRecovery], str | None] | None = None,
    on_retry: Callable[[str], None] | None = None,
) -> str:
    """Execute ``/agent`` and recover when code-engineer is missing a project.

    Interactive chat passes ``choose_project`` so the user can pick a registered
    ``code_projects`` id and retry. HTTP / TUI omit it and receive a retry hint
    in the result text instead of blocking on stdin.
    """
    result = _handle_agent_command(message, delegator, context, engine=engine)
    return recover_unknown_code_project(
        agent_cmd=message,
        result=result,
        registered=_code_project_names(delegator),
        run_agent=lambda cmd: _handle_agent_command(
            cmd, delegator, context, engine=engine
        ),
        choose_project=choose_project,
        on_retry=on_retry,
    )


def _code_project_names(delegator: AgentDelegator | None) -> list[str]:
    if delegator is None:
        return []
    names = getattr(delegator, "code_project_names", None)
    if callable(names):
        return list(names())
    return []


def _handle_agent_command(
    message: str,
    delegator: AgentDelegator | None,
    context: JournalContext,
    engine: ConversationEngine | None = None,
) -> str:
    """Parse and execute a /agent command.

    Syntax: /agent <type> <description> [--project <id>] [--backend mlx|claude|<profile>]
    [--web|--no-web] [--escalate]
    """
    m = _AGENT_CMD_RE.match(message)
    if not m:
        return (
            "Usage: `/agent <type> <description> [--project <id>] "
            "[--backend mlx|claude] [--web|--no-web]`\n\n"
            "Types: research, technical-writer, standards-checker, technical-reviewer, "
            "weekly-reviewer, latex-writer, code-engineer, blender, …"
        )

    agent_type = m.group("agent_type").lower()
    raw_description = m.group("description").strip()

    # Extract and strip flags from the description
    project_id: int | str | None = None
    pm = _PROJECT_FLAG_RE.search(raw_description)
    if pm:
        raw_id = pm.group(1)
        try:
            project_id = int(raw_id)
        except ValueError:
            project_id = raw_id
        raw_description = _PROJECT_FLAG_RE.sub("", raw_description).strip()

    backend = "auto"
    bm = _BACKEND_FLAG_RE.search(raw_description)
    if bm:
        backend = bm.group(1).lower()
        raw_description = _BACKEND_FLAG_RE.sub("", raw_description).strip()

    escalate = False
    if _ESCALATE_FLAG_RE.search(raw_description):
        escalate = True
        raw_description = _ESCALATE_FLAG_RE.sub("", raw_description).strip()

    web_search_enabled: bool | None = None
    web_search_required = False
    if _NO_WEB_FLAG_RE.search(raw_description):
        web_search_enabled = False
        raw_description = _NO_WEB_FLAG_RE.sub("", raw_description).strip()
    if _WEB_FLAG_RE.search(raw_description):
        web_search_enabled = True
        web_search_required = True
        raw_description = _WEB_FLAG_RE.sub("", raw_description).strip()

    description = raw_description.strip(" -")

    if not description:
        return "Please provide a task description after the agent type."

    if delegator is None:
        # Fall back to journal write when no delegator is configured
        journal_dir = context.journal_dir

        item = f"@{agent_type}: {description}"
        if project_id is not None:
            item += f" [[django://project/{project_id}]]"
        ok, msg_text = add_todo_to_journal(journal_dir, item)
        if ok:
            return (
                f"No live agent backend configured — task queued for overnight dispatch:\n"
                f"`- [ ] {item}`\n\n"
                f"The Orchestrator will pick it up on the next scan."
            )
        return f"Could not queue task: {msg_text}"

    journaler_context = ""
    anthropic_web_search = False
    if engine is not None:
        context_result = engine.build_delegate_context_result(
            description,
            web_search_enabled=web_search_enabled,
            web_search_required=web_search_required,
        )
        journaler_context = context_result.context
        if (
            context_result.web_search_attempted
            and not context_result.web_search_succeeded
            and engine.web_search_anthropic_backup_enabled
            and delegator.will_use_anthropic_backend(backend)
        ):
            anthropic_web_search = True
        elif (
            web_search_required
            and context_result.web_search_attempted
            and not context_result.web_search_succeeded
        ):
            return (
                "Web search was requested with `--web`, but local SearXNG retrieval "
                f"failed: {context_result.web_search_error or 'unknown error'}"
            )
    elif web_search_required:
        return "Web search was requested with `--web`, but no conversation engine is available."

    return delegator.delegate(
        agent_type=agent_type,
        description=description,
        project_id=project_id,
        backend=backend,
        journaler_context=journaler_context,
        anthropic_web_search=anthropic_web_search,
        anthropic_web_search_tool_version=(
            engine.web_search_anthropic_tool_version
            if engine is not None
            else "web_search_20250305"
        ),
        anthropic_web_search_max_uses=(
            engine.web_search_anthropic_max_uses if engine is not None else 3
        ),
        escalate=escalate,
    )


def _handle_history_command(
    message: str,
    delegator: AgentDelegator | None,
    context: JournalContext,
    engine: ConversationEngine | None = None,
) -> str:
    """Retrieve prior Journaler chat excerpts, optionally reviewing via an agent.

    Syntax:
        /history [--agent <type>] [--backend mlx|claude] <query>
    """
    try:
        tokens = shlex.split(message)
    except ValueError as exc:
        return f"Could not parse `/history` command: {exc}"

    if not tokens or tokens[0].lower() != "/history":
        return "Usage: `/history [--agent <type>] [--backend mlx|claude] <query>`"

    agent_type: str | None = None
    backend = "auto"
    query_parts: list[str] = []
    i = 1
    while i < len(tokens):
        token = tokens[i]
        if token == "--agent":
            i += 1
            if i >= len(tokens):
                return "`--agent` requires an agent type."
            agent_type = tokens[i]
        elif token == "--backend":
            i += 1
            if i >= len(tokens):
                return "`--backend` requires `mlx` or `claude`."
            backend = tokens[i].lower()
            if backend not in {"mlx", "claude", "auto"}:
                return "`--backend` must be `mlx`, `claude`, or `auto`."
        else:
            query_parts.append(token)
        i += 1

    query = " ".join(query_parts).strip()
    if not query:
        return "Usage: `/history [--agent <type>] [--backend mlx|claude] <query>`"

    hits = retrieve_past_sessions(
        query,
        state_dir=context.state_dir,
        max_results=(
            engine._pressure_config.past_session_search_k if engine is not None else 5
        ),
        excerpt_chars=(
            engine._pressure_config.past_session_excerpt_chars
            if engine is not None
            else 1200
        ),
        store=engine.conversation_store if engine is not None else None,
    )
    block = format_past_session_block(hits)
    if not block:
        return (
            "No matching prior Journaler chat excerpts found in "
            "`conversation.jsonl` or `daily_summaries/`."
        )

    if agent_type is None:
        return (
            f"{block}\n\n"
            "To have an agent review these excerpts, run "
            "`/history --agent panning-for-gold <query>` or choose another "
            "agent with `--agent <type>`."
        )

    if delegator is None:
        return (
            "Agent delegation is not configured, so I can retrieve history but "
            "cannot dispatch an agent review.\n\n"
            f"{block}"
        )

    delegate_context = block
    if engine is not None:
        base_context = engine.build_delegate_context(query)
        if base_context:
            delegate_context = f"{base_context}\n\n{block}"

    return delegator.delegate(
        agent_type=agent_type,
        description=f"Review retrieved Journaler chat history for: {query}",
        backend=backend,
        journaler_context=delegate_context,
    )


def _handle_skills_command(delegator: AgentDelegator | None) -> str:
    """Return a formatted list of available delegation skills."""
    if delegator is None:
        return (
            "Agent delegation is not configured. "
            "Add `anthropic.api_key` or ensure the MLX model is loaded, "
            "then set `journaler.agent_backend` in your config."
        )
    return delegator.skills_summary()


def _handle_blender_command(message: str) -> str:
    """Handle ``/blender status`` connectivity checks."""
    from engineering_hub.blender import service as blender_service

    parts = message.split()
    sub = parts[1].lower() if len(parts) > 1 else "status"
    if sub != "status":
        return "Usage: /blender status"
    return blender_service.format_status_message()


def _handle_horn_command(message: str) -> str:
    """Handle ``/horn [sweep|defaults]`` parametric horn sweeps."""
    from engineering_hub.horn_iterator import service as horn_service

    return horn_service.handle_slash_command(message)


def _handle_pipeline_command(
    message: str,
    delegator: AgentDelegator | None,
    context: JournalContext,
    engine: ConversationEngine | None = None,
) -> str:
    """Parse and execute a /pipeline draft-section command.

    Syntax::

        /pipeline draft-section --section "<section>" [--project <id>]
                                 [--backend mlx|claude] [--loop-limit <n>]

    Gathers pre-processed result files from the project staging directory,
    then runs the multi-stage drafting pipeline:
    technical-writer → standards-checker (loop) → technical-reviewer → latex-writer.

    Falls back to queueing a journal TODO when no delegator is configured.
    """
    if not _PIPELINE_CMD_RE.match(message):
        return (
            "Usage: `/pipeline draft-section --section \"<section>\" "
            "[--project <id>] [--backend mlx|claude] [--loop-limit <n>]`\n\n"
            "Example: `/pipeline draft-section --section \"6.0 Noise Impacts\" --project 42`"
        )

    # --- Extract --section flag ---
    sm = _SECTION_FLAG_RE.search(message)
    section = (sm.group(1) or sm.group(2) or "").strip() if sm else ""
    if not section:
        return (
            "Please supply a section name via `--section \"<section>\"`.\n\n"
            "Example: `/pipeline draft-section --section \"6.0 Noise Impacts\" --project 42`"
        )

    # --- Extract optional flags ---
    project_id: int | str | None = None
    pm = _PROJECT_FLAG_RE.search(message)
    if pm:
        raw_id = pm.group(1)
        try:
            project_id = int(raw_id)
        except ValueError:
            project_id = raw_id

    backend = "auto"
    bm = _BACKEND_FLAG_RE.search(message)
    if bm:
        backend = bm.group(1).lower()

    loop_limit: int | None = None
    lm = _LOOP_LIMIT_FLAG_RE.search(message)
    if lm:
        loop_limit = int(lm.group(1))

    # --- No delegator: queue to journal ---
    if delegator is None:
        journal_dir = context.journal_dir
        from engineering_hub.journaler.org_writer import add_todo_to_journal

        item = f"@pipeline: draft-section '{section}'"
        if project_id is not None:
            item += f" [[django://project/{project_id}]]"
        ok, msg_text = add_todo_to_journal(journal_dir, item)
        if ok:
            return (
                f"No live agent backend configured — pipeline task queued for overnight dispatch:\n"
                f"`- [ ] {item}`\n\n"
                f"The Orchestrator will pick it up on the next scan."
            )
        return f"Could not queue pipeline task: {msg_text}"

    # --- Run the pipeline ---
    from engineering_hub.context.data_gatherer import DataGatherer
    from engineering_hub.orchestration.pipeline import AgentPipeline

    output_dir = context.workspace_dir / "outputs"
    gatherer = DataGatherer(output_dir=output_dir)

    pid_for_gather = project_id if project_id is not None else "unknown"
    bundle = gatherer.gather(project_id=pid_for_gather, section_hint=section)

    if bundle.is_empty:
        logger.warning(
            "Pipeline: no data files found for project %s — proceeding with empty bundle.",
            pid_for_gather,
        )

    pipeline = AgentPipeline(output_dir=output_dir / "pipeline")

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
        logger.error("Pipeline execution error: %s", exc)
        return f"Pipeline failed with an unexpected error: {exc}"

    summary = result.format_summary()
    if engine is not None:
        engine.inject_turn(message, summary)
    return summary
