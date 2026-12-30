"""Main orchestrator that ties all components together."""

import logging
import signal
import sys
import threading
from pathlib import Path
from typing import Optional

from engineering_hub import herdr_status
from engineering_hub.actions.file_ingest import FileIngestAction
from engineering_hub.agents.backends import _resolve_model_for_agent, create_backend
from engineering_hub.agents.registry import AgentRegistry
from engineering_hub.agents.worker import AgentWorker
from engineering_hub.code.pi_executor import PiExecutor, build_pi_executor
from engineering_hub.config.settings import Settings
from engineering_hub.container.router import TaskRouter
from engineering_hub.context.manager import ContextManager
from engineering_hub.core.constants import AgentType, TaskStatus, is_ingest_task
from engineering_hub.core.models import ParsedTask, TaskResult
from engineering_hub.corpus.audit_log import RetrievalAuditLog
from engineering_hub.corpus.citation_verifier import CitationVerifier
from engineering_hub.corpus_service_factory import build_corpus_service_from_settings
from engineering_hub.diagnostics.artifacts import (
    new_diagnostic_run_id,
    persist_task_diagnostic_bundle,
    write_task_result_artifacts,
)
from engineering_hub.django.client import DjangoClient
from engineering_hub.memory.service import MemoryService
from engineering_hub.notes.manager import SharedNotesManager
from engineering_hub.orchestration.dispatcher import TaskDispatcher
from engineering_hub.orchestration.watcher import FileWatcher

logger = logging.getLogger(__name__)


class Orchestrator:
    """Main orchestrator for the Engineering Hub.

    Coordinates file watching, task dispatching, and agent execution.
    """

    def __init__(self, settings: Settings) -> None:
        """Initialize the orchestrator.

        Args:
            settings: Application settings
        """
        self.settings = settings
        self._shutdown_event = threading.Event()
        self._diagnostic_run_id: str | None = None
        self._diagnostic_task_seq: int = 0

        # Initialize components
        self._init_components()

    def _init_components(self) -> None:
        """Initialize all orchestrator components."""
        # Org mode: watch the daily journal directory; otherwise watch the notes file.
        if self.settings.use_org_mode:
            notes_path = self.settings.org_journal_dir
        else:
            notes_path = self.settings.notes_file

        # Notes manager (org, journal, or legacy mode) — task dispatch window
        _pending = (
            self.settings.resolved_journaler_pending_tasks_file
            if self.settings.use_org_mode
            else None
        )
        self.notes_manager = SharedNotesManager(
            notes_path,
            use_journal_mode=self.settings.use_journal_mode,
            journal_categories=self.settings.journal_categories,
            use_org_mode=self.settings.use_org_mode,
            org_task_sections=self.settings.org_task_sections,
            org_lookback_days=self.settings.org_lookback_days,
            pending_tasks_file=_pending,
        )

        # Separate notes manager with a wider lookback for context enrichment
        self._history_notes_manager = SharedNotesManager(
            notes_path,
            use_journal_mode=self.settings.use_journal_mode,
            journal_categories=self.settings.journal_categories,
            use_org_mode=self.settings.use_org_mode,
            org_task_sections=self.settings.org_task_sections,
            org_lookback_days=self.settings.org_context_lookback_days,
            pending_tasks_file=_pending,
        )

        # Django client
        self.django_client = DjangoClient(
            api_url=self.settings.django_api_url,
            api_token=self.settings.django_api_token.get_secret_value(),
            cache_ttl=self.settings.django_cache_ttl,
        )

        # Memory service (standalone, no Django dependency)
        self.memory_service: Optional[MemoryService] = self._init_memory_service()

        corpus_service = build_corpus_service_from_settings(self.settings)
        self._corpus_service = corpus_service

        corpus_audit_log = RetrievalAuditLog(self.settings.corpus_audit_log_path)

        self._citation_verifier: CitationVerifier | None = None
        if self.settings.corpus_enabled and self.settings.corpus_db_path is not None:
            self._citation_verifier = CitationVerifier(
                audit_log_path=self.settings.corpus_audit_log_path,
                corpus_db_path=self.settings.corpus_db_path.expanduser(),
            )

        # Context manager
        self.context_manager = ContextManager(
            django_client=self.django_client,
            notes_manager=self.notes_manager,
            output_dir=self.settings.output_dir,
            workspace_dir=self.settings.workspace_dir,
            inputs_dir=self.settings.resolved_inputs_dir,
            memory_service=self.memory_service,
            history_notes_manager=self._history_notes_manager,
            corpus_service=corpus_service,
            corpus_audit_log=corpus_audit_log,
        )

        # Agent registry + model-class-aware worker cache
        self._registry = AgentRegistry()
        self._workers: dict[str, AgentWorker] = {}

        # Default worker (global model, used when no class-level override is configured)
        backend = create_backend(self.settings)
        self.agent_worker = AgentWorker(
            backend=backend,
            prompts_dir=self.settings.prompts_dir,
            output_dir=self.settings.output_dir,
            max_tokens=self.settings.max_tokens,
            corpus_service=corpus_service,
            memory_service=self.memory_service,
            diagnostic_context_audit=self.settings.diagnostic_context_audit_prompt,
            org_journal_dir=self.settings.org_journal_dir,
        )
        self._workers["__global__"] = self.agent_worker

        # Code-engineer executor (external Pi coding agent); None if no repos configured
        self._pi_executor: PiExecutor | None = build_pi_executor(self.settings)

        # Task router (local or Docker container execution)
        self.task_router = TaskRouter(self.settings, self.agent_worker)

        # Task dispatcher
        self.dispatcher = TaskDispatcher(
            notes_manager=self.notes_manager,
            task_executor=self._execute_task,
        )

        # File watcher (created but not started)
        self.watcher = FileWatcher(
            notes_path=notes_path,
            callback=self._on_notes_changed,
            debounce_seconds=1.0,
            watch_dir=self.settings.use_org_mode,
        )

        # File ingest action
        self._ingest_action = FileIngestAction(
            output_dir=self.settings.output_dir,
            manifest_name=self.settings.staging_manifest_name,
        )

        self._capture_journal_entries()

    def _get_worker(self, agent_type: AgentType) -> AgentWorker:
        """Return (and cache) the AgentWorker for this agent's model class."""
        model_tag = _resolve_model_for_agent(
            self.settings, agent_type, self._registry,
        )
        cache_key = model_tag or "__global__"

        if cache_key not in self._workers:
            backend = create_backend(
                self.settings,
                agent_type=agent_type,
                registry=self._registry,
            )
            self._workers[cache_key] = AgentWorker(
                backend=backend,
                prompts_dir=self.settings.prompts_dir,
                output_dir=self.settings.output_dir,
                max_tokens=self.settings.max_tokens,
                corpus_service=self._corpus_service,
                memory_service=self.memory_service,
                diagnostic_context_audit=self.settings.diagnostic_context_audit_prompt,
                org_journal_dir=self.settings.org_journal_dir,
            )
            logger.info(
                "Created worker for model '%s' (agent class: %s)",
                model_tag,
                self._registry.get_model_class(agent_type).value,
            )

        return self._workers[cache_key]

    def _execute_task(self, task: ParsedTask) -> TaskResult:
        """Execute a task using the agent worker or an action.

        Args:
            task: The task to execute

        Returns:
            TaskResult with execution outcome
        """
        # Route code-engineer tasks to the Pi executor (repo + briefing, not an
        # AgentWorker or the Docker text path).
        if task.agent_type == AgentType.CODE_ENGINEER:
            return self._execute_code_task(task)

        # Route ingest tasks to FileIngestAction before agent
        if is_ingest_task(task.description):
            return self._execute_ingest(task)

        # Pre-flight: verify all input files exist before calling the agent
        if task.input_paths:
            missing = []
            for path_str in task.input_paths:
                resolved = self.context_manager._resolve_input_path(path_str)
                if resolved is None or not resolved.is_file():
                    missing.append(path_str)
            if missing:
                missing_list = ", ".join(missing)
                error_msg = (
                    f"Input file(s) not found: {missing_list}. "
                    f"Place them under {self.context_manager.inputs_dir} "
                    f"or use an absolute path."
                )
                logger.error(error_msg)
                return TaskResult(
                    task=task,
                    success=False,
                    error_message=error_msg,
                )

        # Build context for the task
        context = self.context_manager.format_for_agent(task)

        diag_dir: Path | None = None
        if self.settings.context_pipeline_diagnostic_enabled:
            if self._diagnostic_run_id is None:
                self._diagnostic_run_id = new_diagnostic_run_id()
            run_root = (
                self.settings.output_dir
                / "diagnostics"
                / "context-pipeline"
                / self._diagnostic_run_id
            )
            run_root.mkdir(parents=True, exist_ok=True)
            idx = self._diagnostic_task_seq
            self._diagnostic_task_seq += 1
            diag_dir, _ = persist_task_diagnostic_bundle(
                run_root, idx, task, context, self.settings
            )
            cap = self.settings.diagnostic_debug_context_max_chars
            snippet = (
                context
                if len(context) <= cap
                else context[:cap] + "\n[truncated]"
            )
            logger.debug(
                "Formatted context for task %s (%d chars):\n%s",
                task.task_id,
                len(context),
                snippet,
            )

        # Resolve the correct worker for this agent's model class
        worker = self._get_worker(task.agent_type)

        # Execute via router (local or Docker container)
        result = self.task_router.execute(task, context, worker=worker)

        if diag_dir is not None:
            write_task_result_artifacts(diag_dir, result)

        if result.success:
            self._capture_task_result(task, result)
            self._create_roam_wrapper(task, result)
            self._verify_citations(task, result)

        return result

    def _execute_code_task(self, task: ParsedTask) -> TaskResult:
        """Execute a code-engineer task via the Pi executor.

        Builds a briefing from the context manager, runs the executor (a stub in
        Phase 1), and captures the result to memory on success.
        """
        if self._pi_executor is None:
            msg = (
                "code-engineer task skipped: no code projects configured. "
                "Add repositories under 'code_projects' in config.yaml."
            )
            logger.warning(msg)
            return TaskResult(task=task, success=False, error_message=msg)

        briefing = self.context_manager.format_for_agent(task)
        result = self._pi_executor.execute_task(
            task,
            briefing=briefing,
            mode="implement",
        )

        if result.success:
            self._capture_task_result(task, result)

        return result

    def _execute_ingest(self, task: ParsedTask) -> TaskResult:
        """Execute file ingest action for a task, then chunk + embed into memory."""
        result = self._ingest_action.execute_from_description(
            description=task.description,
            project_id=task.project_id,
        )

        if result.success and self.memory_service and self.settings.chunk_enabled:
            self._embed_ingest_chunks(result.converted_docs, task.project_id)

        return TaskResult(
            task=task,
            success=result.success,
            output_path=result.manifest_path,
            error_message=result.error_message,
        )

    def _embed_ingest_chunks(
        self,
        converted_docs: dict,
        project_id: int | None,
    ) -> None:
        """Chunk converted documents and embed into memory."""
        from engineering_hub.memory.chunker import chunk_document

        for filename, (markdown, docling_doc) in converted_docs.items():
            try:
                chunks = chunk_document(markdown, filename, docling_doc)
                if chunks:
                    self.memory_service.capture_document(chunks, project_id=project_id)  # type: ignore[union-attr]
            except Exception as exc:
                logger.warning(f"Failed to chunk/embed {filename} (non-fatal): {exc}")

    def _init_memory_service(self) -> Optional[MemoryService]:
        """Initialise memory service. Returns None if disabled or on error."""
        if not self.settings.memory_enabled:
            logger.info("Memory service disabled in config")
            return None

        try:
            return MemoryService.from_workspace(
                workspace_dir=self.settings.workspace_dir,
                ollama_host=self.settings.ollama_host,
                ollama_model=self.settings.ollama_embed_model,
                enabled=True,
                search_k=self.settings.memory_search_k,
                search_threshold=self.settings.memory_search_threshold,
            )
        except Exception as e:
            logger.warning(f"Memory service init failed (non-fatal): {e}")
            return None

    def _capture_task_result(self, task: ParsedTask, result: TaskResult) -> None:
        """
        Store agent output as a memory after successful task completion.

        Two entries are written:
        1. The full agent response (for semantic retrieval of detailed findings).
        2. A short task summary (for 'what did I work on' style queries).
        """
        if self.memory_service is None or not result.success:
            return

        proj_tag = f"project_{task.project_id}" if task.project_id else "no_project"
        base_tags = [task.agent, proj_tag]

        if result.agent_response:
            self.memory_service.capture(
                content=result.agent_response,
                source="task_output",
                project_id=task.project_id,
                agent=task.agent,
                tags=base_tags,
            )

        summary = f"@{task.agent} completed: {task.description}"
        if result.output_path:
            summary += f"\nOutput: {result.output_path}"
        if task.project_id:
            summary += f"\nProject: {task.project_id}"

        self.memory_service.capture(
            content=summary,
            source="task_output",
            project_id=task.project_id,
            agent=task.agent,
            tags=base_tags + ["summary"],
        )

    def _create_roam_wrapper(self, task: ParsedTask, result: TaskResult) -> None:
        """Create a lightweight .org file in the roam directory that links to
        the agent output, giving it a presence in the org-roam graph."""
        if not self.settings.roam_wrappers_enabled:
            return
        if not result.output_path:
            return

        import uuid
        from datetime import datetime

        output_path = Path(result.output_path)
        node_id = str(uuid.uuid4())
        timestamp = datetime.now().strftime("%Y-%m-%d %a %H:%M")
        date_prefix = datetime.now().strftime("%Y%m%d%H%M%S")

        slug = "".join(
            c if c.isalnum() or c == "-" else "-"
            for c in task.description[:40].lower()
        ).strip("-")
        slug = "-".join(filter(None, slug.split("-")))

        wrapper_dir = self.settings.workspace_dir
        wrapper_path = wrapper_dir / f"{date_prefix}-{slug}.org"

        proj_tag = f":project-{task.project_id}:" if task.project_id else ""
        tags = f":engineering:{task.agent}:{proj_tag}"

        journal_ref = (
            f"[[file:{task.journal_date}.org][{task.journal_date}]]"
            if task.journal_date
            else "n/a"
        )

        content = (
            f":PROPERTIES:\n"
            f":ID: {node_id}\n"
            f":END:\n"
            f"#+title: {task.agent}: {task.description[:60]}\n"
            f"#+filetags: {tags}\n"
            f"#+created: [{timestamp}]\n"
            f"\n"
            f"* Output\n"
            f"\n"
            f"Agent output: [[file:{output_path}]]\n"
            f"\n"
            f"* Task context\n"
            f"\n"
            f"- Agent: ={task.agent}=\n"
            f"- Project: {task.project_id or 'none'}\n"
            f"- Journal: {journal_ref}\n"
            f"- Description: {task.description}\n"
        )

        try:
            wrapper_path.write_text(content, encoding="utf-8")
            logger.info(f"Roam wrapper: {wrapper_path.name}")
        except OSError as e:
            logger.warning(f"Failed to write roam wrapper: {e}")

    def _verify_citations(self, task: ParsedTask, result: TaskResult) -> None:
        """Run citation verification on a successful agent response.

        Parses [SOURCE:] and [PARAMETRIC:] tags from the agent output,
        cross-checks each source against the retrieval audit log and corpus
        database, and writes the verification report to:
          1. The org journal (via ``append_message``).
          2. A ``.citations.md`` sidecar file alongside the output document.

        No-ops silently when the verifier is not configured or when the
        result has no agent response.
        """
        if self._citation_verifier is None:
            return
        if not result.agent_response:
            return

        try:
            citation_results = self._citation_verifier.verify_output(
                output_text=result.agent_response,
                task_id=task.task_id,
            )
            parametric_count = self._citation_verifier.count_parametric_claims(
                result.agent_response
            )
            report = self._citation_verifier.format_verification_report(
                citation_results,
                parametric_count=parametric_count,
            )

            self.notes_manager.append_message(
                agent=task.agent,
                content=report,
            )

            if result.output_path:
                sidecar = Path(result.output_path).with_suffix(".citations.md")
                try:
                    sidecar.write_text(report, encoding="utf-8")
                except OSError as exc:
                    logger.warning("Could not write citations sidecar: %s", exc)

            verified = sum(1 for r in citation_results if r.status == "VERIFIED")
            total = len(citation_results)
            logger.info(
                "Citation verification: %d/%d verified, %d parametric — %s",
                verified,
                total,
                parametric_count,
                task.description[:50],
            )
        except Exception as exc:
            logger.warning("Citation verification failed (non-fatal): %s", exc)

    def _capture_journal_entries(self) -> None:
        """Backfill recent journal entries into memory.

        Reads daily .org files from the context lookback window and captures
        any section content that hasn't been stored yet (based on the
        latest journal_entry timestamp in memory).

        Legacy: off unless ``memory.capture_journal: true``. Journals are read
        from the org files through vault.db (search_vault, vault_ MCP tools).
        """
        if self.memory_service is None:
            return
        if not getattr(self.settings, "memory_capture_journal", False):
            return
        if not self.settings.use_org_mode:
            return

        from engineering_hub.notes.weekly_reader import OrgJournalReader

        reader = OrgJournalReader(self.settings.org_journal_dir)
        entries = reader.collect_week(days=self.settings.org_context_lookback_days)

        if not entries:
            return

        latest = self.memory_service.db.get_latest_created_at("journal_entry")

        captured = 0
        for entry in entries:
            entry_date = entry.date.isoformat()

            if latest and entry_date < latest[:10]:
                continue

            for heading, body in entry.sections.items():
                body_stripped = body.strip()
                if not body_stripped or len(body_stripped) < 20:
                    continue

                if heading in self.settings.org_task_sections:
                    continue

                content = f"[{entry_date}] {heading}\n{body_stripped}"
                self.memory_service.capture(
                    content=content,
                    source="journal_entry",
                    tags=[f"journal_{entry_date}", heading.lower().replace(" ", "_")],
                )
                captured += 1

        if captured:
            logger.info(f"Captured {captured} journal entries into memory")

    def _on_notes_changed(self) -> None:
        """Called when the shared notes file changes."""
        logger.debug("Notes file changed, checking for pending tasks")
        self.dispatcher.check_for_pending_tasks()

    def start(self) -> None:
        """Start the orchestrator."""
        logger.info("Starting Engineering Hub orchestrator...")

        # Validate notes file / journal dir exists
        if not self.notes_manager.file_exists():
            notes_display = (
                self.settings.org_journal_dir
                if self.settings.use_org_mode
                else self.settings.notes_file
            )
            raise FileNotFoundError(
                f"Notes path not found: {notes_display}\n"
                "Create the file/directory or check your configuration."
            )

        # Test Claude API connection
        if not self.agent_worker.test_connection():
            logger.warning("Claude API connection test failed - tasks may fail")

        # Start dispatcher worker
        self.dispatcher.start_worker()

        # Check for any pending tasks
        self.dispatcher.check_for_pending_tasks()

        # Start file watcher
        self.watcher.start()

        watch_path = (
            self.settings.org_journal_dir
            if self.settings.use_org_mode
            else self.settings.notes_file
        )
        logger.info("Orchestrator started successfully")
        logger.info(f"Watching: {watch_path}")
        logger.info(f"Outputs: {self.settings.output_dir}")

    def stop(self) -> None:
        """Stop the orchestrator gracefully."""
        logger.info("Stopping orchestrator...")

        # Stop file watcher
        self.watcher.stop()

        # Stop dispatcher
        self.dispatcher.stop_worker()

        self._shutdown_event.set()
        logger.info("Orchestrator stopped")

    def run(self) -> None:
        """Run the orchestrator until shutdown signal."""
        # Set up signal handlers
        def signal_handler(signum, frame):
            logger.info(f"Received signal {signum}, shutting down...")
            self.stop()
            sys.exit(0)

        signal.signal(signal.SIGINT, signal_handler)
        signal.signal(signal.SIGTERM, signal_handler)

        # Start and wait
        self.start()
        self.dispatcher.note_idle_if_waiting()

        try:
            # Wait for shutdown
            while not self._shutdown_event.is_set():
                self._shutdown_event.wait(timeout=1.0)
        except KeyboardInterrupt:
            pass
        finally:
            self.stop()

    def process_pending_now(self) -> list[TaskResult]:
        """Process all pending tasks immediately (synchronous).

        Useful for one-shot processing without file watching.

        Returns:
            List of task results
        """
        results = []
        pending = self.notes_manager.get_pending_tasks()
        if not pending:
            herdr_status.report("idle", "watching", agent="orchestrator")

        for task in pending:
            logger.info(f"Processing: @{task.agent} - {task.description[:50]}")
            herdr_status.report(
                "working",
                herdr_status.format_task_message(task.agent, task.description),
                agent="orchestrator",
            )
            success = False
            error_message: str | None = None
            try:
                self.notes_manager.mark_task_in_progress(task)

                result = self._execute_task(task)
                results.append(result)

                if result.success:
                    self.notes_manager.mark_task_completed(task)
                    self.notes_manager.record_task_result(
                        task,
                        success=True,
                        output_path=result.output_path,
                    )
                    success = True
                else:
                    self.notes_manager.mark_task_blocked(task, result.error_message)
                    self.notes_manager.record_task_result(
                        task,
                        success=False,
                        error_message=result.error_message,
                    )
                    error_message = result.error_message
            except Exception:
                herdr_status.report(
                    "idle",
                    "task failed: unexpected error",
                    agent="orchestrator",
                )
                raise
            else:
                if success:
                    herdr_status.report("idle", "watching", agent="orchestrator")
                else:
                    detail = (error_message or "task failed").strip() or "task failed"
                    herdr_status.report(
                        "idle",
                        f"task failed: {detail}",
                        agent="orchestrator",
                    )

        self._capture_journal_entries()
        return results

    def status(self) -> dict:
        """Get current orchestrator status.

        Returns:
            Status dictionary
        """
        pending = self.notes_manager.get_pending_tasks()
        in_progress = self.notes_manager.get_tasks_by_status(TaskStatus.IN_PROGRESS)

        status = {
            "watcher_running": self.watcher.is_running,
            "dispatcher_running": self.dispatcher.is_running,
            "queue_size": self.dispatcher.queue_size,
            "pending_tasks": len(pending),
            "in_progress_tasks": len(in_progress),
            "notes_file": str(self.settings.notes_file),
            "output_dir": str(self.settings.output_dir),
            "memory_enabled": self.memory_service is not None,
            "docker_enabled": self.task_router.is_containerised,
        }

        if self.memory_service is not None:
            status["memory_stats"] = self.memory_service.get_stats()

        docker_info = self.task_router.docker_status()
        if docker_info:
            status["docker"] = docker_info

        return status
