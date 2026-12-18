"""Report agent lifecycle to Herdr when running inside a Herdr pane.

Calls ``herdr pane report-agent`` over Herdr's socket. The call is a no-op
unless ``HERDR_ENV=1`` and both ``HERDR_BIN_PATH`` and ``HERDR_PANE_ID`` are
set. Failures are logged and never raised into the caller.

``done`` and ``error`` are intentionally unsupported. Those states stay
visible until the pane is seen, which is wrong for a long-lived chat or a
watcher that returns to waiting.
"""

from __future__ import annotations

import logging
import os
import subprocess
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager

logger = logging.getLogger(__name__)

SOURCE = "engineering-hub"
_VALID_STATES = frozenset({"idle", "working", "blocked"})
_MESSAGE_LIMIT = 200

_lock = threading.Lock()
_seq = 0
_agent = "journaler"
_resume_argv: list[str] | None = None
_session_id_provider: Callable[[], str | None] | None = None


def enabled() -> bool:
    """Return True when this process was launched inside a Herdr pane."""
    return (
        os.environ.get("HERDR_ENV") == "1"
        and bool(os.environ.get("HERDR_BIN_PATH"))
        and bool(os.environ.get("HERDR_PANE_ID"))
    )


def configure(
    *,
    agent: str | None = None,
    resume_argv: list[str] | None = None,
    session_id_provider: Callable[[], str | None] | None = None,
) -> None:
    """Set the default agent name, resume command, and session id provider.

    ``resume_argv`` and ``session_id_provider`` replace the previous values,
    including clearing them when ``None`` is passed. ``agent`` is left
    unchanged when omitted.
    """
    global _agent, _resume_argv, _session_id_provider
    with _lock:
        if agent is not None:
            cleaned = agent.strip()
            if cleaned:
                _agent = cleaned
        _resume_argv = [str(part) for part in resume_argv] if resume_argv else None
        _session_id_provider = session_id_provider


def format_task_message(agent_name: str, description: str) -> str:
    """One-line Herdr message for an orchestrator task."""
    desc = " ".join((description or "").split())
    if len(desc) > 80:
        desc = desc[:77] + "..."
    name = (agent_name or "agent").strip() or "agent"
    return f"@{name}: {desc}" if desc else f"@{name}"


def report(
    state: str,
    message: str = "",
    *,
    agent: str | None = None,
    resume_argv: list[str] | None = None,
    session_id: str | None = None,
) -> None:
    """Report ``idle``, ``working``, or ``blocked`` for this pane.

    ``resume_argv`` and ``session_id`` override the configured defaults for
    this call. A missing Herdr environment or a failed subprocess returns
    without raising.
    """
    if state not in _VALID_STATES:
        logger.debug("Ignoring unsupported Herdr state %r", state)
        return
    if not enabled():
        return

    global _seq
    with _lock:
        _seq += 1
        seq = _seq
        agent_name = (agent or _agent or "journaler").strip() or "journaler"
        if resume_argv is not None:
            argv = [str(part) for part in resume_argv]
        elif _resume_argv:
            argv = list(_resume_argv)
        else:
            argv = None
        provider = _session_id_provider
        bin_path = os.environ.get("HERDR_BIN_PATH", "")
        pane_id = os.environ.get("HERDR_PANE_ID", "")

    if not bin_path or not pane_id:
        return

    if session_id is not None:
        session = session_id.strip() or None
    else:
        session = _call_session_provider(provider)

    cmd = [
        bin_path,
        "pane",
        "report-agent",
        pane_id,
        "--source",
        SOURCE,
        "--agent",
        agent_name,
        "--state",
        state,
        "--seq",
        str(seq),
    ]
    cleaned = _clean_message(message)
    if cleaned:
        cmd.extend(["--message", cleaned])
    if session:
        cmd.extend(["--agent-session-id", session])
    if argv:
        cmd.append("--")
        cmd.extend(argv)

    try:
        subprocess.run(
            cmd,
            check=False,
            timeout=2.0,
            stdin=subprocess.DEVNULL,
            capture_output=True,
        )
    except Exception:
        logger.debug("Herdr status report failed", exc_info=True)


@contextmanager
def span(
    state: str,
    message: str = "",
    *,
    agent: str | None = None,
) -> Iterator[None]:
    """Report ``state`` on enter and ``idle`` on exit, including on error."""
    report(state, message, agent=agent)
    try:
        yield
    finally:
        report("idle", agent=agent)


def _clean_message(message: str) -> str:
    text = " ".join((message or "").split())
    if len(text) > _MESSAGE_LIMIT:
        return text[: _MESSAGE_LIMIT - 3] + "..."
    return text


def _call_session_provider(
    provider: Callable[[], str | None] | None,
) -> str | None:
    if provider is None:
        return None
    try:
        value = provider()
    except Exception:
        logger.debug("Herdr session id provider failed", exc_info=True)
        return None
    if value is None:
        return None
    text = str(value).strip()
    return text or None
