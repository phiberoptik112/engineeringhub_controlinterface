"""Read-only model of the org-roam vault.

The vault package parses every ``.org`` file under the roam root into nodes,
headings, tags and links, resolves those links into a note-level graph, and
builds health metrics and bounded review contexts on top of it.

Notes are edited only through :mod:`engineering_hub.vault.writer`, which checks
every change against :mod:`engineering_hub.vault.policy` (the same rules
``vault check`` applies to pull requests).  Reviews are written as proposal
files under the workspace ``outputs/`` tree for a human to accept or reject.
"""

from engineering_hub.vault.health import (
    VaultHealth,
    compute_health,
    render_health_markdown,
    save_snapshot,
)
from engineering_hub.vault.index import (
    Heading,
    Link,
    Mention,
    OrgNote,
    VaultIndex,
)
from engineering_hub.vault.review import (
    ReviewContext,
    ReviewResult,
    Suggestion,
    build_review_context,
    parse_review_response,
    run_review,
    write_review,
)

__all__ = [
    "Heading",
    "Link",
    "Mention",
    "OrgNote",
    "ReviewContext",
    "ReviewResult",
    "Suggestion",
    "VaultHealth",
    "VaultIndex",
    "build_review_context",
    "compute_health",
    "parse_review_response",
    "render_health_markdown",
    "run_review",
    "save_snapshot",
    "write_review",
]
