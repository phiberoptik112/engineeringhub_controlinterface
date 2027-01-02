# Engineering Hub Control Interface

A persistent, agent-first workspace enabling collaboration between engineers and AI agents on technical projects. Designed for acoustic engineering consulting workflows, connecting to a Django backend (consultingmanager) via REST API.

## Overview

Engineering Hub provides two complementary modes of AI collaboration:

1. **Orchestrator** (task-driven) -- watches your org-roam **daily journal** and the Journaler-owned **`pending-tasks.org`** queue for `@agent:` task lines, dispatches work to specialized agents via Claude API, local MLX models, or an Ollama server, and writes results back to the workspace. Optionally runs agent tasks in **Docker containers** for isolation.
2. **Journaler** (ambient) -- a persistent daemon that runs a local ~32B model via MLX, continuously monitors your org-roam workspace, delivers morning briefings, and responds to ad-hoc questions through **`engineering-hub journaler chat`** (readline), **`engineering-hub journaler tui`** (full-screen Textual interface with sidebar navigation and quick context loading), and an **HTTP** chat endpoint when the daemon is running.

They coexist cleanly: the Orchestrator processes explicit tasks while the Journaler maintains ambient awareness. The Journaler can read the full org-roam workspace, write to daily journals and roam nodes via slash commands where appropriate, and **delegate agent work** using **`/agent`**, **natural-language turns** (in **immediate** mode), or an **overnight queue** (`/queue`, `/tasks`) that writes only to **`pending-tasks.org`** — not to your daily journal. Delegation uses local MLX or Claude API execution.

### Key Features

- **Org-roam Integration**: Tasks live in daily `.org` journal files using `- [ ] @agent:` syntax, and optionally in **`.journaler/pending-tasks.org`** (Journaler queue) under `* Pending Agent Tasks`
- **Specialized Agents**: Research, technical-writer, standards-checker, and more with domain expertise
- **Django Integration**: Pulls project context, standards, and files from the consultingmanager API
- **File Watching**: Monitors workspace for changes and automatically dispatches agent tasks
- **Local MLX Models**: Run agents on Apple Silicon via `mlx-lm` with HuggingFace model IDs
- **Ollama Backend**: Use Ollama for agent generation — works on any platform and inside Docker containers
- **Docker Containers**: Isolate agent task execution in ephemeral containers with resource limits and network controls
- **Journaler Daemon**: Always-on ambient listener with morning briefings, HTTP chat, and Slack integration — optional **model profiles**, Qwen3 **thinking mode**, CLI `--profile` / `--model`, and **`/model`** to switch checkpoints without losing chat history
- **Agent Delegation**: **`journaler chat`** and the daemon’s HTTP `/chat` both use the same setup: an **AgentDelegator**, YAML **skills** summaries injected into the system prompt (personas, when-to-use hints, examples), and **`/agent`** / **`/skills`** slash commands — execution is local MLX or Claude API, selectable per-command via `journaler.agent_backend` and `--backend`
- **Task planner & overnight queue**: **`/queue`** and **`/tasks`** manage proposals and commits to **`pending-tasks.org`**; **`journaler.default_task_mode`** chooses **immediate** (inline / classifier-driven delegation) vs **propose** (`DISPATCH:` + confirmation). Morning briefings include a short summary of recent queue activity when present
- **Skills System**: Extensible `skills/` directory of YAML files defines each agent personality's capabilities; drop a new `.yaml` to add a delegation skill without code changes
- **Report Drafting Pipeline**: `/pipeline draft-section` chains technical-writer → standards-checker (loop-back) → technical-reviewer → latex-writer into a single command; receives pre-computed result tables from external scripts and produces a reviewed LaTeX section artifact — no calculation inside the pipeline
- **TUI Mode**: Full-screen Textual interface (`journaler tui`) with sidebar category navigation, clickable command cards, fuzzy command palette (`Ctrl+P`), and quick context loading panel (`Ctrl+L`) for journals, briefings, project notes, and prompt histories
- **Context Management**: Token-aware conversation history with automatic compression, topic-shift archival, end-of-day reset, and manual `/clear` controls — keeps the local model coherent across a full workday
- **Org-Roam Write Skill**: Journaler chat can write properly-formatted org-roam files — add TODOs, mark tasks done, append notes to today's journal (`/note`), set a session target on any roam note (`/open`), append under a heading there (`/edit`), search by title (`/find`), and create new nodes — via slash commands
- **Journaler Export**: CLI `journaler export` reads the persisted chat transcript (`conversation.jsonl`) and writes org-roam-friendly output to **stdout** by default (raw per-turn org, optional MLX **summary + open TODOs**); use `--note`, `--find-title`, `-o`, or `--new-node` for file targets. In **`journaler chat`**, bare **`/export`** writes under **`conversation_exports/`** in the configured org-roam root unless you pass one of those targets.
- **Zettelkasten Proposals**: Mine marked daily-journal ideas (`#idea`, `#extract`, `TODO extract`) into reviewable atomic-note proposal buffers, suggest conservative related links from memory, and apply approved notes into org-roam
- **Context File Loading**: Inject files or directories into the Journaler's live context (`/load`), switch into one-document technical-writing focus mode (`/focus`), or persist files into the memory store (`engineering-hub load`)
- **Vector Memory**: Local semantic memory (`memory.db`) with Ollama embeddings for past-task and ingest retrieval
- **PDF Reference Corpus**: Optional ingested reference corpus (`corpus.db` from **libraryfiles-corpus**) injected as RAG into **Journaler chat** turns and **Orchestrator** agent tasks (separate from workspace memory)
- **Context pipeline diagnostic**: Opt-in **`engineering-hub diagnostic context-pipeline`** command (and matching config/env flags) persist full formatted agent context, heuristic checklists, optional corpus audit excerpts, and agent outputs under `outputs/diagnostics/context-pipeline/<run_id>/` — see [diagnostics/RUNBOOK.md](diagnostics/RUNBOOK.md)

## Requirements

- Python 3.11+
- Access to Anthropic API (Claude), a local MLX model on Apple Silicon, or an Ollama server
- [Textual](https://textual.textualize.io/) ≥ 3.0 (installed automatically with `pip install -e .`)
- Django consultingmanager backend (optional, for full project context)
- Ollama with `nomic-embed-text` (optional, for memory/embeddings and PDF corpus query embeddings; also serves as a generation backend)
- **libraryfiles-corpus** (optional, `pip install -e …`) plus a built `corpus.db` when using PDF reference RAG
- Docker (optional, for containerised agent execution)

## Quick Start

### 1. Clone and Initialize

```bash
git clone <repository-url>
cd engineeringhub_controlinterface
source init.sh
```

### 2. Install Dependencies

```bash
# Core installation
pip install -e '.[dev]'

# For local MLX model support (Apple Silicon)
pip install -e '.[mlx]'
```

### 3. Configure

Copy the example configuration and add your API keys:

```bash
cp config/config.example.yaml config/config.yaml
```

Or set environment variables:

```bash
export ENGINEERING_HUB_ANTHROPIC_API_KEY="your-key-here"
export ENGINEERING_HUB_DJANGO_API_TOKEN="your-token-here"
```

### 4. Run the Orchestrator

```bash
# Start the task-driven orchestrator (watches for @agent: tasks)
engineering-hub start

# Or process pending tasks once and exit
engineering-hub run-once

# Context pipeline diagnostic (synthetic tasks from YAML; persists context + optional LLM output)
engineering-hub diagnostic context-pipeline --dry-run-context-only -v   # no model calls
engineering-hub diagnostic context-pipeline -v                          # full run (needs llm_provider + credentials)
```

### 5. Run the Journaler

```bash
# Pre-download the model to local HF cache before first use (~17GB for default 4-bit)
engineering-hub journaler download

# Start the ambient listener daemon
engineering-hub journaler start

# Interactive chat (loads model, no daemon)
engineering-hub journaler chat

# Full-screen TUI with sidebar navigation, command menus, and quick context loading
engineering-hub journaler tui

# Generate a morning briefing on demand
engineering-hub journaler briefing

# View the latest briefing
engineering-hub journaler briefing --latest

# Generate a Topics Discussion Briefing (multi-persona roundtable)
engineering-hub journaler briefing --discussion

# View the latest discussion briefing
engineering-hub journaler briefing --latest-discussion

# Run the Coordination Analyst scan on recent journal context
engineering-hub journaler briefing --coordination-scan

# Generate today's daily summary now (reads conversation.jsonl, writes daily_summaries/)
engineering-hub journaler summarize

# Check daemon status
engineering-hub journaler status

# Run a single org-roam scan
engineering-hub journaler scan

# Clear conversation history (soft — keeps context snapshot)
engineering-hub journaler clear

# Compress history into a summary, then clear
engineering-hub journaler clear --summarize

# Full reset: clear conversation + wipe scan state
engineering-hub journaler clear --hard

# Export chat transcript to org (default: stdout; source: .journaler/conversation.jsonl)
engineering-hub journaler export
engineering-hub journaler export -o ~/org-roam/exports/chat.org
engineering-hub journaler export --jsonl .journaler/conversation.jsonl --note ~/org-roam/20260212-project.org
engineering-hub journaler export --find-title "Phase B" --heading "Journaler capture"
engineering-hub journaler export --new-node "Chat export 2026-04-06"
engineering-hub journaler export --summarize --note ~/org-roam/my-note.org   # loads MLX; emits * Summary and * Open TODOs

# Same export from an active `journaler chat` session (shell-like quoting for paths/titles), e.g.:
#   /export
#   /export -o ~/org-roam/exports/chat.org
#   /export --summarize --note ~/org-roam/my-note.org --heading "Journaler capture"
#   /export --help

# Pick a named profile or HF id (applies to start, chat, briefing, download, export --summarize)
engineering-hub journaler --profile reasoning chat
engineering-hub journaler --model mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit start

# Run the report drafting pipeline for one section (no model needed for gathering)
engineering-hub journaler pipeline draft-section \
  --section "6.0 Noise Impacts" --project 42 --backend claude
engineering-hub journaler pipeline draft-section \
  --section "3.0 Existing Conditions" --project 42 --loop-limit 3
```

`journaler download` uses the same resolution rules as the other subcommands, so run it with `--profile` / `--model` if you want to prefetch a non-default checkpoint.

`journaler export --summarize` loads the Journaler MLX model once (same `--profile` / `--model` flags as other journaler commands). Raw export does not load a model.

In **`journaler chat`**, **`/export`** uses the same export pipeline as the CLI; if you do not pass `-o`, `--note`, `--new-node`, or `--find-title`, it writes a new org-roam node under **`conversation_exports/`** at the root of your configured org-roam tree (the parent of `journal.org_journal_dir`). Use `-o` or **`--new-node`** when you want a different path or title.

### 6. Load Files into Context

**In a live `journaler chat` session** — use slash commands to inject file content into the model’s context, delegate to agents, and export the transcript:

```
/load path/to/file.md           Load a single file
/load "/path/with spaces/file.docx"  Paths with spaces (quotes optional)
/load path/to/dir/              Load all supported files in a directory
/load path/to/dir/ -r           Load recursively
/load_recent                    Load the most recently created files across the workspace (default 5)
/load_recent 10 --days 7        Load up to 10 files created in the last 7 days
/load_recent --list             Preview recent files without loading them
/load_browse                    Choose org-roam or system, then pick files (same picker)
/files                          List currently loaded files (with sizes)
/files clear                    Remove all loaded files from context
/focus path/to/draft.md         Focus chat on one technical document only
/focus status                   Show active focus document and output target
/focus output path/to/out.md    Set the intended edited-output path
/focus off                      Leave focus mode and clear focus-mode turn history
/export                         Export transcript to `<org-roam>/conversation_exports/` (see below)
/export -o ~/path/to/out.org    Same flags as `engineering-hub journaler export`
/export --help                  Full `/export` flag list
/agent technical-writer ...     Delegate inline (see Agent Delegation below)
/agent_browse                   Browse and pick an agent skill interactively
/tasks …                        Overnight queue: list, confirm, commit, rollback (see below)
/queue <description>            Propose one task for the queue (then /tasks confirm && commit)
/history <query>                Retrieve prior chat excerpts from conversation logs
/history --agent panning-for-gold <query>
                                Have an agent review retrieved chat history
/skills                         List delegation skills / personas from skills/*.yaml
/open today                     Set /edit target to today's journal (or /open <path>, /open <title>)
/edit_browse                    Browse org-roam files to set /edit target
/edit Section :: body text      Append under a heading in the file opened with /open
/zettel propose                 Create reviewable atomic-note proposals from marked journals
/zettel apply path/to/batch.json Apply approved Zettelkasten proposals into org-roam
/help                           Show all slash commands
```

`/load_browse` first asks whether to browse org-roam or the system. System browse is the same directory picker, starting at your home folder, and `..` walks up to `/`. Hidden folders and supported dotfiles are listed, with size and date columns. Inside the org-roam browser, `/` still searches supported files under your home directory.

`/load_recent [N] [--days D] [--list]` scans the whole workspace — the org-roam tree, agent `outputs/`, the `.journaler` state directory, `inputs/`, conversation exports, and zettelkasten proposals — ranks files by creation time (`st_birthtime`, falling back to mtime), and auto-loads the top `N` (default `journaler.load_recent_max_files`, 5) using the same per-file budget as `/load`. Pass `--list` to preview the ranked files without loading. Defaults are configurable via `journaler.load_recent_max_files`, `journaler.load_recent_days`, and `journaler.load_recent_roots`.

Supported extensions: `.md`, `.txt`, `.org`, `.py`, `.yaml`, `.yml`, `.json`, `.tex`, `.csv`, `.toml`, `.rst`, `.docx`, `.pdf` (DOCX and PDF are converted to markdown for context). PDF/DOCX conversion uses Docling when the optional `[docling]` extra is installed (better tables/layout, and OCR via `[docling-ocrmac]` for scanned PDFs), otherwise it falls back to `pypdf`/`python-docx`; a scanned/image-only PDF with no extractable text is rejected with a hint to install the OCR extra. Each `/load` is capped from your `journaler.model_context_window`, current conversation/history usage, and optional `journaler.load_*` keys in config (documented under **Journaler → Configuration** below). Oversized files are truncated with a notice. Directory loads share one remaining budget across files (recomputed after each file). Loaded files appear in the model's system prompt on every turn, count toward `/budget` and context pressure, and are cleared when the session ends.

`/focus <path>` is stricter than `/load`: it clears the in-memory chat history for the session, disables ambient Journaler context, corpus RAG, past-session retrieval, and natural-language auto-delegation, and uses only the focused document plus new focus-mode turns as context. This is intended for technical-writing passes where the goal is an edited document. Explicit `/agent technical-writer ...` still works while focus mode is active; the focused document is passed as the primary agent context. If the focused file is an org-roam `.org` note under the roam root, Journaler also sets it as the `/edit` target.

**From the command line** — persist files into the long-term memory store for semantic search:

```bash
# Load a single file
engineering-hub load path/to/notes.md

# Load an entire directory
engineering-hub load path/to/dir/ --recursive

# Associate with a project and tag
engineering-hub load path/to/report.pdf --project 42 --tag review
```

Files loaded this way are captured via `MemoryService` and are searchable by all agents through normal semantic retrieval.

### 7. Vault Health and Note Review

Two read-only commands look at the org-roam tree (the parent of `journal.org_journal_dir`, or `--roam-dir`). Neither edits a note.

```bash
# Link-graph health: orphans, hubs, dead id: links, unresolved roam: links,
# unlinked mentions of note titles/aliases, journal link rate by month, large notes
engineering-hub vault health
engineering-hub vault health --json health.json --save   # --save keeps a dated snapshot in .journaler/vault_health/

# Ask the configured LLM to review one note (path, ID, title or alias)
engineering-hub vault review consultant_manager
engineering-hub vault review "LVT_alert_system_consulting" --heading "Open questions"
engineering-hub vault review big_note --part 3            # notes over the budget are split at headings
engineering-hub vault review big_note --all-parts         # one model call per part
engineering-hub vault review consultant_manager --dry-run --prompt-out /tmp/prompt.txt
```

`vault review` sends the note (or one heading or part of it), its linked notes' opening lines, the unlinked mentions the index found, and a catalogue of linkable notes, sized to `--max-context-tokens` (default 12000, enough for a local model). The model answers in JSON with suggestions of six kinds: `add_link`, `add_tag`, `add_alias`, `split`, `stale` and `fix`. Linkable notes get short labels (`N1`, `N2`, ...) instead of their long IDs, which local models miscopy. Links to unknown labels, links that are already there and duplicate tags or aliases are dropped before anything is written. The result goes to `outputs/note-reviews/<timestamp>-<note>.org` with a JSON sidecar. The review file has no `:ID:`, so org-roam does not index it, and each link suggestion carries a paste-ready `[[id:...][Title]]`. Edit the system prompt in `prompts/note-reviewer.txt`.

### 8. Post-mortems for Interviews, Reports and Milestones

`vault postmortem` captures a structured debrief as an org-roam note, then looks across your debriefs and the journal entries around them for patterns you can't see from up close. It never edits an existing note: `new` writes a new file and refuses to overwrite, and `draft` and `patterns` write to `outputs/`.

```bash
# Before the event: write a stub with a future date, so `due` can nudge you afterwards
engineering-hub vault postmortem new "Widget call with Jesse" --date 2026-12-11 \
    --org Widget --keyword Jesse --quick
# Kinds: interview (default), presentation, report, milestone, project, other
engineering-hub vault postmortem new "Q4 report submission" --kind report --date 2026-12-20 \
    --link 20251119-sesame_interview_dsp_review

# What's still open: past events with empty sections, or an outcome still "pending" after 14 days
engineering-hub vault postmortem list
engineering-hub vault postmortem due --outcome-after-days 14   # exit code 3 when something is due

# Backfill an old event: the LLM drafts a debrief from journal entries around the date.
# Prep notes given with --prep are summarised by heading size (prep vs. what was asked).
engineering-hub vault postmortem draft "Widget loop" --date 2025-12-18 \
    --from 2025-11-15 --to 2026-01-05 --about sesame --about jesse \
    --prep 20251119-sesame_interview_dsp_review --dry-run --prompt-out /tmp/pm.txt

# Look across all post-mortems for strengths, gaps, prep mismatches and trends
engineering-hub vault postmortem patterns --kind interview --since 2025-01-01
```

The template's sections are Context, Prep, What happened, What went well, What to improve, Prep vs. reality, Impressions, Outcome and feedback, and Next time (`--quick` keeps the six you'd fill in right after the event). Put paper notes and sketches under What happened. The note carries `#+filetags: :postmortem:<kind>:` and properties for kind, date, org, keywords, how it felt and outcome, which `patterns` reads.

Both LLM commands fit `--max-context-tokens` (default 12000) and leave `--response-tokens` (default 4000) for the answer, so a local Qwen model with thinking on still has room for the JSON. `patterns` gives each event a digest of its post-mortem plus excerpts from journals 3 days before to 7 days after that mention the org or keywords. Every quote the model cites is checked against the note it names, unverified quotes are dropped, and a pattern needs evidence from two or more events or it's reported as a single-event observation. Reports go to `outputs/postmortem-reviews/` (drafts to `outputs/postmortem-drafts/`) with a JSON sidecar, and neither file has an `:ID:`. Edit the prompts in `prompts/postmortem-patterns.txt` and `prompts/postmortem-drafter.txt`.

To make it a habit, run `due` from cron or launchd after work, for example `0 18 * * * engineering-hub vault postmortem due || osascript -e 'display notification "A post-mortem is due" with title "Engineering Hub"'`.

### 9. Link Suggestions for Unlinked Notes

`vault links suggest` proposes org-roam links for notes that have none, and writes them to a review file you tick. It never edits a note.

```bash
# The 10 newest unlinked journal notes (default), one model call each
engineering-hub vault links suggest
engineering-hub vault links suggest --since 2026-08-01 --limit 20
engineering-hub vault links suggest --kind project --kind root   # or --kind all
engineering-hub vault links suggest --note 2026-11-06            # one note, linked or not
engineering-hub vault links suggest --no-llm                     # keyword candidates only, no model
engineering-hub vault links suggest --dry-run --prompt-out /tmp/links.txt

# After ticking checkboxes in the review file
engineering-hub vault links accepted outputs/link-suggestions/20261216-181128-links.org
```

Each note goes through two steps. First, with no model, every note that has an `:ID:` (projects, references and other non-journal notes; add `--journal-targets` to allow journals) is scored against it: exact title or alias mentions, words from the target's title, shared filetags, the target's rarer tags used as words (a journal heading `LVT` for notes tagged `:lvt:`), and TF-IDF word overlap. Notes already linked in either direction are skipped. The top `--candidates` (default 12) go to the model with the note text, and the model picks at most `--max-links` (default 5), each with the phrase where the link belongs and a one-sentence reason. Anything it names that isn't a candidate is dropped, and each phrase is checked against the note.

Each call fits `--max-context-tokens` (default 8000) and leaves `--response-tokens` (default 4000) for the answer. A long note is cut to its headings and the lines most related to the candidates. On the vault as of December 2026 the largest call is about 7,900 tokens and the median under 900.

The review file goes to `outputs/link-suggestions/<timestamp>-links.org` with a JSON sidecar, is rewritten after every note so a long run keeps its progress, and has no `:ID:`. Each proposal is a checkbox with a paste-ready `[[id:...][Title]]`, the reason, and the line it belongs on. Notes without an `:ID:` are flagged, since org-roam only records links from nodes. `accepted` lists the ticked links grouped by note, skipping ones you've already pasted. Later runs skip notes an earlier run in the same folder covered (`--redo` to include them), so running it nightly works through the backlog. Edit the system prompt in `prompts/link-suggester.txt`.

### 10. Librarian: Back-references for Today's Topics

`vault librarian` reads your newest journal entries and, for each topic you wrote about, finds what your older notes already say: earlier journal days, project and reference notes, and post-mortems. It writes a short brief per topic. It never edits a note.

```bash
engineering-hub vault librarian                       # yesterday's and today's journal topics
engineering-hub vault librarian --days 7 --limit 10
engineering-hub vault librarian --since 2026-08-18 --until 2026-08-19 --redo
engineering-hub vault librarian --topic "report template converter"   # any topic, no journal needed
engineering-hub vault librarian --no-llm                # matched passages only, no model
engineering-hub vault librarian --dry-run --prompt-out /tmp/librarian.txt
```

A topic is a heading you wrote in a journal day (`** LVT` under `* Today's Notes`); text written straight under `* Thoughts` or `* Today's Notes` is a topic for that day. Sections agents write (Morning Briefing, Daily Summary, Topic Map, Topic Hints, Overnight Agent Tasks, Journaler Cross-References and similar) are skipped, and the same heading on several days is one topic. Every note is cut into heading-sized passages and scored against the topic with BM25 on the topic's most distinctive words, plus extra weight when a passage names the topic's heading, belongs to a note the topic names by title or alias, or belongs to a note the topic already links to. Journal days inside the window are left out, since the point is the past. Passages that read as decisions ("decided", "going with") or lessons ("next time", "should have", or a post-mortem's What to improve and Next time sections) are flagged.

The topic and up to `--passages` (default 8) passages go to the model in one call that fits `--max-context-tokens` (default 8000), leaving `--response-tokens` (default 4000) for the answer. The model returns a summary, which passages matter and why, decisions and lessons with exact quotes, up to three workflow suggestions, and up to two questions. Labels it invents are dropped and every quote is checked against the passage it cites. With `--no-llm` the passages are listed with their evidence and flagged lines.

Briefs go to `outputs/librarian/librarian-<timestamp>.org` with a JSON sidecar, with `[[id:...]]` links to each passage's note or heading. Topics already briefed and unchanged are skipped (`outputs/librarian/briefed.json`; `--redo` to brief them again). A short digest goes to `.journaler/librarian/<date>.md` and the Journaler adds it to its chat context, so you can ask about what came up. The director runs it every morning (`librarian` job below) and queues one report per topic that found something. Edit the system prompt in `prompts/librarian.txt`.

### 11. Vault Tools for Agents (MCP) and INDEX.md

`engineering-hub mcp-server` mounts read-only vault tools under the `vault_` namespace, so Claude Code, Claude Desktop or Cursor can query the vault directly, without grepping files:

| Tool | What it returns |
|---|---|
| `vault_context` | A markdown pack on a topic, sized to a character budget: the node, its recent journal sections newest first, passages elsewhere that name it, and a line on each linked note. For a query that isn't a node, the best-matching passages. Start here. |
| `vault_search` | Nodes ranked by hybrid search: full-text (BM25 with stemming, plus title, alias and tag matches) fused with semantic similarity. Each hit says whether it matched by `words`, `meaning` or `both`. Filters: `kind`, `since`, `tags`; `mode`: `auto`, `hybrid`, `lexical`, `semantic`. |
| `vault_passages` | The matching text itself: heading-sized passages with their node ID, section and line. Use it to answer from the notes. Same `mode` choices. |
| `vault_status` | Notes, passages, how many are embedded, and the last embedding error. |
| `vault_get` | One node by ID, path, title or alias (heading nodes too), with its text, links and backlinks. |
| `vault_neighbors` | Outgoing links and backlinks. |
| `vault_timeline` | Journal sections that link to or name a node, newest first. A `** Resonance` heading counts when "Resonance" is the node's title or alias. |
| `vault_unlinked_mentions` | Places in a note that name another node without linking it. |

Every result carries the node's org-roam ID and a ready-made `[[id:...][title]]` link. Notes covered by `llm_privacy` (private tags or folders) are always left out, because MCP callers are usually cloud models. Sections agents write (Morning Briefing, Topic Finder and the rest of the librarian's list) are skipped in search, timelines and context packs. The index refreshes itself when any `.org` file changes. The vault root is the parent of `org_journal_dir`; set `ENGINEERING_HUB_VAULT_ROOT` to override it.

Search runs on `vault.db`, a SQLite cache in `<workspace>/.journaler/vault.db` (`ENGINEERING_HUB_VAULT_DB` overrides it). It holds every file, node, alias, link and passage, with an FTS5 index over the passages. Only files whose mtime or size changed are re-read, so keeping it fresh costs milliseconds; a full build of about 500 notes takes around 0.1 s. The `.org` files remain the source of truth: deleting `vault.db` is safe, and it is rebuilt on the next call. Inspect it with `sqlite3`.

**Semantic search.** Passages are embedded locally with Ollama (`ollama.embed_model`, default `nomic-embed-text`; nothing leaves the machine), with the title and heading path in front of each passage and nomic's `search_document:` / `search_query:` prefixes. Vectors are stored in `vault.db` keyed by a hash of the passage text, so an edit re-embeds only the passages that changed, and vectors survive cache rebuilds. The MCP server embeds new passages on a background thread after each sync; `engineering-hub vault embed` does it in the foreground (about 25 s for 3,000 passages). Until passages are embedded, or when Ollama isn't running, `auto` search is plain full-text. Matches below a cosine of 0.62 are dropped, which keeps unrelated queries from returning noise. Set `ENGINEERING_HUB_VAULT_EMBED=0` to turn semantic search off.

**Agents.** Orchestrator agents that have `search_memory` also get `search_vault`, which returns hybrid-search passages from the vault (private notes excluded). Journal sections are no longer copied into `memory.db`; set `memory.capture_journal: true` to bring that back.

Claude Code: `claude mcp add engineering-brain -- /path/to/.venv/bin/engineering-hub mcp-server`.

For agents that only have the repository, write a flat node table they can grep:

```bash
engineering-hub vault export-index            # writes <roam-dir>/INDEX.md
engineering-hub vault export-index --check    # CI: exit 1 if INDEX.md is stale
engineering-hub vault export-index --out -    # stdout
```

From a shell (same ranking and privacy rules as the MCP tools):

```bash
engineering-hub vault search "thiele small"              # ranked nodes with snippets
engineering-hub vault search "roll-off" --passages --json  # passage text, for scripts
engineering-hub vault search "quiet fan" --mode semantic  # meaning only
engineering-hub vault embed                              # embed new passages (local Ollama)
engineering-hub vault db                                 # sync vault.db and show its counts
engineering-hub vault db --rebuild                       # drop and rebuild it
```

The same API is available in Python as `engineering_hub.vault.access.VaultAccess` (pass `db_path=` to use the on-disk cache; without it the cache lives in memory).

#### Discussions: `@discuss`

Write a question in a journal or project note, on its own line:

```org
@discuss Widget: is the coupling loss worth measuring again?
@discuss Widget (sam, nora): which model would you trust here?
@discuss Widget (deep): what would a second version look like?
@discuss Widget (panel): is this worth another year?
```

A talk starts small, like asking a colleague. One persona (from `personas/`) reads the topic's home note, recent journal passages and the best keyword matches, and answers you. A second reads that answer and speaks only to disagree or to add something you would act on; otherwise the note says they had nothing to add. The note links the passages cited and lists claims your notes don't back up.

The full panel comes in when the two disagree, when you write `(panel)` or name three people, or for a whole run with `--panel` (`panel: true` on the nightly job). On a disagreement a third person joins, unless you chose the people. Everyone then responds to the others, and a wrap-up lists agreements, disagreements, questions for you and next steps.

When someone technical takes part, a separate call looks for wrong physics, math and standards, and the note lists the possible errors it found: first in a panel, after the talk in a small one, which shows the top three and says how many there were. Both checks are made by the model too, and a small local model often gets them wrong, so treat a discussion as opinions to test, not as findings.

Without names, the model says what kind of help the question asks for (`technical`, `software`, `design`, `creative`, `communication` or `planning`), and the people are held to that through `kinds:` in their persona file. `discuss_only: true` keeps a persona out of the journaler's daily roundtable.

| Depth | Each view | Each response |
|-------|-----------|---------------|
| `short` | under 120 words | under 70 |
| `standard` (default) | under 200 | under 120 |
| `deep` | 350 to 500, with the reasoning worked through | 150 to 250 |

Set it for one question with `(deep)`, which its later rounds keep, for a run with `--depth`, or for the nightly job with `depth:`. Models treat the word limits as a guide.

```bash
engineering-hub vault discuss --dry-run   # what would run, and on which model
engineering-hub vault discuss             # run now (the director also does this nightly)
engineering-hub director accept 3f2a      # create discussions/<date>-<topic>_<key>.org
```

- **Reply** under `Your reply` in the note, or in a journal passage that links to it. The next run adds a round, again through the queue. The same people answer; start a line with a name (`Nora, what about the seal?`) to turn to that person first, or write `(panel)` for everyone.
- **Privacy:** with local labels on, a cloud model gets cleared passages only. If your question or reply is not cleared, that round runs on the local labelling model with the full notes. A new note made that way is tagged `private`, which keeps it from cloud models for good.
- A question runs once. Editing it makes it a new question; `--redo` runs the ones you rejected. A small round is about 4 to 6 model calls, a panel 7 to 11.
- Agent-written sections and discussion notes are never read for `@discuss`, so agents can't start discussions.

#### Hub suggestions: `vault suggest`

Two or three personas read a hub note (a row of the vault's `## Topic hubs` table) next to the journal passages that name it, and propose new sections, missing links, lines that look out of date, and ideas that go beyond the notes. The others then agree or say what they doubt.

```bash
engineering-hub vault suggest --dry-run      # hubs with new journal passages
engineering-hub vault suggest --hub Widget   # look at one hub now
engineering-hub director accept 3f2a         # add one suggested section to the hub
```

- **Into the queue:** one report per hub with everything, plus one item for each new section nobody doubted. Accepting a section adds it under `* Agent suggestions` at the end of the hub. Your own text is never changed: links and out-of-date lines are only listed in the report.
- Agents don't read `Agent suggestions` back as your notes. Move a section to where it belongs to make it yours.
- **Checks:** each point in a new section or an out-of-date note must copy the words it rests on. Points whose quote isn't in the passage are left out. A proposal is dropped when no point is left, or when it quotes words the hub doesn't contain, links to an unknown note or was made before. That shows it refers to your notes, not that it is right.
- **Privacy:** hubs of kind `personal` are skipped. With local labels on, only cleared passages are used, even with a local model, so agents don't raise private threads on their own.
- **Which passages:** those that name the hub, and up to six that only look similar. A similar one that names another hub is left out. Names are found in any case, except one-word names like `Beacon`, which need their capital (or a heading of their own) because they are ordinary words too.
- **Unreadable answers:** if an answer can't be read, the model is asked once more and told why; one that ran out of room gets twice as much. `vault review`, `vault links`, the librarian and post-mortems do the same, and say so in their output.
- A hub comes up again only when new journal passages name it. One hub is about 5 to 7 model calls, more if answers have to be asked for again.

#### Testing local models: `vault qualify`

Finds out which local model and prompt do these jobs well enough, on your own notes.

```bash
engineering-hub vault qualify cases          # freeze about ten tasks from cleared passages
engineering-hub vault qualify run --models mlx-community/Qwen3.6-35B-A3B-4bit
engineering-hub vault qualify review         # what a paid review would send, and its size
engineering-hub vault qualify review --yes   # grade the run and suggest prompt changes
engineering-hub vault qualify agree          # your grades against the reviewer's
```

- **Cases** are hub suggestions, discussion answers and two-week summaries. They, the runs and the scorecards stay in the vault, under `outputs/model-qualify/`.
- **Run** gives each case and a 14-question acoustics quiz to each model, and measures what a program can: usable answers, points backed by an exact quote, quiz answers, answers that ran out of room, speed. `--models` takes profile names, or model IDs on the local server; add `@http://127.0.0.1:8093/v1` for a model served on another port. Local models give the same answer every time here, so `--repeat` only helps with cloud profiles.
- **Review** is the paid part. A stronger model (the global provider, or `--model <profile>`) says for each claim whether it is supported, right and useful, without knowing which model wrote it. Without `--yes` it only prints the number of calls and tokens, and the cost if you give prices. It grades the first round unless you add `--all-rounds`. An interrupted review goes on where it stopped.
- **Prompt changes** are learned from half of the cases, written to `prompts.json` in the run folder and not used anywhere by themselves. Try them with `run --prompts <file>`: only better results on the *unseen* cases count.
- **Check the reviewer:** fill in `grade.org` (12 claims, no model names or verdicts), then run `agree`. If it often disagrees with you, don't rely on its scores.
- **Privacy:** cases hold only cleared passages. Each case is checked against the labels again before it goes to a cloud model, and left out if its notes changed since.

Local servers can mix up requests that arrive together (seen with mlx-lm 0.31.1 and Qwen3.6). Start `mlx_lm.server` with `--prompt-concurrency 1 --decode-concurrency 1`.

#### Local privacy labels: `vault label`

One journal page can mix technical and personal text, which note-level tags can't separate. With local labels, a model on your machine marks each passage `cloud` or `private` and records its kind, topics and keywords. Cloud models then see only the cleared passages.

```bash
engineering-hub vault label            # label new or edited passages (resumable)
engineering-hub vault label --status   # counts only
engineering-hub vault label --topics   # topics found, private ones included
```

```yaml
llm_privacy:
  local_labels: true                                  # enforce; default false
  label_model: "mlx-community/Qwen3.6-35B-A3B-4bit"
  label_url: "http://127.0.0.1:8081/v1"               # must be this machine
```

- **Fails closed:** mixed, unsure, edited and unlabelled passages are withheld, and a note with nothing cleared is hidden, title included. Run `vault label` before turning it on, and again after writing.
- **Covers:** `search_vault` and the `vault_` MCP tools (for every caller, local agents included), and for cloud models the weekly review, the career coach, the director's note jobs and unattended delegation.
- **Does not cover:** agent memory and earlier outputs, the previous review's Topic Ledger, or files you `/load` and then hand to a cloud agent.
- Labels live in `vault.db`. Deleting that file means labelling again; until then everything is withheld. Labels are a model's judgement, so check a sample before relying on them.

#### Writing to the vault: Writer, policy and `vault check`

Agents change notes only through `engineering_hub.vault.writer.VaultWriter`. Every edit is checked against the vault's rules (`engineering_hub.vault.policy`, taken from the vault's `CLAUDE.md`) before anything touches disk; a violation raises `PolicyViolation` and nothing is written. Writes are atomic, and `dry_run=True` returns the diff instead.

| Rule | Severity |
|---|---|
| An existing `:ID:` is changed or removed (deleting a node counts; renaming a file doesn't) | error |
| A duplicate ID or an `id:` link to an unknown ID is introduced | error |
| A protected path changes (`attachments/`, `engineering-hub/memory.db*`, `scratch/`, `.journaler/`, `code_projects.local.yaml`) | error |
| Journals: a line the human wrote is reworded, moved or removed (links are compared by their visible text, so wrapping a phrase in a link is fine) | error |
| Journals: agent text added outside an agent-labeled heading (`** Agent summary`, `* Agent Conversation`, Morning Briefing, ...) | error |
| Journals: top-level sections removed or reordered | error |
| New node without `:ID:` or `#+title` | error |
| Link added inside a journal heading; node file not named `YYYYMMDD-snake_case.org`; more than half of a note rewritten | warning |

Only problems a change introduces are reported, so the vault's old duplicate IDs don't block unrelated work; `--all` lists the standing ones.

```python
from engineering_hub.vault.writer import VaultWriter, VaultChangeSet

w = VaultWriter(vault_root, actor="librarian")
w.create_node("Open Loops", "Design notes.", folder="projects", aliases=["loops"])
w.append_under("journal/2026-12-22.org", "Agent summary", "Linked 3 topics.", parent="Today's Notes")
w.add_link("journal/2026-12-22.org", "Widget", "2e4d2c11-...")

# Propose instead of write: a branch in a temporary worktree, committed with an
# "Agent:" trailer, re-checked as a whole, optionally pushed with a PR opened.
cs = VaultChangeSet(vault_root, "agent/links-dec-22", actor="librarian",
                    message="Add links to Dec 22", push=True, open_pr=True)
with cs as w:
    w.add_link("journal/2026-12-22.org", "Widget", "2e4d2c11-...")
print(cs.result.pr_url)
```

The same rules check a git change set, for CI or a pre-push hook:

```bash
engineering-hub vault check                    # working tree vs merge base of origin/main
engineering-hub vault check --base main --json
engineering-hub vault check --all              # standing problems in the whole vault
# In CI, from a plain checkout (standard library only, no pip install):
PYTHONPATH=hub/src python -m engineering_hub.vault.check --root vault
```

Inside GitHub Actions it compares against the PR's base and prints annotations that show on the diff; the exit status is 1 on any error.

### 12. Model Profiles: DeepSeek on Ollama Cloud, Qwen Locally

`llm_profiles` names extra models next to the global `llm_provider`, so one job can run on a bigger model without moving everything. DeepSeek V4.1 Flash is too large for a laptop, but Ollama Cloud serves it through the local Ollama you already run:

```bash
ollama signin                               # once, on the Mac
ollama pull deepseek-v4.1-flash:cloud       # registers the cloud tag; nothing large downloads
```

Then add the profiles from `config/config.example.yaml` and pick one per command or job:

```bash
engineering-hub vault librarian --model deepseek-cloud
engineering-hub vault review "Acoustics Lab" --model deepseek-cloud
engineering-hub vault eval --note "Acoustics Lab" --note 2026-12-15 --models qwen-local,deepseek-cloud
engineering-hub vault usage                 # this month's calls, tokens and cost per profile
/agent blender --backend deepseek-cloud add a 6x4x2.7m room box named ConferenceRoom_A
```

In `director.jobs`, add `model: deepseek-cloud` to a job; the profile's `max_input_tokens` and `response_tokens` become that job's budgets unless the job sets its own.

- **Privacy:** a profile is a cloud one when its tag ends in `cloud`, its provider is `anthropic`, it is `provider: openai` with a host other than localhost, or it sets `cloud: true`. Notes with a tag in `llm_privacy.private_tags` (default `private`) or under `llm_privacy.private_dirs` are left out of everything sent to a cloud profile: they are never picked, never quoted as context, and naming one gives an error that suggests a local profile. Local profiles and the global provider see the whole vault, unless `llm_privacy.local_labels` is on, which also limits a cloud global provider.
- **Spend:** every profile call is logged to `.journaler/llm_usage.jsonl` with tokens (from Ollama's counts, or estimated) and the cost from `price_in_per_m` / `price_out_per_m`. With `monthly_cap_usd`, calls stop once the month's spend reaches the cap.
- **Fallback:** with `fallback: qwen-local`, an error or the cap sends the call to that profile instead. A local profile never falls back to a cloud one.
- **Eval:** `vault eval` reviews the same notes with each model from the same context and writes `outputs/model-evals/eval-*.org` with the answers labelled A, B… in a shuffled order, plus a folded key with parse rate, kept and dropped suggestions, time, tokens and cost. Private notes are reviewed by local models only.
- **Tools:** Ollama tool calls now work across turns (the agent loop's tool results are sent back in Ollama's format), so tool-use agents such as `@blender` run on an Ollama profile. `/agent blender` routed from plain chat still adds `--backend claude`; type `--backend deepseek-cloud` to use the profile instead.

#### Large models on a 128 GB Mac

The same profiles can point at big local models. What fits, from the model pages (December 2026):

| Profile | Model | Memory | Notes |
|---|---|---|---|
| `qwen-122b` | `qwen3.5:122b-a10b` (Ollama) | 81 GB | Images and tools, 256K context. The best local fit for the librarian, patterns and `@blender`. |
| `gpt-oss-120b` | `gpt-oss:120b` (Ollama) | 65 GB | Text and tools, 128K context. |
| `deepseek-local` | DeepSeek V4.1 Flash GGUF via `llama-server` (`provider: openai`) | Backbone 121–138 GB at 1.75–2 bits, plus a 111 GB Engram table read from SSD | Larger than RAM: runs only with SSD streaming or MoE offloading. Needs 230–300 GB of free disk. Speed on a Mac is unpublished; expect it to be slow. |
| `deepseek-local` | DeepSeek V4 Flash 0731 2.4-bit via oMLX (`provider: openai`, `host: http://localhost:8000/v1`) | 93 GB on disk, ~80 GB peak | The older 284B Flash, text only. Its model card reports 31–36 tokens/s on an M5 Max 128 GB. |

Ollama's own local DeepSeek V4.1 Flash tags are 511 GB (MXFP8), so they don't fit; keep `deepseek-cloud` for the full model. Only one of these big models fits in memory at a time, and macOS lets the GPU use about three quarters of RAM by default. `provider: openai` talks to any OpenAI-compatible `/v1/chat/completions` server, with tool calls, so `/agent blender --backend deepseek-local` works too once the server is running.

#### Handing big jobs to the cloud

With an `llm_routing` block (see `config/config.example.yaml`), `/agent` jobs with the default `--backend auto` stay on the local model unless they are measurably big: more than about 32k tokens to read, more than 20 loaded notes, a long tool loop (`@blender` is assumed to need about 12 calls) or a long draft. Then they go to `cloud_profile`, but only when:

- no loaded file is private (`llm_privacy` tags or folders),
- the job has no `--project`, or that project is in `cloud_projects` (this also applies to an explicit `--backend <cloud profile>`),
- the estimated cost is under `run_cap_usd`, and today's and this month's spend stay under `daily_cap_usd` and the profile's `monthly_cap_usd`.

A one-off job estimated above `confirm_above_usd` doesn't run; the reply gives the exact `/agent ... --backend deepseek-cloud` command to send if you want it. Unattended background work runs such jobs locally instead. The local model can ask for a hand-off with an `ESCALATE: /agent ...` line, proposed like `DISPATCH:`; the same checks apply. Cloud runs get a short hand-off brief, and the reply lists any `[[id:…]]` or `[[file:…]]` link in the answer that doesn't resolve locally.

Check a decision without running anything:

```bash
engineering-hub route "summarize every journal note on impact testing" --notes 40
engineering-hub route "build the lab room scene" --agent blender --json
```

## Project Structure

```text
engineeringhub_controlinterface/
├── src/engineering_hub/
│   ├── agents/          # Agent backends (Anthropic, MLX, Ollama; OpenAI-compatible servers live in llm/), worker, prompts
│   ├── cli.py           # Command-line interface
│   ├── config/          # Settings (pydantic-settings) and YAML loader
│   ├── container/       # Docker container execution
│   │   ├── docker_executor.py  # Host-side container lifecycle management
│   │   ├── router.py           # Task routing (local vs container)
│   │   ├── task_payload.py     # Serialisation for container payloads
│   │   ├── task_runner.py      # Entry point that runs inside the container
│   │   └── resource_limits.py  # Per-container CPU/memory/timeout limits
│   ├── context/         # Context building, formatting, and DataGatherer for agents
│   ├── core/            # Data models, exceptions, constants
│   ├── director/        # Job schedule and review queue for journal writes
│   ├── django/          # Django REST API client and cache
│   ├── journaler/       # Journaler ambient listener daemon
│   │   ├── daemon.py        # Main loop, scheduler, signal handling, EOD clear
│   │   ├── context.py       # Org-roam scanner with mtime-based diff
│   │   ├── context_manager.py # Token budget, compression, topic tracking, pressure mgmt
│   │   ├── delegator.py     # AgentDelegator + JournalerMLXBackendAdapter (delegation bridge)
│   │   ├── engine.py        # ConversationEngine + ConversationalMLXBackend
│   │   ├── chat_server.py   # HTTP endpoint (POST /chat, GET /status, GET /skills)
│   │   ├── org_parser.py    # Focused org-mode parser (read)
│   │   ├── org_writer.py    # Org-roam write utilities (write/create/find)
│   │   ├── prompts.py       # System prompt + workspace layout + skills block templates
│   │   ├── task_committer.py # pending-tasks.org append + rollback
│   │   ├── task_intent_extractor.py # MLX JSON classifier (immediate vs queue vs chat)
│   │   ├── task_planner_models.py   # ProposedTask, TaskPlannerSession
│   │   ├── task_slash.py    # /tasks and /queue handlers
│   │   ├── slack.py         # Slack webhook poster
│   │   ├── models.py        # ContextSnapshot, ScanState, OrgEntry
│   │   └── tui/             # Full-screen Textual TUI interface
│   │       ├── app.py           # JournalerApp main application
│   │       ├── command_executor.py # Presentation-independent slash command dispatch
│   │       ├── load_tracker.py  # File access frequency persistence
│   │       ├── screens/         # Modal screens (palette, command input, sub-menus)
│   │       ├── widgets/         # Sidebar, command cards, chat view, status bar, context panel
│   │       └── styles/          # Textual CSS theming
│   ├── mcp/             # FastMCP server integration
│   ├── memory/          # Vector memory (SQLite + Ollama embeddings)
│   ├── notes/           # Journal/org-roam parsing and task dispatch
│   └── orchestration/   # Orchestrator, dispatcher, file watcher, AgentPipeline
├── config/
│   └── config.example.yaml
├── prompts/             # Agent system prompts (used by Orchestrator and Journaler delegation)
├── skills/              # Agent delegation skill definitions (YAML, one per agent type)
├── latex-styles/        # Named LaTeX style profiles (YAML) for the latex-writer agent
├── latex-templates/     # Raw .tex preamble partials for direct template loading
├── Dockerfile           # Full orchestrator image (Linux deployment)
├── Dockerfile.task-runner # Slim ephemeral task container image
├── docker-compose.yml   # Ollama service + shared Docker network
└── tests/
```

## Director: Schedule and Review Queue

The director runs the vault jobs on a schedule and holds agent writes to your journal in a review queue until you accept them. It never rewrites your text: accepted writes append to, or replace, a section the agent owns in today's journal, create a discussion note, add a round to the end of one, or add a section under `Agent suggestions` in a hub note.

```bash
engineering-hub director status                 # jobs, last and next run, queue counts
engineering-hub director run                    # run whatever is due now (cron/launchd)
engineering-hub director run --job vault-health --dry-run
engineering-hub director start                  # loop every director.tick_minutes

engineering-hub director queue                  # pending writes first, then reports
engineering-hub director show 3f2a              # full text of one item (any unique id prefix)
engineering-hub director accept 3f2a 91c0       # apply writes, mark reports read
engineering-hub director accept --reports       # clear all reports
engineering-hub director reject 3f2a --reason "not useful"
engineering-hub director queue --history        # what was accepted, rejected or superseded
```

Default jobs (override with `director.jobs`, see `config/config.example.yaml`):

| Job | When | Output |
|-----|------|--------|
| `vault-label` | daily 01:00 | privacy labels for new passages, when `llm_privacy.local_labels` is on |
| `discuss` | daily 01:30 | up to 2 `@discuss` rounds, each one queue item |
| `librarian` | daily 06:30 | `outputs/librarian/`, one queue report per new journal topic with back-references |
| `vault-health` | daily 07:00 | `outputs/director/vault-health-DATE.{md,json}` and a snapshot |
| `postmortem-due` | daily 08:00 | `outputs/director/postmortems-due-DATE.md` when something is due |
| `note-review` | daily 02:00 | one note per run to `outputs/note-reviews/`, newest first, each note at most once in 30 days |
| `postmortem-patterns` | weekly, Sunday 03:00 | `outputs/postmortem-reviews/` |
| `hub-suggest` | weekly, Sunday 04:00 | `outputs/hub-suggestions/`, one report and up to a few new sections for the hub with the most news |

A slot missed while the laptop sleeps runs on the next tick. Each job's output is queued as a report, so `director queue` is the one place to see what came in. `note-review`, `postmortem-patterns`, `discuss`, `hub-suggest` and `librarian` need the LLM (`librarian` runs without it with `use_model: false`); they are skipped (and say so) when no backend is configured.

What goes through the queue when `director.queue_journal_writes` is on (the default):

- Journaler morning briefings and `Cross-references` links
- Task-Integrator questions and task proposals (ticked tasks you already approved are written straight away)
- Orchestrator agent messages under `Engineering Hub Messages`

Task status checkbox changes are not queued. A write is applied only when today's journal hasn't changed for `director.quiet_seconds` (default 120) and Emacs has no `.#file` lock or `#file#` autosave for it; the file is re-checked just before the replace, so an edit you make in between wins and the item stays pending. Doom Emacs turns lock files off, so keep the quiet window if you edit the journal for long stretches. Set `director.queue_journal_writes: false` to go back to direct writes.

To run it unattended, add `*/15 * * * * engineering-hub director run` to cron, or a launchd agent with `StartInterval` 900. Use `ollama` as the provider for scheduled LLM jobs if the Journaler daemon already holds an MLX model, since each `director run` loads its own.

### Hub actions

Everything the Hub can do for you, in one registry (`director/actions.py`): the weekly
review, any agent, overnight tasks, the review queue, director jobs and vault search.
Each action has a schema and a risk level (`read`, `run` for model or job runs, `write`
for changes to notes or the queue). The CLI and the Journaler chat call the same handlers,
and the conversational director will drive them next.

```bash
engineering-hub action list
engineering-hub action run weekly_review days=10 focus="job search"
engineering-hub action run run_agent agent=career task="what should I follow up on?"
engineering-hub action run queue_overnight_task agent=research task="compare compression drivers"
engineering-hub action run review_queue
engineering-hub action run accept_items item_ids=1a2b3c4d
```

In the Journaler chat, a request the router sends to the weekly reviewer ("how was my
week?") now runs `weekly_review`, so the reviewer gets the assembled week instead of a
one-line task.

### Director mode: talk to the Hub

Turn on `journaler.director_mode: true` and the Journaler chat (CLI, TUI and HTTP
server) sends each message to the **conductor** (`director/conductor.py`), a thin agent
that runs Hub actions for you:

```text
you> how did my week go? focus on the job search
Director: I'd like to run
- `weekly_review` (run): focus='job search'
Go ahead? (yes / no, or tell me what to change)
you> yes
Director: <the review> … Saved to outputs/reviews/weekly-2026-W53.md
```

- `read` actions (queue, status, vault search, agent list) run straight away; `run` and
  `write` actions wait for your yes. "no" cancels; any other reply goes back to the model.
- Journaling and conversation that need no action pass through to the Journaler model,
  which has your journal context.
- Needs a backend that can call tools: `journaler.director_profile` (an `llm_profiles`
  name) or the global `llm_provider` (Anthropic, Ollama, the MLX server). Without one,
  chat keeps the classifier router.
- The conductor reads every chat message. With `llm_privacy.local_labels: true` and no
  `director_profile` it therefore uses `label_model` on this machine, not `llm_provider`.
  A cloud `director_profile` still sends every message to that provider.
- While its model can't be reached, messages go straight to the Journaler model.
- Edit the conductor's instructions in `prompts/director.txt`.

## Journaler: Ambient Listener

The Journaler is a persistent daemon that runs a local ~32B model on Apple Silicon via MLX, continuously monitors your org-roam workspace, and provides ambient awareness of your projects.

### How it talks

Chat is conversation first: short answers to what you said, no reports, no agent
proposals unless you ask for work. The engineering comes out when you ask something
technical, or when you state something that is wrong. For the second, the local model
checks each message quickly before it answers (`journaler/claim_check.py`, about a second)
and the answer gets what it found. Put your own prompt in `.journaler/system_prompt.txt`
to replace the built-in one.

### How It Works

- **Scans** org-roam (full tree or only `journal.org_journal_dir` plus optional `journaler.watch_dirs`) every 10 minutes using **content-hash incremental diff** (SHA-256 per file, canonical resolved paths in `state.json`). Mtime-only bumps (sync tools, metadata touches) are ignored. **Significant changes** — the lines logged on each tick — are limited to daily journal edits, `pending-tasks.org`, and `workspace/outputs/*.md`; roam-tree note updates are tracked quietly in scan stats only
- **Extracts** headings, TODO/DONE items, timestamps, and `@agent:` tasks from `.org` files
- **Reads** recent agent outputs from `memory.db` via `MemoryService.browse_recent()`
- **Compresses** everything into a rolling context snapshot (~4000 tokens)
- **Knows** the workspace layout and org-roam format conventions — injected into the system prompt when the conversation engine starts so the model can reason about file locations and produce valid org syntax
- **Loads agent personas** from `skills/*.yaml`: a concise **skills block** (display name, description, when-to-use, example `/agent` lines) is appended to the system prompt for **both** `journaler start` and **`journaler chat`**. On the daemon, each scheduled org-roam scan refreshes the rolling context snapshot **and re-attaches** that skills block so personas are not dropped mid-run
- **Uses** `journaler.agent_backend`, optional `journaler.skills_dir`, and optional `journaler.anthropic_api_key` (else `anthropic.api_key` / `ENGINEERING_HUB_ANTHROPIC_API_KEY`) for delegation — same resolution for daemon and interactive chat
- **Generates** a morning briefing at a configurable time (default 9:00 AM), with concise 2-3 sentence items that emphasize trends across the journal window and an extra **pending-tasks.org** summary when recent queue timestamps appear in that file. Pending/stale/completed tasks are rebuilt from the full journal lookback window (plus recent org-roam project notes) on every scan, with source file/date provenance in briefing context; prose lines like “finished X” can mark tasks complete when `prose_completion_detection` is enabled (default). When `journaler.briefing_append_to_journal` is enabled (default), the report is also upserted under `* Morning Briefing` in today's org journal (`journal.org_journal_dir`, default `~/org-roam/journal/YYYY-MM-DD.org`).
- **Runs a proactive topic scout** only when `journaler.proactive_topic_scout_enabled` is true (default **false**). Topic Finder is the interactive classification path; scout is a one-way MLX dump of conversation starters under `* Topic Hints` after significant scans
- **Runs Topic Finder** when `journaler.topic_finder_enabled` is true (default false): a slow interview under `* Topic Finder` that asks which new journal content belongs to which theme (`work` / `project` / `life` / `personal` / `meta`). Confirmed topics live in `.journaler/topics.yaml` and `* Topic Map`; they are the only themes injected into live chat and morning briefing context. Heading-frequency heuristics stay as silent seeds — they are not treated as facts
- **Delegates** scheduled coordination scans through the same `AgentDelegator` as `/agent` (local MLX by default, with corpus/memory when configured)
- **Responds** to ad-hoc questions via an HTTP chat endpoint on `localhost:18790`
- **Writes** to daily journals and org-roam nodes via slash commands where intended; **overnight queue** tasks go only to **`pending-tasks.org`** (see **`/tasks`** / **`/queue`**)
- **Posts** briefings and alerts to Slack via incoming webhooks (optional)

### Configuration

Add a `journaler:` section to your `config.yaml`:

```yaml
journaler:
  enabled: true
  model_path: "mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit"  # see model table below
  model_context_window: 32768   # match your model's actual context window
  scan_interval_min: 10
  briefing_enabled: true
  briefing_time: "09:00"
  briefing_append_to_journal: true   # upsert morning/discussion/topic hints/daily summary into today's org journal
  # scan_org_roam_tree: true        # false = only journal.org_journal_dir + watch_dirs (faster; significance is content-based either way)
  # journal_lookback_days: 30
  # journal_max_files: 30
  # watch_dirs: []
  # conversation_lookback_days: 7   # how many past daily summaries appear in the proactive snapshot
  # org_link_on_relation: true      # write a cross-reference into today's journal on semantic match
  chat_enabled: true
  chat_host: "127.0.0.1"
  chat_port: 18790
  slack_enabled: false
  slack_webhook_url: ""  # or set JOURNALER_SLACK_WEBHOOK env var
  max_conversation_history: 20
  max_tokens: 4096
  # Extra token budget for <think> reasoning blocks on thinking models
  # (Qwen3.x). Thinking tokens don't count against max_tokens; clamped to
  # remaining context headroom per turn. Set 0 to disable.
  max_thinking_tokens: 8192

  # Agent delegation — applies to BOTH `journaler start` and `journaler chat`
  agent_backend: "mlx"   # "mlx" | "claude" | "auto" (see Agent Delegation below)
  # anthropic_api_key: "" # optional Journaler-only override; else top-level anthropic.api_key / ENGINEERING_HUB_ANTHROPIC_API_KEY
  # skills_dir: "~/org-roam/engineering-hub/skills"  # default: skills/ at repo root (resolved from YAML)

  # Overnight queue (Orchestrator scans this file in org mode alongside daily journals)
  # pending_tasks_file: "~/path/to/pending-tasks.org"  # default: workspace_dir/.journaler/pending-tasks.org
  # default_task_mode: "immediate"   # "immediate" (classifier may auto-delegate) or "propose" (DISPATCH + confirm)

  # Context management (all values below are defaults — omit to use defaults)
  context_management:
    compress_at: 0.70              # compress history when window is 70% full
    emergency_trim_at: 0.90        # force-trim if still critical after compression
    auto_clear_on_topic_shift: true
    notify_user_on_action: true    # prepend [Context compressed] notes to responses
    end_of_day_time: "00:00"       # daily conversation reset time
    inactivity_clear_minutes: 120  # auto-clear after 2h of silence
    capture_daily_to_memory: true  # write daily summaries to memory.db (required for relation detection)
    reserved_for_generation: 4096  # tokens held back for model output (≥ journaler.max_tokens)

  # Optional — slash /load size limits (see config.example.yaml for defaults)
  # load_max_context_fraction: 0.40   # fraction of remaining context per file chunk
  # load_max_chars_absolute: 200000
  # load_min_chars: 1024
  # load_slack_tokens: 256

  # Topics Discussion Briefing — multi-persona roundtable (disabled by default)
  # discussion_briefing_enabled: false
  # discussion_briefing_time: "08:45"    # runs before morning briefing
  # personas_dir: "~/org-roam/engineering-hub/personas"  # default: personas/ at repo root
  # discussion_persona_lookback_days: 7  # days of per-persona history to inject
  # discussion_max_tokens_per_persona: 1024

  # Coordination Analyst scheduled scan (disabled by default)
  # coordination_scan_enabled: false
  # coordination_scan_interval_min: 0    # 0 = disabled; e.g. 240 = every 4h

  # Proactive topic scout — off by default; Topic Finder is the interactive path
  # proactive_topic_scout_enabled: false
  # proactive_topic_scout_max_tokens: 512

  # Topic Finder — slow inline classification of journal themes (opt in)
  # topic_finder_enabled: false
  # topic_finder_interval_min: 30
  # topic_finder_conversation_section: "Topic Finder"
  # topic_finder_map_section: "Topic Map"
  # topic_finder_max_questions: 2
  # topic_finder_max_tokens: 1024

  # Background agent work loop (disabled by default)
  # background_work_enabled: false
  # background_work_interval_min: 60
  # background_work_max_tasks_per_day: 6
  # background_work_auto_approve: false
  # background_work_agent_backend: "mlx"
  # background_work_chat_lookback_days: 3
```

`model_path` is optional: if omitted, the Journaler falls back to `mlx.model_path` (the orchestrator MLX path), then to a built-in default (`mlx-community/gemma-4-31b-it-8bit`). Use `journaler download` after changing paths.

#### Model profiles and thinking mode

You can define **named profiles** under `journaler.models` and select one with `journaler.model_profile`. Each profile sets `model_path`, optional `model_context_window`, sampling (`temp`, `top_p`, …), `mlx_backend` (`auto`, `mlx-lm`, or `mlx-vlm`), and **`enable_thinking`** for Qwen3-style chat templates (`null` = omit the argument for models like Gemma; `true` / `false` toggles reasoning blocks on supported tokenizers).

Thinking models get a **separate reasoning budget** via `max_thinking_tokens` (default 8192, per profile or top-level): tokens inside `<think>...</think>` blocks draw from this budget instead of `max_tokens`, so a long reasoning phase can't consume the answer budget and truncate the reply mid-thought. Templates that prime the assistant turn with `<think>` (Qwen3.5/3.6) are detected automatically. The budget is clamped to the remaining context headroom each turn. If generation still hits a limit, the Journaler appends an explicit truncation notice instead of stopping silently, and reasoning transcripts are stripped from rolling conversation history so they don't bloat the context window. Delegated `/agent` tasks on the local MLX backend run with a larger 8192-token answer budget (long-form deliverables) plus the same thinking budget.

**Resolution order** (same for daemon, interactive chat, and `journaler download`):

1. CLI `--model <hf-id-or-local-path>` (highest priority)
2. CLI `--profile <name>`
3. `journaler.model_profile` when `journaler.models` is non-empty
4. Legacy: `journaler.model_path` → `mlx.model_path` → built-in default

If you only set `journaler.model_path` (no `models:` map), behavior matches the single-model setup above.

Example:

```yaml
journaler:
  model_profile: "default"
  models:
    default:
      model_path: "mlx-community/gemma-4-31b-it-8bit"
      model_context_window: 131072
      enable_thinking: null
    reasoning:
      model_path: "mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit"
      model_context_window: 32768
      temp: 0.6
      top_p: 0.95
      enable_thinking: true
      max_thinking_tokens: 8192    # optional; extra <think> budget on top of max_tokens
      thinking_max_tokens: 16384   # optional; omit to use journaler.thinking_max_tokens floor
```

**Thinking mode token budget:** Qwen3 thinking models emit a long internal reasoning block before the visible answer. Both share a single `max_tokens` cap passed to MLX. When `enable_thinking: true`, Journaler automatically uses at least **`journaler.thinking_max_tokens`** (default **16384**) unless the profile sets `thinking_max_tokens` or you raise it live with `/model set max_tokens <n>`. Check `/model` for **effective max_tokens** when thinking is on. Higher output budgets also increase **reserved for generation** in `/budget`, leaving less headroom for `/load` and history.

#### Output limits: summarize / continue / stop

A response is "truncated" when generation hits the per-pass cap or runs out of context headroom — `prompt_tokens + generated_tokens` cannot exceed the model's context window, so a near-full window leaves little room to generate. With verbose/thinking models this often cuts off **inside the reasoning block**, before the deliverable is even written. The `journaler.output_limit` block makes this model agnostic and lets you control recovery.

```yaml
journaler:
  output_limit:
    policy: prompt          # prompt | auto_continue | auto_summarize | stop
    max_output_tokens: 8192       # per-pass budget (clamped to real headroom)
    max_continuation_passes: 3    # cap on same-turn continuation passes
    continue_mode: ask            # ask | same_turn | follow_up
    summarize_scope_default: history   # history | history_and_partial
    force_answer_on_thinking_cut: true # thinking-phase cut -> jump to final answer
    summarize_before_continue: true    # reclaim headroom before each continue pass
```

**Policies**

- `prompt` (default) — when output is incomplete, interactive chat shows a numbered menu: summarize history (`1`), summarize history + partial answer (`2`), continue same turn (`3`), continue as a follow-up turn (`4`), or stop (Enter). Letter shortcuts `s`/`S`/`c`/`f` still work if typed.
- `auto_continue` — automatically continues across additional passes until complete or `max_continuation_passes` is hit.
- `auto_summarize` — compresses context (per `summarize_scope_default`) and retries.
- `stop` — keeps the partial output with a one-line notice.

**Natural continuation.** Continuation is phase-aware. If the cut happened while the model was still *thinking*, Journaler does not ask it to "keep going" (which would resume deliberating) — it summarizes the values already established and instructs the model to **write the final answer now** (`force_answer_on_thinking_cut`). If the cut happened mid-answer, it resumes from the exact seam and de-duplicates the overlap so the joined output reads as one continuous response. Before each continue pass it reclaims context headroom (`summarize_before_continue`) so the next pass actually has room to generate. Open code fences are carried across the seam.

**Runtime control.** Use `/output` to see the active policy and `/output set <key> <value>` to change it live (`policy`, `max_tokens`, `passes`, `continue_mode`, `summarize_scope`). The status bar shows a `Gen: ~N` estimate of remaining generation headroom alongside context utilization, and `/budget` lists **Generation headroom (est.)**. Over the HTTP chat endpoint (no stdin), `policy: prompt` falls back to `stop`; use an auto policy for unattended use.

Switching models at runtime (without restarting):

- **Interactive chat:** `/model` (status), `/model_browse` (picker for mlx-community cache + profiles), `/model reasoning` (named profile), `/model path <hf-id-or-path>` (one-off path). Cache folder names like `models--mlx-community--…` are normalized automatically when pasted after `/model path`.
- **HTTP chat (daemon):** send the same text as the JSON `message`, e.g. `{"message": "/model reasoning"}`. Slash commands **`/agent`**, **`/tasks`**, **`/queue`**, **`/skills`**, and **`/model`** are handled the same way as in interactive chat (where applicable). The delegator’s local MLX backend stays in sync so `/agent --backend mlx` uses the newly loaded weights.

Reloading a model loads weights again (seconds to tens of seconds, large RAM use). Conversation history is kept.

#### Recommended models

| Model | Type | Weights | RAM required | Notes |
| --- | --- | --- | --- | --- |
| `mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit` | MoE Instruct | ~17GB | ~32GB | Fast, low RAM; good default *choice* on 32GB machines; supports `enable_thinking` in profiles |
| `mlx-community/Qwen2.5-32B-Instruct-4bit` | Dense Instruct | ~19GB | ~40GB | Stronger instruction following; good for 64GB+ machines |
| `mlx-community/Qwen3-32B-4bit` | Dense | ~19GB | ~40GB | Highest quality in the 32B family; choose on 64–128GB machines |

Pre-download the chosen model before first use (avoids a silent in-process download):

```bash
# Download the default model
engineering-hub journaler download

# Or specify a different model via config, then download that
engineering-hub journaler download
```

The Journaler uses its own model (separate from the orchestrator's `llm_provider` setting), so both can run simultaneously. On a 128GB Apple Silicon Mac, the default MoE model uses ~17GB weights leaving plenty of headroom for the orchestrator.

### HTTP Chat API

When the daemon is running with `chat_enabled: true`:

```bash
# Ask a question
curl -X POST http://localhost:18790/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "What tasks are pending for project 42?"}'

# Delegate to the research agent inline
curl -X POST http://localhost:18790/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "/agent research IBC 1207.3 requirements --project 42 --backend claude"}'

# Run the report drafting pipeline via the daemon
curl -X POST http://localhost:18790/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "/pipeline draft-section --section \"6.0 Noise Impacts\" --project 42 --backend claude"}'

# Check daemon status
curl http://localhost:18790/status

# Get the latest briefing
curl http://localhost:18790/briefing

# List available agent delegation skills
curl http://localhost:18790/skills

# Switch to another configured profile (same syntax as interactive /model)
curl -X POST http://localhost:18790/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "/model reasoning"}'
```

### Daemon Management (macOS)

#### Using `tmux` (recommended for development and quick restarts)

[`tmux`](https://github.com/tmux/tmux/wiki) is a terminal multiplexer that lets you run long-lived processes in the background, reattach to them later, and keep them running if your terminal closes (without needing to deal with full system startup scripts).

Here's how you can manage the Journaler daemon with `tmux`:

**Start the Journaler in a new tmux session:**
```bash
tmux new-session -d -s journaler 'engineering-hub journaler start'
```
- `-d` starts it detached (in the background).
- `-s journaler` names the tmux session for easy reference.

**Reattach to the tmux session to see logs or interact:**
```bash
tmux attach-session -t journaler
```

**Detach and leave it running:**  
Press `Ctrl+b`, then `d` (this sends you back to your regular terminal, leaving the journaler running).

**See all running tmux sessions:**
```bash
tmux ls
```

**Stopping the Journaler:**
1. Reattach (`tmux attach-session -t journaler`)
2. Press `Ctrl+C` to stop the command, then close the session with `exit`
3. Or kill it directly: `tmux kill-session -t journaler`

For always-on operation, use a launchd plist at `~/Library/LaunchAgents/com.engineeringhub.journaler.plist` with `KeepAlive` and `RunAtLoad` set to true.

### Context Management

The Journaler runs all day, and a 32B model's context window fills up over hours of conversation. Six layered strategies keep the model coherent without manual restarts:

| Strategy | When it fires | What it does |
| --- | --- | --- |
| **Rolling window** | Always | Keeps the last N turns; evicts oldest non-preserved turns to the JSONL log |
| **Compression** | Window ≥ 70% full | Asks the model to summarize earlier turns into a ~200-word paragraph; replaces them with a single preserved system message |
| **Emergency trim** | Window ≥ 90% after compression | Force-drops to the last 3 turns |
| **Topic-aware clear** | Topic shift detected (3 consecutive on-topic messages) | Archives the old topic, starts fresh with the new one |
| **End-of-day reset** | Scheduled (`end_of_day_time`, default 15:30) or `/summarize` on demand | Compresses the full day, saves to `daily_summaries/YYYY-MM-DD.md`, upserts under `* Daily Summary` in today's org journal when `briefing_append_to_journal` is enabled, resets history |
| **Manual clear** | `/clear` command | User-controlled: soft, compress-then-clear, or full reset |

### Daily Summary Context Loop

Daily summaries are generated automatically at `end_of_day_time` (default **15:30**, configurable) and feed back into every future session through two complementary paths. When `briefing_append_to_journal` is enabled (default), the summary is also upserted under `* Daily Summary` in today's org journal. You can also trigger a summary at any time:

- **Inside `journaler chat`:** type `/summarize` — generates the summary immediately from the current session's history and archives it.
- **From the terminal:** `engineering-hub journaler summarize` — reads today's turns from `conversation.jsonl`, generates the summary, and writes it without needing an active chat session.

To change the scheduled time, set `end_of_day_time` in your config:

```yaml
journaler:
  end_of_day_time: "15:30"   # HH:MM local time
```

Or via environment variable: `ENGINEERING_HUB_JOURNALER_END_OF_DAY_TIME=15:30`.

**Proactive path — snapshot injection (every 10-min tick)**

The last `conversation_lookback_days` (default: 7) summaries from `daily_summaries/` are always included in the system prompt under `### Recent Conversation Summaries`. The model sees a temporal narrative of past sessions at all times — no embeddings required, zero latency.

**Reactive path — per-turn semantic match**

On every chat turn, the user's message is semantically searched against embedded daily summaries in the memory database (`source="journaler"`). When a match exceeds `conversation_relation_threshold` (default: 0.70), the matched summary is injected as a `### Related Past Conversation` block and the model is explicitly instructed to call out the relationship:

```
This relates to the April 15 conversation where we discussed [topic]...
```

If `org_link_on_relation: true` (default), a cross-reference link is automatically appended to today's journal under a `* Journaler Cross-References` heading, building a lightweight relation graph over time. Links use org-mode `[[file:…]]` syntax and open the related day's daily journal (`YYYY-MM-DD.org`) when that file exists, otherwise the Journaler daily summary (`.journaler/daily_summaries/YYYY-MM-DD.md`). Each line includes a longer excerpt of the matched summary (default 400 chars via `context_management.org_link_excerpt_chars`). Duplicate references for the same date are skipped.

**Morning briefing — Continuing Threads**

The morning briefing gains a `### Continuing Threads` section: **confirmed** Topic Finder themes from `.journaler/topics.yaml` are cross-referenced against the memory database, surfacing past conversations that overlap with today's classified topics (not unlabeled heading-frequency heuristics).

> **Prerequisite:** The reactive path and briefing threads require `MemoryService` (Ollama running locally) and `capture_daily_to_memory: true` (now the default). The proactive file-based path works without embeddings.

When the engine takes an automatic action (compression, topic shift), a bracketed note is prepended to the model's response:

```
[Context compressed: freed 3,200 tokens from 12 earlier exchanges]

Journaler: Project 42 is active. You have two pending tasks...
```

Set `notify_user_on_action: false` in `context_management` to suppress these notes.

### TUI Mode (Full-Screen Interface)

The TUI provides a full-screen Textual-based interface with persistent navigation, categorized command menus, and a quick context loading panel. Launch it with:

```bash
engineering-hub journaler tui
```

#### Layout

- **Left sidebar** — category tree with all slash command groups (Quick Context, Context Management, File Ops, Agent Delegation, Zettelkasten, Capture Templates, Org-Roam Write, Export, Session)
- **Main panel** — switches between chat view, command card grids, and the quick context panel
- **Bottom bar** — model name, utilization gauge, turn count, topic indicator
- **Input bar** — type messages or slash commands directly

#### Key bindings

| Key | Action |
| --- | --- |
| `Ctrl+P` | Open the fuzzy-filter command palette (search all 30+ commands by name, description, or category) |
| `Ctrl+L` | Open the Quick Context panel (load journals, briefings, project notes, history) |
| `Ctrl+Q` | Quit the TUI |
| `Escape` | Return focus to the chat view |

#### Quick Context Panel

The Quick Context panel (`Ctrl+L`) provides one-click loading of frequently accessed content across four tabs:

| Tab | Contents |
| --- | --- |
| **Journals** | Last 14 daily journal entries from `org_journal_dir` |
| **Briefings** | Recent morning and discussion briefings from `.journaler/briefings/` |
| **Projects** | Top 15 most recently modified `.org` files outside the journal directory |
| **History** | Daily conversation summaries and the current session log |

Click any item to load it into the conversation context. Files already loaded are marked with a visual indicator.

#### Load Tracker (access frequency)

The TUI tracks how often you load each file and surfaces frequently-used content first. Access data persists across sessions in `.journaler/load_tracker.json`. Files can be pinned to always appear at the top.

The same feature is available in `journaler chat` via the `/context` slash command:

```text
/context              Show top 10 suggested files by frequency/recency
/context 3            Load file #3 from the suggested list
```

#### Command cards

Selecting a category from the sidebar shows a grid of command cards. Each card displays the command name, arguments hint, and description. Click or press Enter to:
- Execute immediately (no-arg commands like `/status`, `/skills`, `/budget`)
- Open a sub-menu with options (e.g., `/clear` shows soft/summarize/hard choices; `/agent` opens a persona picker; `/export` shows format options)

#### Usage examples

```bash
# Launch the TUI (same model setup as journaler chat)
engineering-hub journaler tui

# Use with a specific model profile
engineering-hub journaler --profile reasoning tui
```

Inside the TUI:
1. Press `Ctrl+L` to open Quick Context, select a recent journal to load
2. Type a question in the input bar to chat with the Journaler
3. Click "Agent Delegation" in the sidebar to see all agent commands as cards
4. Press `Ctrl+P`, type "export", and select `/export` to export the conversation
5. Use the sidebar "Org-Roam Write" category to access `/task`, `/note`, `/open`, etc.

---

### Interactive Chat: Slash Commands

While in `engineering-hub journaler chat`, any input starting with `/` is handled as a command rather than forwarded to the model:

**Context management**

| Command | Description |
| --- | --- |
| `/clear` | Soft clear: archive conversation history, keep context snapshot |
| `/clear --summarize` | Compress history into a summary, then clear |
| `/clear --hard` | Full reset: clear conversation and wipe scan state |
| `/summarize` | Generate today's daily summary now, write it to `daily_summaries/YYYY-MM-DD.md` (and upsert under `* Daily Summary` in today's org journal when `briefing_append_to_journal` is enabled), and archive history |
| `/status` | Show context pressure, utilization %, turn count, and current topic |
| `/budget` | Show full token budget breakdown (system prompt, snapshot, history, available) |
| `/topic` | Show the currently detected conversation topic |

**Quick context loading**

| Command | Description |
| --- | --- |
| `/context` | Show top 10 suggested files ranked by load frequency and recency |
| `/context <number>` | Load the Nth file from the suggested list into conversation context |

**Model switching** (requires `journaler.models` in config for profile names)

| Command | Description |
| --- | --- |
| `/model` | Show active model path, profile name, context window, token budgets (`max_tokens` + thinking), `enable_thinking`, and `mlx_backend` |
| `/model_browse` | Interactive picker for configured profiles and cached `mlx-community/*` models (chat REPL and TUI) |
| `/model <profile>` | Load the named profile from `journaler.models` (keeps chat history) |
| `/model path <id-or-path>` | Load a Hugging Face repo id or local MLX snapshot path |

**File loading**

| Command | Description |
| --- | --- |
| `/load <path>` | Load a file or directory into the current conversation context (quote paths with spaces) |
| `/load <path> -r` | Load a directory recursively |
| `/load_recent [N] [--days D] [--list]` | Load the most recently created files across the workspace (default 5); `--list` previews without loading |
| `/load_browse` | Choose org-roam or system, then the same fullscreen picker — arrows to navigate, Space to multi-select, Enter to load. System browse starts at home and can walk up to `/` |
| `/files` | List all files currently loaded, with character counts |
| `/files clear` | Remove all loaded files from context |

**Conversations** (`journaler.conversations.enabled`, default true)

| Command | Description |
| --- | --- |
| `/convo` | Interactive picker (chat/TUI only) — switch or create conversations grouped by project/topic |
| `/convo new [--project N] [--topic L] <title>` | Create and switch to a new conversation |
| `/convo list` | Text listing grouped by project then topic |
| `/convo status` | Active conversation id, turns, remembered files |
| `/convo <id\|title-fragment>` | Jump to a matching conversation |
| `/convo rename <title>` | Rename the active conversation |
| `/convo restore-files` | Re-load the active conversation's remembered file paths |
| `/convo archive [id]` | Hide from picker (JSONL retained) |
| `/convo delete <id> --confirm` | Delete metadata and store |

**Export transcript** (same pipeline as `engineering-hub journaler export`; default file target differs in chat)

| Command | Description |
| --- | --- |
| `/export` | Export `.journaler/conversation.jsonl` to a new `.org` file under `<org-roam>/conversation_exports/` |
| `/export …` | Flags: `--jsonl`, `--summarize`, `-o` / `--output`, `--note`, `--heading`, `--find-title`, `--new-node` (shell-style quoting supported) |
| `/export --help` | Print usage |

**Agent delegation**

| Command | Description |
| --- | --- |
| `/agent <type> <desc> [--project <id>] [--backend mlx\|claude]` | Delegate a task to a named agent and get the result inline. Types: `research`, `technical-writer`, `standards-checker`, `technical-reviewer`, `weekly-reviewer`, `latex-writer`, `code-engineer`, `zettelkasten-curator`, `rental-scout`, `blender`, `horn-iterator`. Interactive chat prompts for a `code_projects` id when `code-engineer` is missing `--project` (`n` = new repo, `s` = scratch). |
| `/project` / `/project list` | List registered code-engineer repositories |
| `/project new <name> <path> [--git-init]` | Register an existing directory as a `code_projects` id |
| `/project scratch [name]` | Create a git scratch dir under `{workspace}/scratch/` for drafting scripts and ideas |
| `/horn [sweep\|defaults] [--export csv\|org]` | Run the parametric horn sweep or show LVT defaults (local compute, no LLM) |
| `/history <query>` | Retrieve matching excerpts from prior Journaler chat logs (`conversation.jsonl`) and daily summaries |
| `/history --agent <type> [--backend mlx\|claude] <query>` | Dispatch retrieved prior-chat excerpts to a named agent for review, synthesis, or extraction |
| `/pipeline draft-section --section "<section>" [--project <id>] [--backend mlx\|claude] [--loop-limit <n>]` | Run the multi-stage report drafting pipeline — gathers pre-computed result files, drafts prose, audits compliance, reviews tone, and emits LaTeX; see [Report Drafting Pipeline](#report-drafting-pipeline) |
| `/agent_browse` | Interactive skill picker — arrow keys to browse agents, Enter to select, then type a task description |
| `/skills` | List all available agent delegation skills with descriptions and examples |
| `/integrate` | Run a Task-Integrator cycle now: interview inline in today's journal and propose approval-gated `@agent:` tasks; `/integrate status` shows awaiting/proposed/queued counts |
| `/topics` | Show Topic Finder status (pending interviews + confirmed taxonomy count); `/topics find` runs one classification cycle |
| `/tasks` | Show session queue proposals, or use `/tasks confirm`, `/tasks commit`, `/tasks reject N`, `/tasks edit N <text>`, `/tasks clear`, `/tasks rollback [N \| --all]` |
| `/queue <description>` | Shorthand to propose one overnight task (defaults agent to `research` until you edit/confirm); then `/tasks confirm` and `/tasks commit` |

**Zettelkasten proposals**

| Command | Description |
| --- | --- |
| `/zettel propose [days]` | Mine marked daily journals for reviewable atomic-note proposal buffers |
| `/zettel apply <proposal-json>` | Apply approved notes from a proposal batch into the org-roam directory |
| `/zettel status` | Show processed source spans and proposal batch count |

**Org-roam write operations**

| Command | Description |
| --- | --- |
| `/task <description>` | Add `- [ ] <description>` to today's journal under `* Overnight Agent Tasks` |
| `/done <fragment>` | Mark the first matching `- [ ]` item as `- [X]` with a `CLOSED:` timestamp |
| `/timesheet <hours> project "<project>" :: <description>` | Log hours to today's journal under `* Timesheet`, grouped by project |
| `/timesheet <hours> --project "<project>" --desc "<description>"` | Same as above, using flag syntax; add `--project-id <id>` to create a `django://project/<id>` link |
| `/timesheet export --month YYYY-MM --project "<project>"` | Export a final monthly timesheet org file from the configured template |
| `/note <heading> :: <text>` | Append text under a heading in today's journal (creates the heading if absent) |
| `/open` | Print the current `/edit` target path, if any |
| `/open clear` | Clear the session edit target |
| `/open today` | Set the edit target to today's daily journal (creates the file if missing) |
| `/open <path>` | Set target to an existing `.org` file; path must resolve under the configured org-roam directory |
| `/open <title fragment>` | Set target when exactly one file matches `#+title:` (substring, case-insensitive); otherwise list matches for disambiguation |
| `/edit <heading> :: <text>` | Append text under a heading in the note opened with `/open` (same ` :: ` delimiter as `/note`) |
| `/edit_browse` | Interactive file browser to set the `/edit` target — browse `.org` files, Enter to select |
| `/find <title fragment>` | Search all org-roam files for a case-insensitive `#+title:` match; prints matching paths |

`/timesheet` writes an append-only line such as `- [2026-05-07 Thu 22:55] 2.00h :: report drafting` under `* Timesheet` → `** Project X` in the daily journal. It also maintains an agent-searchable org-roam note at `<org-roam>/timesheets/timesheet-reference.org` tagged `:timesheet:agent-context:worklog:`; that reference groups entries by project, adds project heading tags such as `:project_42:`, and links back to the daily journal plus `django://project/<id>` when `--project-id` is provided. Each log also mirrors into a **monthly working note** at `<org-roam>/timesheets/YYYY-MM-<project-slug>.org` with `* Hours`, `* Notes`, and `* Review` sections for org-native review and `/edit`. The existing `/capture contracting-hours ...` template remains available when you want one org-roam node per contracting-hour entry instead.

**Monthly review chat flow (org-native)**

1. Log during the month with `/timesheet` (include `--project-id` when the project maps to Django).
2. Open the working note: `/open` with a title fragment such as `2026-07 Timesheet` or the path under `timesheets/`.
3. Discuss and edit in chat: `/edit Notes :: …`, `/edit Review :: …`, or delegate `/agent timesheet-reviewer reconcile July hours for project 42`.
4. Export the final client-facing month: `/timesheet export --month 2026-07 --project "LVT Phase B" --project-id 42`.
5. Optional: set `journaler.timesheet_export_template` in YAML to a customized org template (default: `timesheet_templates/monthly.org` in the repo).

Exported finals are written to `<org-roam>/timesheets/exports/YYYY-MM-<project-slug>-final.org` unless `-o <path>` is provided. The template uses `${placeholder}` fields (project, month, totals, entry lines/table, notes, review) filled from the monthly working note and reference ledger.

Examples:

```text
# Interactive journaler chat
/timesheet 2 project "Project X" :: report drafting and client coordination
/timesheet 0.5 --project "Project X" --desc "follow-up email and action items"

# Link the entry to a Django project reference
/timesheet 1.25 --project "LVT Phase B" --project-id 42 --desc "reviewed test data and updated report outline"

# Numeric project shorthand; logs under "Project 42" and links django://project/42
/timesheet 0.75 project 42 :: prepared field measurement checklist

# Export final monthly timesheet (template from journaler.timesheet_export_template)
/timesheet export --month 2026-07 --project "LVT Phase B" --project-id 42
/timesheet export --month 2026-07 --project "LVT Phase B" --template ~/templates/monthly.org -o ~/org-roam/timesheets/exports/custom-final.org
```

The persistent reference note is intentionally separate from the daily journal so agents can search across accumulated time logs by project, tags, and links. A project-linked entry in `<org-roam>/timesheets/timesheet-reference.org` looks like:

```org
* Timesheet
** [[django://project/42][LVT Phase B]] :project:project_42:
- [2026-05-07 Thu 22:55] 1.25h :: reviewed test data and updated report outline
  - Daily journal: [[file:/path/to/org-roam/journals/2026-05-07.org][2026-05-07.org]]
  - Project link: [[django://project/42][LVT Phase B]]
```

The same command works through the daemon HTTP `/chat` endpoint:

```bash
curl -X POST http://localhost:18790/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "/timesheet 2 --project \"Project X\" --desc \"report drafting\""}'
```

**General**

| Command | Description |
| --- | --- |
| `/help` | Show the full list of available slash commands |

Tasks added with `/task` use the `- [ ] @agent:` format understood by the Orchestrator, so they will be picked up and dispatched automatically. **`/tasks commit`** writes confirmed proposals to **`pending-tasks.org`** (path: `journaler.pending_tasks_file`, default **`workspace_dir/.journaler/pending-tasks.org`**), which the Orchestrator also scans in org mode. `/agent` runs immediately and returns output in the chat turn.

With **`journaler.default_task_mode: immediate`** (default), ordinary messages that describe agent work may be **classified** and **delegated inline** (no `/agent` prefix) unless you use explicit **queue** language (“run later”, “queue for tonight”, …) or **`/queue`**. With **`default_task_mode: propose`**, that auto-path is off; the model uses **`DISPATCH:`** lines and you confirm before the agent runs (interactive chat prompts **Run it? [y/N]**; HTTP `/chat` returns it as `proposed_dispatch` and runs it when the next message is a plain yes). If **`code-engineer`** runs without a valid `--project` (a `code_projects` key), interactive **`journaler chat`** prompts you to pick a registered repo, type **`n`** to register a directory, or **`s`** to create a scratch git workspace under `{workspace}/scratch/`, then retries. HTTP `/chat` and the TUI accept **`/project new`** / **`/project scratch`** with arguments instead of blocking on stdin. Chat-created repos are saved to **`code_projects.local.yaml`** beside `config.yaml`.

**`/model`** and **`/model_browse`** in interactive chat reload the MLX weights but **keep the delegator’s adapter in sync**, so `/agent --backend mlx` continues to use the active checkpoint (same behavior as HTTP `/chat` for `/model`). **`/export`**, **`/open`**, **`/edit`**, bare **`/convo`** (picker), and the **`/load_browse`** / **`/agent_browse`** / **`/edit_browse`** / **`/model_browse`** TUIs are in interactive **`journaler chat`** and **`journaler tui`**; the HTTP endpoint handles **`/model`**, **`/agent`**, **`/project`**, **`/convo`** (text subcommands only, no picker), **`/tasks`**, **`/queue`**, **`/timesheet`**, and **`/skills`**. **`/convo`** switches named conversations with per-convo JSONL history; loaded files reset on switch unless you **`/convo restore-files`**. **`/history`** searches prior chat excerpts; **`/convo`** switches the active session.

To persist files for long-term retrieval across sessions, use `engineering-hub load` instead (see [Load Files into Context](#6-load-files-into-context)).

### Agent Delegation

The Journaler can delegate tasks directly to any named agent personality and return the result inline in the chat conversation — no need to write a journal task and wait for the overnight Orchestrator run.

**Modes (see `journaler.default_task_mode` in config):**

- **`immediate`** — Prefer inline execution: a small structured classifier may route suitable user messages to **`AgentDelegator`** automatically. Explicit **queue** phrasing or **`/queue`** adds a **proposal** to the session planner instead (confirm with **`/tasks`** before **`commit`**).
- **`propose`** — Same as the earlier **DISPATCH** flow: the model suggests **`DISPATCH: /agent …`** and you confirm before running (interactive CLI); corpus and loaded files still apply to **`/agent`** and to delegated runs.

**Overnight queue:** Use **`/queue <description>`** or natural language that clearly defers work, then **`/tasks confirm`** and **`/tasks commit`** to append to **`pending-tasks.org`**. Roll back with **`/tasks rollback`**. The Orchestrator picks up unchecked items there on its next scan; completed tasks are moved under **`* Completed Agent Tasks`** in that file when the run finishes.

#### The `/agent` command

```text
/agent <type> <description> [--project <id>] [--backend mlx|claude] [--web|--no-web]
```

| Argument | Description |
| --- | --- |
| `<type>` | Agent personality: `research`, `technical-writer`, `standards-checker`, `technical-reviewer`, `weekly-reviewer`, `code-engineer`, … (`/skills` for the live list) |
| `<description>` | Free-text task description |
| `--project <id>` | Optional Django project ID for most agents (stored on the task; does **not** load Orchestrator-style Django + PDF corpus into the delegated prompt — use journal `@agent:` + `[[django://project/id]]` for that). **Required** for `code-engineer`: a key from `code_projects` (the local repo to edit). Interactive chat prompts to pick one, register a new directory (`n`), or create a scratch workspace (`s`) if it is missing or unknown. |
| `--backend mlx` | Use the local MLX model (reuses the Journaler's loaded model — no extra RAM) |
| `--backend claude` | Use the Claude API (requires `journaler.anthropic_api_key` or global `anthropic.api_key` / env) |
| `--web` | Query the configured local web search provider (SearXNG by default) and inject bounded results into the delegated prompt |
| `--no-web` | Disable web search for this invocation, even when `agent_web_search.enabled` is true |

The default backend is controlled by `journaler.agent_backend` in config (`"mlx"` uses the local model; set `"auto"` if you want Claude when a key is present, otherwise MLX). The `--backend` flag overrides this per-command.

Web search is local-first. The host process queries SearXNG, formats titles, URLs, snippets, and metadata as a `## Web search results (SearXNG)` context block, then the selected agent backend synthesizes from that block. With `--backend mlx --web`, reasoning stays on the resident MLX model; SearXNG only supplies retrieved snippets. If local search fails, `--web` stops the command unless `agent_web_search.anthropic_backup_enabled` is true and the selected backend resolves to Claude, in which case Anthropic server-side web search may be used as a fallback.

For **draft reports, protocols, executive summaries, and other client-facing Markdown deliverables**, use the **`technical-writer`** persona. The default Journaler system prompt and workspace layout describe **available agents**, **immediate vs queue** behavior, and practical routes: **`/agent technical-writer …`**, natural-language delegation in **immediate** mode, queue **`/task`** / journal lines with `@technical-writer:`, **`/queue`** + **`/tasks commit`** for **`pending-tasks.org`**, optional **`--project <id>`** for Django context, and **`/skills`** for full persona text. Delegated technical-writer runs use `prompts/technical-writer.txt`; saved artifacts often land under **`outputs/docs/`**.

#### Agent Reference

Each agent has a defined scope, output format, and set of practical invocations. Use `/skills` in the chat to see the live list.

---

**`research`** — Gather, synthesize, or summarize technical information from standards, prior reports, or external sources.
Output: markdown research document under `outputs/research/`.

```text
/agent research IBC 1207.3 occupant comfort requirements for multifamily --project 42
/agent research Compare ASTM E336-17a vs E336-23 changes to flanking path requirements
/agent research Find current FAA guidance on vertiport noise criteria --web
/agent research What STC ratings does IBC 1207.3 require for hotel guest rooms
```

---

**`technical-writer`** — Draft or revise client-facing deliverables: field reports, test protocols, executive summaries, specifications.
Output: markdown document under `outputs/docs/`. Use `--project` to inject Django project scope.

```text
/agent technical-writer draft executive summary for the Oak Street noise assessment --project 25
/agent technical-writer write a field report section covering the Phase 2 site visit findings
/agent technical-writer draft a scope-of-work letter for wall assembly testing at 200 Main St
/agent technical-writer revise the Introduction section to clarify the test standard citations
/agent technical-writer draft a response to reviewer comment #4 on the STC discrepancy
```

---

**`standards-checker`** — Audit a draft or set of conclusions against ASTM, ISO, and IBC citations.
Output: gap analysis with PASS / CONDITIONAL PASS / FLAG FOR REVIEW verdicts.

```text
/agent standards-checker audit ASTM citations in the attached draft report --backend mlx
/agent standards-checker verify the STC ratings in the Phase 1 report match E336-17a procedure
/agent standards-checker check IBC 1207.3 compliance for the proposed partition assembly specs
/agent standards-checker does our field protocol meet E1007-16 requirements for IIC testing
```

---

**`technical-reviewer`** — Peer review a draft document: produces a review comment set and a revised version.
Output: review comments + revised document under `outputs/docs/`.

```text
/agent technical-reviewer review the attached noise assessment report for technical accuracy
/agent technical-reviewer check the executive summary for clarity and correct standard references
/agent technical-reviewer review the protocol draft before we send it to the client
```

---

**`weekly-reviewer`** — Review the week across every kind of thread in the journal (work, side projects, career and job search, personal), surface open loops, and keep a **Topic Ledger** that carries threads from week to week.
Output: markdown weekly review under `outputs/reviews/`.

`engineering-hub weekly-review [--days N] [--focus TEXT]` builds the full context: the journals (including text above the first heading, and `**` subheadings), agent work, recent outputs, the vault's **Topic hubs** table (`CLAUDE.md` in the vault, with a kind per hub), the Journaler's `topics.yaml`, and the previous review's Topic Ledger. The ledger lists active threads with weeks running, **proposed hubs** for recurring threads with no home node, link suggestions, and headings whose content belongs to a different topic. Passages are classified by content, not by the heading they sit under.

**`career-coach`** (`@career:`, `@job-search:`) gets the vault's job-search hub note (any `life` hub whose name says job/career/resume) and the last three weeks of journal passages about the search, wherever they were written. Aliases now resolve for overnight journal tasks too, not just `/agent`.

```text
/agent weekly-reviewer summarize this week's work and open loops across all active projects
/agent weekly-reviewer what's the status of the LVT and Oak Street projects this week
/agent weekly-reviewer what deliverables are outstanding and which projects need follow-up
```

---

**`timesheet-reviewer`** — Reconcile monthly org-roam timesheet working notes against the reference ledger; propose missing entries and Notes/Review text before export.
Output: reconciliation summary under `outputs/timesheets/`. Run `/timesheet export` for the final templated org deliverable.

```text
/agent timesheet-reviewer reconcile July 2026 hours for project 42
/agent timesheet-reviewer review the monthly LVT timesheet and flag missing entries
/agent timesheet-reviewer draft Notes for the July timesheet after reconciling reference entries
/agent timesheets prepare month-end summary for LVT Phase B --project 42
```

---

**`latex-writer`** — Produce compilable `.tex` source for consulting deliverables with style-controlled preambles.
Output: `.tex` file under `outputs/latex/`. Accepts `--style`, `--template`, `--list-styles`.

```text
/agent latex-writer --style consulting-report draft field report for project 18
/agent latex-writer --style executive-summary draft exec summary for project 5
/agent latex-writer --list-styles
/agent latex-writer --template preamble-minimal scaffold a blank test protocol
```

---

**`code-engineer`** — Delegate software changes to the Pi coding agent in an isolated git worktree of a registered local repository. **Requires** `--project <name>` matching a `code_projects` key in config. Interactive `journaler chat` prompts you to pick a registered repo, type **`n`** to register an existing directory (optionally `git init`), or **`s`** to create a scratch git workspace under `{workspace}/scratch/` when the project label is missing or unknown. HTTP `/chat` and the TUI use `/project new <name> <path> [--git-init]` and `/project scratch [name]`. New ids are saved to `code_projects.local.yaml` beside `config.yaml` (merged on load). Output: review branch + unified diff artifact under `outputs/code/` — never merged to the default branch.

```text
/agent code-engineer add retry with backoff to the API client --project engineering-hub
/agent code-engineer fix the failing test in tests/test_parser.py --project myrepo
/project scratch latex-office-template
/project new myrepo ~/dev/myrepo --git-init
```

---

**`panning-for-gold`** — Mine a meeting transcript, brainstorm session, or raw notes for actionable ideas, evaluations, and PKM captures.
Output: gold-found markdown with ACT NOW / RESEARCH MORE / PARK IT / KILL IT triage.

```text
/agent panning-for-gold extract ideas from the attached site visit transcript
/agent panning-for-gold mine this brainstorm doc for anything worth capturing
```

---

**`zettelkasten-curator`** — Scan daily journal markers (`#idea`, `#extract`, `TODO extract`) and propose atomic org-roam notes with conservative link suggestions.
Output: proposal batch JSON + org review file under `outputs/zettelkasten/`.

```text
/agent zettelkasten-curator extract and propose atomic notes from this week's journals
/agent zettel review recent journals for #idea and #extract markers
```

---

**`lvt-task-extractor`** — Scan LVT project notes and journals for pending actions, categorized into Technical/CAD, Procurement, Coordination, and Documentation.
Output: markdown task checklist under `outputs/tasks/`.

```text
/agent lvt-task-extractor extract pending LVT actions from this week's journals
/agent lvt scan recent notes and produce the LVT pending actions list for Monday planning
/agent lvt what do I still owe LVT this week
```

---

**`coordination-analyst`** — Scan context for client coordination signals: tricky asks, scope implications, required deliverables, implied engineering tasks, and suggested response framing.
Output: structured markdown under `outputs/coordination/`.

```text
/agent coordination-analyst review this email from the Oak Street client about extra assemblies
/agent coord scan this week's journal for outstanding client coordination items
/agent coordination-analyst what engineering tasks does this client ask imply for project 32
/agent coord flag any scope drift indicators in the attached meeting notes
```

---

**`rental-scout`** — Manage the Bay Area rental search: read/update criteria, trigger listing scans, report scored top matches, clear the dedup database, and queue overnight tasks. Aliases: `rental`, `scout`, `housing`. **Tool-use agent** — requires structured tool calling; use `--backend claude` or `--backend auto` when the Journaler default is MLX (see [Bay Area Rental Scout](#bay-area-rental-scout)).

Output: markdown match report; org-mode digests ready for journal appends. Workspace set by `rental_scout.workspace_dir` (default `~/dev/rental_scout`).

```text
/agent rental-scout show today's top matches in Oakland
/agent rental-scout set max price to 3800 and require in-unit laundry
/agent rental --backend claude run a dry-run scan of craigslist and zumper
/agent rental-scout format the top 5 matches for my journal
/agent rental-scout how many listings have we seen, and from which sources?
/agent rental-scout --backend auto clear the dedup database and rescan Oakland
/agent rental-scout queue an overnight scan for tomorrow's digest
```

See [Bay Area Rental Scout](#bay-area-rental-scout) for setup, configuration, MCP wiring, and the full command reference.

---

**`blender`** — Inspect and visualize acoustic scenes in a live Blender 5.1+ session via Lab MCP (room geometry, SPL colormaps, receiver markers). Aliases: `3d`, `blender-mcp`. **Tool-use agent** — requires structured tool calling; prefer `--backend mlx` with `mlx_server.enabled` (or `--backend claude`). See [Blender MCP](#blender-mcp).

Check connectivity without delegating: `/blender status`.

```text
/blender status
/agent blender --backend mlx summarize the current scene and list receiver empties
/agent 3d --backend mlx apply a viridis SPL colormap to the wall mesh collection
/agent blender-mcp check MCP tools before editing materials on the room shell
```

See [Blender MCP](#blender-mcp) for setup and configuration.

---

**`horn-iterator`** — Parametric exponential-horn design screener for the LVT alert system: sweeps flare length and mouth width/height, computes cutoff frequency, mouth area, coverage/FOV, and low-frequency rolloff, then validates candidates against the LVT constraints. Aliases: `horn`, `horn-sweep`, `waveguide`. **Tool-use agent** — use `--backend claude` when the Journaler default is MLX. Computes locally (no external API).

Run deterministically without the LLM via the `/horn` slash command or the `engineering-hub horn` CLI.

```text
/horn defaults
/horn sweep --export csv
/agent horn-iterator --backend claude sweep the design space and rank the best LVT candidates
/agent horn --backend claude evaluate a 130mm exponential length with a 120x80mm mouth
```

See [Horn Iterator](#horn-iterator) for setup and configuration.

---

If no live backend is configured, the command falls back to writing the task to today's journal under `* Overnight Agent Tasks` for the Orchestrator to pick up on its next scan.

#### Backend selection

| Mode | Description |
| --- | --- |
| `"mlx"` (default) | Always the local model — the Journaler's already-loaded MLX model is reused via a thin adapter, so no second model is loaded and no extra RAM is consumed |
| `"claude"` | Always Claude API — errors if no key is configured |
| `"auto"` | Claude API if a key is configured, otherwise local MLX (previous default behavior) |

#### The `/skills` command

In **`journaler chat`**, type `/skills`. With the daemon, use `GET http://localhost:18790/skills` or send a chat message **`/skills`** over `POST /chat`. Each path lists loaded skills with descriptions and example invocations.

#### Skills system

Agent delegation capabilities are defined in the top-level `skills/` directory alongside `prompts/`. Each `.yaml` file describes one agent type:

```yaml
# skills/research.yaml
name: research
display_name: Research Agent
agent_type: research
description: |
  Gathers and synthesizes technical information from authoritative sources...
when_to_use:
  - User asks to research a topic or standard
  - User needs information about ASTM, ISO, IBC, or ANSI requirements
invocation_examples:
  - "/agent research IBC 1207.3 requirements --project 42"
  - "/agent research ASTM E336-17a vs E336-21 material differences"
```

To add a new delegation capability, drop a new `.yaml` file into `skills/` — no code changes needed. The Journaler loads all skill files when the **ConversationEngine** starts (**daemon** or **interactive `journaler chat`**) and injects a summary into the system prompt (including **when_to_use** hints) so the ambient model knows what it can delegate and how. **Custom** `.journaler/system_prompt.txt` overrides the default template; copy the `{context_snapshot}` placeholder and any delegation guidance you still want if you maintain your own file.

### Coordination Analyst Agent

The `coordination-analyst` agent scans provided context — emails, meeting notes, journal entries, project correspondence — for client coordination signals and produces a structured breakdown:

- **Core Ask**: what the client actually wants, stripped of politeness and ambiguity
- **Scope Implications**: what this adds or changes relative to the agreed project scope
- **Deliverables Required**: concrete outputs needed (report sections, drawings, test data)
- **Engineering Tasks**: specific org-TODO-ready tasks implied by the ask
- **Suggested Response Framing**: professionally framed reply language for the engineer
- **Risk / Urgency**: timeline pressure, relationship risk, downstream dependencies
- **Scope Drift Indicators**: cross-message patterns suggesting unstated expectations

**Invoke on demand:**
```
/agent coordination-analyst review the attached email thread from project 32
/agent coord scan this week's journal for outstanding client coordination items
```

**Run as a one-off CLI scan:**
```bash
engineering-hub journaler briefing --coordination-scan
```

Output is written to `.journaler/outputs/coordination/YYYY-MM-DD.md`. When the scheduled scan is enabled (`journaler.coordination_scan_enabled: true`, `coordination_scan_interval_min: 240`), the daemon runs the scan automatically and feeds results into the **coordination-liaison** persona's history store so they surface in the next Discussion Briefing.

### Topics Discussion Briefing

The Discussion Briefing generates a multi-persona roundtable over the day's shared project context. Each persona makes one LLM call, seeing the workspace context plus the running transcript from personas who spoke before it.

**Personas** are defined in the top-level `personas/` directory alongside `skills/`. Each `.yaml` file describes one org identity:

```yaml
# personas/project-manager.yaml
id: project-manager
display_name: "Alex (Project Manager)"
role_summary: "Tracks project timelines, budget health, client commitments, and blockers."
communication_style: "Direct and deadline-oriented. Flags pressure early."
areas_of_focus:
  - project timeline and milestone status
  - blocking issues and dependencies
  - scope changes and their schedule impact
system_prompt_suffix: |
  You are Alex, the Project Manager. Focus on: are we on track? Are any
  deadlines in danger? What do we need to decide or escalate today?
```

**Five personas ship out of the box:**

| Persona | Focus |
| --- | --- |
| Alex (Project Manager) | Schedule, risk, client commitments, blockers |
| Sam (Acoustic Engineer) | Measurement methodology, standards compliance, technical flags |
| Taylor (Client Liaison) | Communication quality, relationship health, outstanding client items |
| Jordan (Standards Reviewer) | ASTM/ISO/IBC compliance, citation accuracy, defensibility |
| Morgan (Coordination Liaison) | Client coordination signals, scope drift, implied tasks |

Three more, marked `discuss_only`, take part in [`@discuss`](#discussions-discuss) but not in this roundtable: Remy (Story Partner), Iris (Product Designer) and Kai (Software Engineer).

Each persona maintains an append-only history log under `.journaler/personas/{id}/history.jsonl`, injected back as past context in subsequent sessions for continuity across days.

**Generate on demand:**
```bash
engineering-hub journaler briefing --discussion
engineering-hub journaler briefing --latest-discussion
```

**Enable as a scheduled briefing** (runs before the morning briefing by default):
```yaml
journaler:
  discussion_briefing_enabled: true
  discussion_briefing_time: "08:45"
```

Output is saved to `.journaler/briefings/discussion-YYYY-MM-DD.md`. When `briefing_append_to_journal` is enabled (default), the discussion report is also upserted under `* Discussion Briefing` in today's org journal.

### Background Agent Work Loop

The Background Agent Work Loop closes the gap between briefings (which identify work) and agent execution (which does work). When enabled, the daemon extracts actionable tasks from morning and discussion briefings, queues them, and proactively delegates them through the existing `AgentDelegator` throughout the day.

#### How it works

1. **Task Extraction** -- After each morning or discussion briefing, the daemon runs an MLX extraction pass that identifies concrete tasks from the briefing content (agenda items, suggested paths forward, persona next-steps). Recent chat history from `conversation.jsonl` is included so the extractor can boost tasks the user has been discussing and skip tasks already addressed via interactive `/agent` commands.

2. **Background Queue** -- Extracted tasks are stored in `{state_dir}/background_queue/YYYY-MM-DD.json` with priority, suggested agent, and source tracking. Tasks are deduplicated against the existing queue.

3. **Work Loop** -- A scheduled tick (default: every 60 minutes) picks the highest-priority pending task, builds an enriched delegation context (briefing context + relevant chat history), and delegates via `AgentDelegator`. Output is written to `{state_dir}/outputs/background/YYYY-MM-DD/{task_id}.md`.

4. **Work Status** -- A rolling status file at `{state_dir}/agent_work_status/YYYY-MM-DD.md` tracks what was planned vs. accomplished, grouped by source (morning briefing, discussion briefing, journal tasks). This file is injected into both `get_current_context()` and `get_briefing_context()` so the chat model and tomorrow's briefing see what the background agent did.

5. **Enhanced EOD Summary** -- The end-of-day summary now incorporates the morning briefing agenda, background work status, and chat history to produce a reconciliation: what was planned, what got done, what the user engaged with, and what should seed tomorrow's briefing.

#### Configuration

```yaml
journaler:
  background_work_enabled: true            # off by default
  background_work_interval_min: 60         # check queue every hour
  background_work_max_tasks_per_day: 6     # cap to avoid runaway model usage
  background_work_auto_approve: true       # auto-delegate without confirmation
  background_work_agent_backend: "mlx"     # "mlx" | "claude" | "auto"
  background_work_chat_lookback_days: 3    # days of chat history for priority signals
```

When `background_work_auto_approve` is `false` (default), extracted tasks are logged but not delegated automatically -- the daemon reports them in the work status file for the user to review. Set to `true` for fully autonomous operation.

#### State files

```text
.journaler/
├── background_queue/        # Daily JSON task queues
│   └── YYYY-MM-DD.json
├── agent_work_status/       # Daily work status markdown
│   └── YYYY-MM-DD.md
└── outputs/background/      # Background agent output files
    └── YYYY-MM-DD/
        └── {task_id}.md
```

### Task-Integrator (inline call-and-response)

The Task-Integrator removes the need to remember the `- [ ] @agent-type: description` delegation syntax. You write free-form notes in your daily journal as usual; the integrator reads the whole note, interviews you inline, and converts your replies into correctly-formatted `@agent:` tasks — behind an approval checkbox.

#### How it works

1. **Read intake** -- Each cycle reads today's daily `.org` note, excluding the agent-managed sections (`task_integrator_excluded_sections`, e.g. `Agent Conversation`, `Overnight Agent Tasks`, `Timesheet`). New free-form content (deduplicated by content hash) becomes interview material.

2. **Interview** -- For implied or explicit tasks, an MLX pass writes 1-3 clarifying questions into an `* Agent Conversation` section, anchored by a `:CONV_ID:` drawer, with a `Reply (type your answer below this line):` marker.

3. **Resolution** -- When you type a reply inline under the marker, the next cycle drafts ready-to-run tasks as `- [ ] @agent: …` checkboxes under a `Proposed tasks (re: <id>)` block. You see the syntax but never write it.

4. **Approval** -- Tick a proposal's checkbox to approve it. On the next cycle (Mon-Fri by default), each approved task is appended to `* Overnight Agent Tasks`, where the existing Orchestrator pipeline picks it up — closing the delegation gap.

State lives in `{state_dir}/task_integrator/YYYY-MM-DD.json`; all org interaction is append-only to today's note.

#### Running it

- **Daemon:** set `task_integrator_enabled: true`; cycles run every `task_integrator_interval_min` minutes.
- **On demand:** type `/integrate` in **`journaler chat`** (or the TUI, or send `/integrate` over HTTP `POST /chat`) to run one cycle now. `/integrate status` shows today's awaiting/proposed/queued counts.

#### Configuration

```yaml
journaler:
  task_integrator_enabled: true              # off by default
  task_integrator_interval_min: 15           # cycle interval in the daemon
  task_integrator_conversation_section: "Agent Conversation"  # where Q&A + proposals go
  task_integrator_output_section: "Overnight Agent Tasks"     # where approved tasks are queued
  task_integrator_excluded_sections:         # daily-note headings treated as agent-managed
    - "Agent Conversation"
    - "Overnight Agent Tasks"
    - "Completed Agent Tasks"
    - "Pending Agent Tasks"
    - "Timesheet"
    - "Journaler Cross-References"
    - "Morning Briefing"
    - "Discussion Briefing"
    - "Daily Summary"
    - "Topic Hints"
    - "Topic Finder"
    - "Topic Map"
  task_integrator_max_questions: 3           # interview questions per topic
  task_integrator_weekdays_only: true        # only queue approved tasks Mon-Fri
  task_integrator_max_tokens: 1024           # model budget per interview/resolution call
```

#### Commands

| Command | Where | Description |
| --- | --- | --- |
| `/integrate` | `journaler chat`, `journaler tui`, HTTP `POST /chat` | Run one full cycle now (interview → resolution → approval) and report counts |
| `/integrate status` | `journaler chat`, `journaler tui`, HTTP `POST /chat` | Show today's `awaiting reply` / `proposed (awaiting approval)` / `queued` counts without running a cycle |

A manual `/integrate` is useful when you want an immediate pass after editing your note rather than waiting for the next daemon tick. Each phase is idempotent: already-interviewed content is skipped (content-hash dedup), an already-processed reply is not re-resolved (reply-hash tracking), and an already-queued proposal is not queued twice. `/integrate` echoes a one-line summary such as:

```text
Task-Integrator: asked 1 question set(s), wrote 0 proposal(s), queued 0 task(s); 1 thread(s) awaiting reply.
```

and `/integrate status` reports, for example:

```text
Task-Integrator status (2026-06-16): 1 awaiting reply, 0 proposed (awaiting approval), 0 queued.
```

#### Example interaction

Suppose your daily journal starts like this — you jotted a free-form note under `* Notes`:

```org
#+title: 2026-06-16

* Notes
Need to validate the new N4v3 horn geometry timing against the N4v2 build before the VVDN call.
```

**1. Interview.** On the next cycle (or after you run `/integrate`), the integrator reads the whole note minus the managed sections, recognizes an actionable topic, and appends an interview block to `* Agent Conversation`:

```org
* Agent Conversation
** [2026-06-16 Tue 09:15] N4v3 vs N4v2 horn timing validation
:PROPERTIES:
:CONV_ID: 7f3a9c21
:END:
Q1: Which acceptance threshold defines a passing timing comparison?
Q2: Do you need a written protocol, a data summary, or both before the VVDN call?
Q3: Is there a deadline tied to the VVDN call date?

Reply (type your answer below this line):

```

**2. Reply inline.** You answer directly in the note under the marker — in plain language, no syntax to remember:

```org
Reply (type your answer below this line):
Within 5% of the N4v2 timing. I want a short data summary plus a one-page protocol. VVDN call is Thursday, so I need it by Wednesday EOD.
```

**3. Resolution.** The next cycle detects the reply and drafts ready-to-run, approval-gated tasks under a proposal block (you see the `@agent:` syntax but never type it):

```org
** [2026-06-16 Tue 09:31] Proposed tasks (re: 7f3a9c21)
:PROPERTIES:
:PROPOSAL_FOR: 7f3a9c21
:END:
Tick a box to approve; approved tasks are queued to * Overnight Agent Tasks.
- [ ] @research: Compare N4v3 vs N4v2 horn timing data and report deviations against a 5% acceptance threshold
- [ ] @technical-writer: Draft a one-page timing-comparison test protocol for the N4v3 build ahead of the VVDN call
```

**4. Approval.** You tick the boxes you want (a normal org checkbox edit):

```org
- [x] @research: Compare N4v3 vs N4v2 horn timing data and report deviations against a 5% acceptance threshold
- [ ] @technical-writer: Draft a one-page timing-comparison test protocol for the N4v3 build ahead of the VVDN call
```

**5. Queue handoff.** On the next cycle (Mon–Fri by default), each approved proposal is appended to `* Overnight Agent Tasks` in the exact syntax the Orchestrator scans:

```org
* Overnight Agent Tasks
- [ ] @research: Compare N4v3 vs N4v2 horn timing data and report deviations against a 5% acceptance threshold
```

From here the existing [Orchestrator pipeline](#orchestrator-task-driven-agents) picks up the `@agent:` line and dispatches it like any other overnight task — the unticked proposal stays a proposal until you approve it.

### Topic Finder (interactive taxonomy)

Topic Finder is a slow, journal-native conversation that classifies new notes so later briefings and chat do not mix life events (moving, family) with client projects. It is a sibling of the Task-Integrator: same append-only `* Heading` + `:CONV_ID:` + reply-marker protocol, different job.

Heading-frequency clustering still runs in the scanner, but those strings are **silent seeds** only. They are no longer injected as `Cross-Journal Content Trends`. The model may ask about a candidate; it must not treat it as a confirmed theme.

Confirmed topics persist in `.journaler/topics.yaml` across days. A new daily note that continues an already-classified theme (matching the topic name, alias, or a prior attached heading) is attached to that theme without re-asking its kind. Today's `* Topic Map` is seeded from the YAML even when nothing new is confirmed. An unanswered Topic Finder thread from a prior day blocks a restart interview so the same disambiguation is not asked again.

#### How it works

1. **Intake** -- Each cycle reads today's daily note minus agent-managed sections, plus unlabeled heuristic seeds. At most **one** interview is open at a time (default interval 30 minutes, max 2 questions).
2. **Interview** -- Questions go under `* Topic Finder`, anchored by `:CONV_ID:`, with `Reply (type your answer below this line):`. The prompt forces kind (`work` / `project` / `life` / `personal` / `meta`) and an explicit "unrelated / coincidental timing" option. Same-day proximity is not relatedness.
3. **Confirm** -- Your inline reply updates `.journaler/topics.yaml` and upserts `* Topic Map` (tags + drawers). `parent` / `related` are written only when the reply endorses those links.
4. **Context** -- Live chat and the morning briefing inject **Confirmed Topics** from the YAML file. Continuing Threads memory search uses confirmed names, not raw heading frequency.

#### Running it

- **Daemon:** set `topic_finder_enabled: true`; cycles run every `topic_finder_interval_min` minutes.
- **On demand:** `/topics` (status) or `/topics find` (one cycle) in `journaler chat`, the TUI, or HTTP `POST /chat`.

#### Configuration

```yaml
journaler:
  topic_finder_enabled: true
  topic_finder_interval_min: 30
  topic_finder_conversation_section: "Topic Finder"
  topic_finder_map_section: "Topic Map"
  topic_finder_max_questions: 2
  topic_finder_max_tokens: 1024
```

Proactive topic scout (`proactive_topic_scout_enabled`) defaults to **false** so it does not duplicate Finder questions under `* Topic Hints`.

#### Commands

| Command | Where | Description |
| --- | --- | --- |
| `/topics` | `journaler chat`, `journaler tui`, HTTP `POST /chat` | Show pending interviews and confirmed taxonomy count |
| `/topics find` | same | Run one cycle (resolve a reply if present, else ask about one new heading/seed) |
| `/topics status` | same | Same as bare `/topics` |

### LaTeX Writer Agent

The `latex-writer` agent produces compilable `.tex` source files for consulting deliverables — field reports, test protocols, executive summaries, and design specifications. Invoke it inline from the Journaler or queue it as an Orchestrator task.

#### Output modes

| Keyword | Behaviour |
| --- | --- |
| `draft` (or none) | Full paragraph content with `\placeholder{}` for any missing data |
| `outline` / `skeleton` | Section headings + `\begin{itemize}` bullet stubs |
| `scaffold` | Section headings only with `% TODO:` comments |

#### Style and template selection

Every invocation accepts two optional flags that control the LaTeX preamble and section structure used by the agent:

| Flag | Effect |
| --- | --- |
| `--style <name>` | Load a named style profile from `latex-styles/<name>.yaml` |
| `--template <stem>` | Load a raw `.tex` preamble partial from `latex-templates/<stem>.tex` (overrides `--style` when both are given) |
| `--list-styles` | Return a listing of all available styles and templates without running the agent |

The selected preamble **replaces** the default `<preamble_template>` block in the agent's system prompt before the request is sent, so the agent uses it exactly. Any `section_structure` field in the style YAML is also injected as a hint that takes precedence over the default chapter/section skeleton.

**Available styles** (out of the box):

| Name | Class | Best for |
| --- | --- | --- |
| `consulting-report` *(default)* | `report` | Standard acoustic consulting deliverables — 1-inch margins, natbib, booktabs, siunitx |
| `executive-summary` | `article` | Client-facing 2–6 page summaries — lean packages, renamed abstract, `\section{}` only |
| `technical-spec` | `report` | Detailed specifications — enumitem requirement lists, cleveref, listings, single-spacing |

**Available preamble templates** (raw `.tex` partials):

| Stem | Description |
| --- | --- |
| `preamble-consulting` | Mirrors the `consulting-report` style as a reusable `.tex` file |
| `preamble-minimal` | Minimal compilable preamble for quick scaffolds |

#### Invocation examples

```text
# List what's available
/agent latex-writer --list-styles

# Default style (consulting-report)
/agent latex-writer draft report for ASTM E336 field test --project 12

# Named style
/agent latex-writer --style executive-summary draft exec summary for project 5
/agent latex-writer --style technical-spec scaffold STC-55 wall assembly spec

# Raw preamble template
/agent latex-writer --template preamble-minimal scaffold quick outline --project 7
```

#### Adding your own styles

Drop a new `.yaml` file into `latex-styles/` following the schema below — no code changes needed:

```yaml
name: my-style
display_name: "My Custom Style"
description: "One-line description shown by --list-styles"
document_class: report
class_options: "12pt,letterpaper"
template_file: null           # optional: stem of a file in latex-templates/
packages:
  - { name: geometry, options: "margin=1in" }
  - { name: booktabs }
  # ... additional packages ...
custom_commands:
  - '\newcommand{\placeholder}[1]{\textbf{\textcolor{red}{[INSERT: #1]}}}'
title_block:
  title: "TITLE"
  author: "FIRM NAME \\\\ Acoustic Engineering Consulting"
  date: "\\today"
section_structure: |
  Optional hint injected into the agent's system prompt describing
  the preferred chapter/section hierarchy for this style.
```

If `template_file` points to a `.tex` file in `latex-templates/` (e.g. `template_file: preamble-consulting.tex`), that file's content is used as-is and the `packages`/`custom_commands`/`title_block` fields are ignored. This is the fastest way to lock in an exact preamble you've already tuned.

Outputs land under `outputs/latex/` with a `.tex` extension. If `pdflatex` is on your `$PATH`, compilation is attempted automatically and a one-line validation summary is appended to the agent response.

### Report Drafting Pipeline

The `/pipeline draft-section` command chains four specialized agents into a single automated workflow for drafting a section of a technical consulting report. All numeric calculations (dB levels, compliance margins, measurement averages) are performed by **external Python scripts or simulators before the pipeline is invoked**. The pipeline receives only finalized result tables and produces prose.

#### Scope boundary

| Responsibility | Owner |
| --- | --- |
| Field measurements, Leq/L90/L10 averages | External Python scripts |
| CadnaA / simulation model output | External simulator |
| dB calculations, compliance pass/fail math | External Python scripts |
| Collecting and routing finalized tables | `DataGatherer` (`context/data_gatherer.py`) |
| Drafting prose + flagging relevant metrics | `technical-writer` persona |
| Auditing prose claims against standard limits | `standards-checker` persona |
| Reviewing for professional tone | `technical-reviewer` persona |
| Final LaTeX formatting | `latex-writer` persona |

#### How it works

1. **Gather** — `DataGatherer` scans `outputs/staging/project-{id}/` (files produced by `engineering-hub load` / ingest) and classifies them by keyword heuristic: regulatory criteria (HDOH, FAA, zoning limits), simulation output (CadnaA, predicted levels), equipment specs (SWL, manufacturer data), and field measurement results (Leq, L90, ambient). Files are read verbatim — no arithmetic.
2. **Draft** — `technical-writer` receives the classified data bundle and drafts prose for the named section. It identifies which metrics are most relevant to the project's compliance goal but does not compute or modify any numeric values.
3. **Audit (with loop-back)** — `standards-checker` audits the draft against the applicable regulatory limits. If it finds `NON-COMPLIANT` items, it returns specific corrections and the pipeline loops back to the writer with those audit notes (bounded by `--loop-limit`, default 2 retries). If compliance cannot be achieved within the retry limit, a `PIPELINE_FAILED_*.md` artifact is written under `outputs/pipeline/` for manual review.
4. **Review** — `technical-reviewer` checks the compliant draft for professional tone, appropriate hedging language, and defensibility.
5. **Format** — `latex-writer` renders the reviewed prose as a LaTeX section with proper `tabular` environments, column headers, and footnotes.

The final artifact is written to `outputs/pipeline/pipeline_<slug>_<timestamp>.md` (Markdown intermediate) or `.tex` (after the LaTeX stage).

#### Slash command

```text
/pipeline draft-section --section "6.0 Noise Impacts" --project 42
/pipeline draft-section --section "3.0 Existing Conditions" --project 42 --backend claude --loop-limit 3
```

| Flag | Description |
| --- | --- |
| `--section "<label>"` | Report section identifier (required) |
| `--project <id>` | Django project ID for staging directory lookup |
| `--backend mlx\|claude` | Agent backend for all stages (default: `auto`) |
| `--loop-limit <n>` | Maximum standards-checker retries (default: 2) |

When no live delegator is configured (no API key, no MLX model loaded), the command queues a `@pipeline:` TODO to `pending-tasks.org` for the Orchestrator to pick up.

#### CLI command

```bash
engineering-hub journaler pipeline draft-section \
  --section "6.0 Noise Impacts" --project 42 --backend claude

engineering-hub journaler pipeline draft-section \
  --section "3.0 Existing Conditions" --project 42 --loop-limit 3
```

#### Preparing data files

Place pre-computed result files in the project's staging directory before running the pipeline:

```bash
# Ingest a file so it appears in outputs/staging/project-42/
engineering-hub load path/to/cadnaa_results.csv --project 42

# Or copy files directly (CSV, Markdown, plain text, .tex)
cp results/ambient_summary.csv outputs/staging/project-42/
cp results/hdoh_criteria.md outputs/staging/project-42/
```

`DataGatherer` classifies files on the following first-match keyword order (most specific first):

| Category | Example keywords |
| --- | --- |
| `regulatory` | `HDOH`, `FAA`, `ASHRAE`, `zoning`, `noise limit`, `dB limit`, `Class B` |
| `simulation_output` | `CadnaA`, `predicted`, `propagation`, `receiver`, `noise map` |
| `equipment_specs` | `SWL`, `sound power`, `manufacturer`, `HVAC`, `RTU`, `datasheet` |
| `field_results` | `Leq`, `L90`, `L10`, `ambient`, `monitoring`, `dBA`, `octave band` |
| `unclassified` | anything else |

#### Diagnostic tasks

The `diagnostics/context_pipeline_tasks.yaml` includes five pipeline-specific tasks that exercise each stage in isolation — including a deliberate `NON-COMPLIANT` standards-checker case to verify the loop-back path. Run with:

```bash
engineering-hub diagnostic context-pipeline --dry-run-context-only -v
```

### Org-Roam Write Skill

The Journaler's system prompt is enriched when the engine starts with a `## Workspace Layout` block that tells the model:

- The absolute paths of `org_roam_dir`, `workspace_dir`, and the daily journal directory
- Org-roam format conventions: `:PROPERTIES:/:ID:/END:` drawer, `#+title:`, `#+filetags:`, heading levels, `TODO`/`DONE` keywords, active (`<…>`) and inactive (`[…]`) timestamp formats, `CLOSED:` annotation
- The `@agent:` task syntax the Orchestrator picks up
- A **Draft reports (Markdown)** note: routing long-form prose to **`technical-writer`**, Markdown output, and typical **`outputs/docs/`** placement
- All available slash commands

Unless you override `system_prompt.txt`, the base Journaler role also asks the model to **propose concrete tasking paths** (inline `/agent`, journal `/task`, project id) when the user is heading toward written deliverables.

This means the model can suggest correctly-formatted org content in its responses, and the user can immediately write it with the corresponding slash command. The write functions (`org_writer.py`) enforce consistent formatting — UUID `:ID:` properties, `YYYYMMDDHHMMSS-slug.org` filenames, proper `CLOSED:` timestamps — regardless of what the model outputs.

### State Files

The Journaler writes to `<workspace_dir>/.journaler/`:

```text
.journaler/
├── state.json           # Canonical path keys, mtimes, and SHA-256 content hashes for incremental scanning
├── context_cache.json   # Compressed rolling context snapshot
├── conversation.jsonl   # Full chat history log (all turns, including archived/compressed)
├── briefings/           # Generated morning briefings (YYYY-MM-DD.md)
├── topic_hints/         # Auto-generated conversation starters after significant scans (scout; off by default)
├── topics.yaml          # Durable Topic Finder taxonomy (user-confirmed themes)
├── topic_finder/        # Per-day Topic Finder interview state (YYYY-MM-DD.json)
├── daily_summaries/     # End-of-day conversation summaries (YYYY-MM-DD.md)
├── background_queue/    # Daily JSON task queues extracted from briefings (YYYY-MM-DD.json)
├── agent_work_status/   # Daily background agent work status (YYYY-MM-DD.md)
├── outputs/background/  # Background agent output files (YYYY-MM-DD/{task_id}.md)
├── review_queue/        # Director queue: pending/ and done/ items (one JSON each)
└── director/state.json  # Director job last-run times and reviewed notes
```

`conversation.jsonl` is append-only and serves as the permanent audit trail. Archived and compressed turns are written here even after the in-memory history is cleared, so any day's conversation can be reconstructed from the log. Use **`engineering-hub journaler export`** to turn this file into org-mode: by default a deterministic **raw** transcript (headings plus `#+begin_src text` blocks per turn) on **stdout**; with **`--summarize`**, a single model pass adds **`* Summary`** and **`* Open TODOs`** (`- [ ]` items). In **`journaler chat`**, bare **`/export`** (no `-o` / `--note` / `--find-title` / `--new-node`) writes a new roam node under **`conversation_exports/`** instead of printing into the session. Target an existing file with **`--note`** or **`--find-title`** (substring match on `#+title:` under `org_journal_dir`'s parent), or **`--new-node`** to create a new org-roam node under that roam directory. Override the transcript path with **`--jsonl`**. See **`engineering-hub journaler export --help`** for all flags.

### PDF reference corpus (vector DB / RAG)

The hub can attach **PDF reference chunks** from a pre-ingested database (`corpus.db`, produced by the **libraryfiles-corpus** project). Query-time embeddings use the same Ollama host and embed model as **`memory.*`** (`ollama.host`, `ollama.embed_model`). Enable and point at the DB in `config.yaml`:

```yaml
corpus:
  enabled: true
  db_path: "~/path/to/corpus.db"
  search_k: 5          # max chunks merged into the prompt
  threshold: 0.40      # minimum cosine similarity (0–1)
```

See [config/config.example.yaml](config/config.example.yaml) for the full commented block.

#### How retrieval is wired

| Path | When it runs | Query text | Where chunks appear |
| --- | --- | --- | --- |
| **Journaler chat** (`journaler start` HTTP `/chat`, **`journaler chat`**) | Every normal user turn (not slash commands) | The **entire user message** is embedded and searched | Appended to the **system** prompt for that turn only (`ConversationEngine.chat`) |
| **Inline `/agent` delegation** | Each `/agent` run when `corpus.enabled` is true and the corpus is available | The delegated task description | Added to the delegated `AgentWorker` context before the task block |
| **Orchestrator agents** (`engineering-hub start`, `run-once`) | Each dispatched `@agent:` task after Django context is loaded | **`task.description`** plus optional **`task.context`** | Concatenated into the formatted context string after the memory block (`ContextManager` → `ContextFormatter`) |

**Not covered by these paths:** morning **`journaler briefing`** and **`journaler export --summarize`** (single-shot completion).

#### `/agent` delegation and corpus

Inline **`/agent`** now receives Journaler-loaded files and task-matched PDF corpus excerpts in its delegated context. The `--project` flag is still stored on the task (for output paths and future use), but it does not trigger full Orchestrator-style Django context via `ContextManager.format_for_agent`.

**Practical implications:**

- For **PDF RAG + persona in one shot**, use **`/agent`** directly; the delegated task description is searched against the corpus.
- For **Django + PDF RAG + agent prompt**, queue an **`@agent:`** line in the journal with **`[[django://project/<id>]]`** so the **Orchestrator** builds full context.

#### Best practices

1. **Keep Ollama and the embed model running** (`ollama pull <embed_model>`). If the embedder is down, corpus search returns nothing; startup logs warn when the DB is missing or the service is unavailable.
2. **Journaler turns:** The model embeds the **full** message. Prefer one focused question (or a short paragraph listing synonyms/acronyms) over a no-op greeting — otherwise similarity can be weak or noisy.
3. **Orchestrator tasks:** Put searchable substance in the **task line** (and extra phrasing in task `context` if your notes format supports it). The search does not see the whole journal entry, only the task fields passed into context build.
4. **Tune `search_k` and `threshold`:** Raise `threshold` if you get irrelevant chunks; raise `k` slightly if recall is too thin. Corpus defaults are slightly stricter than workspace memory (`memory.threshold` vs `corpus.threshold`).
5. **Budget:** In **`journaler chat`**, **`/status`** / **`/budget`** reports **Corpus injection** token usage so you can see when RAG is eating context.

#### Example prompts (Journaler chat)

Use wording that matches how references are written in your ingest (section titles, standard numbers, defined terms).

```text
What does ASTM E336 require for reverberation room volume qualifications?
Summarize the field measurement procedure for impact insulation class in the reference corpus.
IBC 1207.3 — occupant exposure limits and how they relate to NC curves.
Define "normalized impact sound pressure level" as used in our lab reports.
```

#### Example task lines (Orchestrator / journal)

Corpus query = task **description** + optional **context**:

```org
* Overnight Agent Tasks
- [ ] @standards-checker: Verify ASTM E1007-16 vs E1007-22 delta for tapping machine calibration [[django://project/42]]
- [ ] @research: IBC acoustical privacy requirements for adjacency between conference rooms and open offices
```

## Orchestrator: Task-Driven Agents

The Orchestrator watches your workspace for `@agent:` task lines — in **org mode**, both **daily journals** and the Journaler file **`pending-tasks.org`** (headings **`Overnight Agent Tasks`** / **`Pending Agent Tasks`** per config) — and dispatches them to specialized agents.

### Task Format (org-roam mode)

In your daily `.org` journal files under a `* Overnight Agent Tasks` heading:

```org
* Overnight Agent Tasks
- [ ] @research: Look up IBC 1207.3 amendments [[django://project/42]]
- [ ] @technical-writer: Draft response to reviewer comment #4
- [X] @research: Already completed task (skipped)
```

The Journaler maintains a separate queue file (default **`workspace_dir/.journaler/pending-tasks.org`**) with a **`* Pending Agent Tasks`** section. Tasks committed from **`journaler chat`** via **`/tasks commit`** use the same `- [ ] @agent:` checkbox line shape; the Orchestrator does not need changes to dispatch them. Optional **`:PROPERTIES:`** drawers (e.g. **`:SESSION_ID:`**) are for Journaler bookkeeping and rollback.

### Agent Types

| Agent | Purpose |
| --- | --- |
| `research` | Gather and synthesize technical information, summarize standards |
| `technical-writer` | Draft reports, protocols, and technical documentation |
| `standards-checker` | Verify compliance with ASTM/ISO standards |
| `technical-reviewer` | Review technical documents for accuracy |
| `latex-writer` | Produce compilable `.tex` source files with named style/template selection |

### Context pipeline diagnostic

Use this to verify what the Orchestrator actually passes into agents (Django block, memory/corpus/template sections) without relying on console DEBUG scrollback — DEBUG logs still only summarize retrieval; the harness **writes the full formatted string** to disk.

**CLI** (default task file: [diagnostics/context_pipeline_tasks.yaml](diagnostics/context_pipeline_tasks.yaml)):

```bash
engineering-hub diagnostic context-pipeline --tasks diagnostics/context_pipeline_tasks.yaml --max-tasks 10 -v
engineering-hub diagnostic context-pipeline --dry-run-context-only -v
engineering-hub diagnostic context-pipeline --context-audit-prompt -v   # append CONTEXT AUDIT block to system prompts
```

Global `-v` / `--verbose` enables DEBUG logging for the rest of the hub. Use `--docker` / `--no-docker` / `--llm-provider` like `run-once`.

**Artifacts** (per run): `{workspace_dir}/outputs/diagnostics/context-pipeline/<run_id>/` — each task folder contains `formatted_context.txt`, `task.json`, `checklist.json`, optional `corpus_audit_excerpt.jsonl`, and after execution `result.json` / `agent_response.md`. Run root has `summary.json`.

**While running `start` / `run-once`** (same artifact layout for each dispatched task), enable in `config.yaml`:

```yaml
diagnostics:
  context_pipeline:
    enabled: true
    context_audit_prompt: false   # optional: same as --context-audit-prompt
    debug_context_max_chars: 50000
```

Environment overrides: `ENGINEERING_HUB_CONTEXT_PIPELINE_DIAGNOSTIC_ENABLED`, `ENGINEERING_HUB_DIAGNOSTIC_CONTEXT_AUDIT_PROMPT`.

Operator playbook (parallel Cursor sub-agents, optional evaluator JSON): [diagnostics/RUNBOOK.md](diagnostics/RUNBOOK.md).

## Docker Container Execution

Agent tasks can run in isolated Docker containers instead of the host process. This provides resource limits, network isolation, and a clean execution environment for each task.

### Architecture

The system uses a hybrid model:

- **MLX tasks** always run on the host (requires Apple Silicon Metal — not available in Linux containers)
- **Anthropic tasks** can run in containers (HTTP API calls to Anthropic)
- **Ollama tasks** can run in containers (HTTP API calls to the Ollama service on the Docker network)

The Orchestrator and Journaler always run on the host. Only the agent task execution step is containerised.

### Quick Start

```bash
# 1. Start the Ollama service (provides local model inference to containers)
docker compose up -d

# 2. Pull a model into Ollama
docker compose exec ollama ollama pull llama3.1:8b

# 3. Build the task runner image
engineering-hub docker build

# 4. Run the orchestrator with Docker execution
engineering-hub start --docker --llm-provider ollama
```

### Configuration

Add a `docker:` section to your `config.yaml`:

```yaml
llm_provider: "ollama"

ollama:
  host: "http://localhost:11434"
  chat_model: "llama3.1:8b"

docker:
  enabled: true
  task_image: "engineering-hub-task:latest"
  network: "engineering-hub-net"
  cpu_limit: 2.0
  memory_limit: "2g"
  task_timeout: 300
  max_concurrent: 3
  ollama_host: "http://ollama:11434"
```

### CLI Commands

```bash
# Build the task runner Docker image
engineering-hub docker build

# Show Docker status (image, running containers, connectivity)
engineering-hub docker status

# Clean up stopped task containers
engineering-hub docker prune

# Override docker execution from CLI (regardless of config)
engineering-hub start --docker
engineering-hub run-once --docker --llm-provider ollama
engineering-hub start --no-docker   # force local even if config says docker
```

### How It Works

1. The Orchestrator's `TaskRouter` checks `docker_enabled` and `llm_provider`
2. For containerisable providers (Anthropic, Ollama), it serialises the task payload to JSON
3. `DockerExecutor` spawns an ephemeral container with:
   - The payload mounted read-only at `/task`
   - A writable `/output` volume for results
   - API keys injected via environment variables (never baked into the image)
   - CPU, memory, and timeout limits enforced by Docker
   - The `engineering-hub-net` Docker network for Ollama/API access
4. The `task_runner.py` entry point inside the container reads the payload, runs the LLM backend, and writes `result.json`
5. The host reads the result and continues the normal orchestrator flow (memory capture, roam wrappers, etc.)

### Networking

- **With Docker Compose Ollama**: Task containers reach Ollama at `http://ollama:11434` via the shared `engineering-hub-net` network
- **With host Ollama**: Task containers use `http://host.docker.internal:11434` (set `docker.ollama_host` accordingly)
- **Anthropic API**: Containers make outbound HTTPS calls to `api.anthropic.com`

## Bay Area Rental Scout

Engineering Hub integrates with the separate **rental-scout** pipeline project (typically cloned to `~/dev/rental_scout`). Hub does **not** scrape listings itself — it orchestrates the pipeline via a shared service layer exposed to Journaler agents, the Orchestrator, and external MCP clients.

```text
┌─────────────────────┐     ┌──────────────────────────────┐     ┌─────────────────────┐
│ Cursor / Journaler  │────▶│ engineering_hub.rental_scout │────▶│ ~/dev/rental_scout  │
│ /agent rental-scout │     │ .service (criteria, scan,    │     │ main.py, criteria,  │
│ engineering-hub     │     │  digest queries)             │     │ seen_listings.db    │
│ mcp-server          │     └──────────────────────────────┘     └─────────────────────┘
└─────────────────────┘
```

### Prerequisites

1. **Clone the rental-scout project** into your workspace (default `~/dev/rental_scout`).
2. **Create and install its virtualenv** (Playwright and scraper deps live here, not in Engineering Hub):

```bash
cd ~/dev/rental_scout
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m playwright install chromium
cp .env.example .env   # then edit API keys / LLM settings
```

3. **Configure listing scoring** in `rental_scout/.env`:
   - `LLM_PROVIDER=anthropic` + `ANTHROPIC_API_KEY` (default), or
   - `LLM_PROVIDER=ollama` + `OLLAMA_URL` / `OLLAMA_MODEL` for local scoring

4. **Point Engineering Hub at the workspace** in `config.yaml` (or rely on the default):

```yaml
rental_scout:
  workspace_dir: "~/dev/rental_scout"
  # Optional — auto-detected when {workspace_dir}/.venv/bin/python exists:
  # python_path: "~/dev/rental_scout/.venv/bin/python"
```

`rental_run_scan` uses `{workspace_dir}/.venv/bin/python` when present, sets `cwd` to the workspace (so `.env` loads), and exports `RENTAL_SCOUT_WORKSPACE`.

### Agent tools (via `/agent rental-scout`)

All eight rental tools are available in-process when the backend supports tool calling:

| Tool | Purpose |
| --- | --- |
| `rental_get_criteria` | Read current search settings |
| `rental_update_criteria` | Patch cities, price, bedrooms, amenities |
| `rental_run_scan` | Run the scrape + score pipeline (may take several minutes) |
| `rental_get_top_matches` | Read scored matches from the latest digest |
| `rental_get_listing_stats` | Dedup DB stats and last-scan metadata |
| `rental_format_digest_for_org` | Top matches as org-mode text |
| `rental_clear_seen_listings` | Reset dedup DB (`confirm=true` required) |
| `rental_add_journal_task` | Queue an `@rental-scout` org task for the Orchestrator |

**Backend note:** Rental-scout is a tool-use agent. With Journaler default `agent_backend: "mlx"`, delegation falls back to single-shot text without real tool calls. For scans and criteria changes, prefer:

```text
/agent rental-scout --backend claude show today's top matches
/agent rental-scout --backend auto run a dry-run scan of craigslist
```

Or set `journaler.agent_backend: "auto"` in config. For Orchestrator-dispatched org tasks, use `llm_provider: "anthropic"` or `llm_provider: "ollama"` with a tool-capable chat model.

#### Sample Journaler commands

```text
# Read settings and recent matches (no new scan)
/agent rental-scout what are my current search criteria?
/agent rental-scout show today's top matches in Oakland with score >= 7

# Adjust criteria, then scan
/agent rental-scout --backend claude set max price to 3800 and require in-unit laundry
/agent rental-scout --backend claude run a full scan of craigslist, redfin, and zumper

# Preview without marking listings seen or sending digest
/agent rental --backend claude run a dry-run scan of craigslist

# Stats and journal output
/agent rental-scout how many listings have we seen, and from which sources?
/agent rental-scout format the top 5 matches for my journal

# Reset dedup after changing cities (agent should confirm with user first)
/agent rental-scout --backend claude clear the seen-listings database and rescan

# Queue for Orchestrator instead of running immediately
/agent rental-scout queue an overnight scan for tomorrow morning
```

Org tasks written by `rental_add_journal_task` use the format:

```org
* Overnight Agent Tasks
- [ ] @rental-scout: run rental scan for Oakland
```

## Blender MCP

Engineering Hub connects to a **running Blender 5.1+ session** with the [Blender Lab MCP](https://www.blender.org/lab/mcp-server/) add-on (TCP bridge at `127.0.0.1:9876` by default). Hub does not start Blender — it sends null-byte-delimited JSON execute requests from Journaler agents and exposes the same tools through `engineering-hub mcp-server`.

```text
┌─────────────────────┐     ┌──────────────────────────────┐     ┌─────────────────────┐
│ journaler chat      │────▶│ engineering_hub.blender      │────▶│ Blender + Lab MCP   │
│ /agent blender      │     │ .service (health, execute)   │     │ (TCP :9876)         │
│ /blender status     │     └──────────────────────────────┘     └─────────────────────┘
└─────────────────────┘
```

### Prerequisites

1. Install and enable the Lab MCP add-on in Blender 5.1+ (Extensions → Blender Lab / MCP).
2. Start the MCP server from the add-on preferences (or leave Auto Start on). Default: `127.0.0.1:9876`.
3. Enable integration in `config.yaml` (defaults are already Lab MCP):

```yaml
blender:
  enabled: true
  host: "127.0.0.1"
  port: 9876
  connect_timeout_s: 10
```

**Security:** Lab MCP executes generated Python in your open `.blend` file. Work on backed-up files and confirm destructive operations. Legacy dcc-mcp keys (`mcp_url`, `tool_denylist`, …) are ignored if present.

### Agent tools (via `/agent blender`)

| Tool | Purpose |
| --- | --- |
| `blender_health` | TCP connection check and Blender version |
| `blender_list_tools` | Fixed Hub catalog (Lab has no remote tool list) |
| `blender_execute` | Run `bpy` Python that assigns a dict to `result` |

**Backend note:** `@blender` is a tool-use agent and needs structured tool calling.

**Local (recommended on Apple Silicon):** `mlx_server.enabled` defaults to true. Interactive Journaler prompts to start `mlx_lm.server` when it is down; you can also run it yourself so chat and `/agent` share an OpenAI-compatible endpoint with real `tool_calls`:

```yaml
mlx_server:
  enabled: true
  base_url: "http://127.0.0.1:8081/v1"   # not 8080 (SearXNG default)
```

```bash
mlx_lm.server --model mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit \
  --host 127.0.0.1 --port 8081 --max-tokens 4096
```

```text
/blender status
/agent blender --backend mlx summarize the current scene and list mesh objects
/agent blender --backend mlx create a 6x4x2.7m room box named ConferenceRoom_A
```

Use a **tool-capable** instruct checkpoint; in-process MLX (`mlx_server.enabled: false`) cannot drive Blender tools. Claude remains available via `--backend claude` / `auto`.

With a tool-capable Ollama model profile (see [Model Profiles](#12-model-profiles-deepseek-on-ollama-cloud-qwen-locally)), Blender tools also work without Claude:

```text
/agent blender --backend deepseek-cloud list mesh objects and add a 1m cube at the origin
```

### Running under Herdr

Herdr can hold the inference server, the orchestrator, and Journaler in one space. When a process is started inside a Herdr pane (`HERDR_ENV=1`), Journaler chat, the TUI, and `engineering-hub start` report `idle`, `working`, and `blocked` with `herdr pane report-agent`. Outside Herdr the same commands behave as before.

The Herdr TUI and the desktop app each keep their own server, so build the space in the one you have open. Start each process as the shell of its own pane. A pane wrapped in tmux cannot report status. Herdr's server keeps the processes running after the UI detaches.

```bash
# pane: mlx  — Journaler and the orchestrator attach when mlx_server.enabled is true
source .venv/bin/activate
mlx_lm.server --model mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit \
  --host 127.0.0.1 --port 8081 --max-tokens 4096

# pane: orchestrator
source .venv/bin/activate
engineering-hub start

# pane: journaler
source .venv/bin/activate
engineering-hub journaler chat
# or: engineering-hub journaler tui
```

`code-engineer` runs Pi as a subprocess of the Journaler pane (`pi --mode json`), so that pane stays `working` for the whole run. Interactive Pi in its own pane reports status through OSC 7501 on its own. The Journaler daemon (`engineering-hub journaler start`) does not report Herdr status.

### Manual validation prompts

Fixture: open a `.blend` with a closed mesh named `TestSolid` (e.g. 2×1×0.5 m box, scale applied).

```text
/blender status
/agent blender --backend mlx check Lab MCP connectivity then list mesh objects
/agent blender --backend mlx summarize the current scene; list mesh objects
/agent blender --backend mlx report world location, rotation (Euler degrees), and scale of TestSolid
/agent blender --backend mlx rotate TestSolid by 90 degrees around Z, then re-read orientation
/agent blender --backend mlx estimate AABB volume of TestSolid in m³; show bbox dimensions
/agent blender --backend mlx compute exact closed-mesh volume of TestSolid via bpy
/agent blender --backend mlx list modifiers and poly count on TestSolid
/agent blender --backend mlx add Subdivision Surface levels=2 to TestSolid; do not apply; list modifiers
/agent blender --backend mlx add Bevel (segments=3, width=0.02m); report modifier stack
```

**Volume note:** Use `blender_execute` with `bpy` (e.g. object `bound_box` for AABB, or mesh volume helpers when available). There is no separate remote volume tool.

### MCP tools (optional)

When `blender.enabled: true`, `engineering-hub mcp-server` mounts Lab MCP wrappers under the `blender_` namespace (`blender_health`, `blender_list_tools`, `blender_execute`) so Cursor can use memory + rental + Blender tools from one config. Blender must be running with Lab MCP listening for execute calls to succeed.

## Bay Area Rental Scout (continued)

### Run the pipeline directly (without Hub)

Useful for cron, debugging, or manual daily runs:

```bash
cd ~/dev/rental_scout
source .venv/bin/activate

# Full daily scan
python main.py

# Restrict sources / preview / skip LLM scoring
python main.py --sources craigslist,redfin,zumper
python main.py --dry-run --output-json latest_digest.json
python main.py --skip-llm
python main.py --schedule   # daily 07:00 loop
```

Artifacts in the workspace: `criteria.yaml`, `seen_listings.db`, `latest_digest.json`.

### MCP client setup (Cursor / Claude Desktop)

Add Engineering Hub's unified MCP server — rental tools are mounted under the `rental_` namespace:

```json
{
  "mcpServers": {
    "engineering-brain": {
      "command": "/Users/you/dev/engineeringhub_controlinterface/.venv/bin/engineering-hub",
      "args": ["mcp-server"]
    }
  }
}
```

Start HTTP transport for remote clients:

```bash
engineering-hub mcp-server --transport http --port 8000
```

**MCP tool names:** `rental_get_criteria`, `rental_update_criteria`, `rental_run_scan`, `rental_get_top_matches`, `rental_get_listing_stats`, `rental_clear_seen_listings`, `rental_add_journal_task`, `rental_format_digest_for_org`

**Example prompts in Cursor** (once MCP is connected):

```text
Use rental_get_criteria to show my current rental search settings.
Use rental_run_scan with dry_run=true for craigslist only, then rental_get_top_matches for Oakland.
Use rental_format_digest_for_org to give me org-mode output for the top 5 matches.
```

Standalone rental MCP (without memory tools):

```bash
python -m engineering_hub.mcp.rental_scout                # stdio
python -m engineering_hub.mcp.rental_scout --transport sse  # HTTP on :18791
```

## Horn Iterator

A local parametric sweep calculator for exponential-horn waveguide design, built around the LVT alert-system constraints. It sweeps the exponential flare length and the mouth width/height, then for each candidate computes the cutoff frequency (`fc = c·m / (4π)`), mouth area (`S_M = S_T·e^(m·L)`), the chopped/unchopped vertical aperture, horizontal/vertical coverage angles, the quarter-wave standing-wave resonance, and the low-frequency SPL rolloff below cutoff. Every candidate is validated against the LVT envelope (250 Hz–12 kHz, 100–105 dB @ 1 m, 130–180° FOV, 150×80×160 mm, ≤10 lb). All computation is local — no LLM or API is required.

```text
┌─────────────────────┐     ┌──────────────────────────────┐     ┌─────────────────────┐
│ /horn (slash)       │     │ horn_iterator.service        │     │ config / geometry / │
│ engineering-hub horn│ ──▶ │ run_sweep, evaluate_design,  │ ──▶ │ physics / sweeper / │
│ /agent horn-iterator│     │ export_results, get_defaults │     │ export              │
└─────────────────────┘     └──────────────────────────────┘     └─────────────────────┘
```

### CLI

```bash
engineering-hub horn defaults                 # show LVT constraints + sweep bounds
engineering-hub horn sweep                     # run the sweep, print a markdown report
engineering-hub horn sweep --export csv        # also write a CSV to the output dir
engineering-hub horn sweep --step-l 5 --step-wh 5   # finer grid
```

### Slash command (journaler chat / TUI / HTTP)

```text
/horn                       # defaults (constraints + bounds)
/horn sweep                 # run the sweep inline
/horn sweep --export org    # run + export an org-table artifact
```

### Agent tools (via `/agent horn-iterator`)

| Tool | Purpose |
| --- | --- |
| `horn_get_defaults` | Configured LVT constraints and sweep bounds |
| `horn_evaluate_design` | Evaluate one (length, width, height) candidate |
| `horn_run_sweep` | Sweep the design space; return passing designs |
| `horn_export_results` | Run a sweep and write CSV/org to the output dir |

The `horn-iterator` persona is a tool-use agent. When the Journaler default backend is MLX, request Claude for structured tool calling:

```text
/agent horn-iterator --backend claude sweep the design space and rank the best LVT candidates
/agent horn --backend claude evaluate a 130mm exponential length with a 120x80mm mouth
/agent waveguide --backend claude export the full sweep as org for my journal
```

Because the default envelope is intentionally tight, the sweep often reports few or zero fully-passing designs; the agent surfaces the binding constraints and the closest compromises ranked by low-frequency rolloff. Configure overrides and the export directory under `horn_iterator:` in `config.yaml` (see [Configuration Reference](#configuration-reference)).

## MCP Server

`engineering-hub mcp-server` exposes hub tools to external MCP clients (Cursor, Claude Desktop) over stdio (default) or HTTP (`--transport http`).

Two toolsets are served from one process:

- **engineering-brain memory tools** — `search_brain`, `browse_recent`, `capture_note`, `get_stats`
- **Rental Scout tools** (mounted under the `rental_` namespace) — `rental_get_criteria`, `rental_update_criteria`, `rental_run_scan`, `rental_get_top_matches`, `rental_get_listing_stats`, `rental_clear_seen_listings`, `rental_add_journal_task`, `rental_format_digest_for_org`
- **Blender Lab MCP tools** (when `blender.enabled: true`, mounted under the `blender_` namespace) — `blender_health`, `blender_list_tools`, `blender_execute`; requires Blender 5.1+ with Lab MCP listening. See [Blender MCP](#blender-mcp).

The rental tools operate on the workspace configured by `rental_scout.workspace_dir` (criteria.yaml, seen_listings.db, latest_digest.json). `rental_run_scan` shells out to the rental-scout pipeline's `main.py` using the workspace `.venv` Python when available. See [Bay Area Rental Scout](#bay-area-rental-scout) for full setup and sample commands.

Cursor / Claude Desktop config:

```json
{
  "mcpServers": {
    "engineering-brain": {
      "command": "/path/to/.venv/bin/engineering-hub",
      "args": ["mcp-server"]
    }
  }
}
```

The rental-scout sub-server can also run standalone: `python -m engineering_hub.mcp.rental_scout` (stdio) or `--transport sse`.

## Development

### Running Tests

```bash
pytest
```

### Running the Mock Server

For development without the Django backend:

```bash
pip install -e '.[mock-server]'
uvicorn mock_server.main:app --reload
```

### Code Quality

```bash
ruff check src/
mypy src/
```

## Configuration Reference

See [config/config.example.yaml](config/config.example.yaml) for all available options:

- `llm_provider` - `"anthropic"` (cloud API), `"mlx"` (local Apple Silicon), or `"ollama"` (local/networked Ollama server)
- `django.api_url` - Django consultingmanager API endpoint
- `django.api_token` - API authentication token
- `anthropic.api_key` - Anthropic API key for Claude (Orchestrator; Journaler `/agent --backend claude` also accepts optional `journaler.anthropic_api_key` first)
- `anthropic.model` - Claude model to use (default: claude-sonnet-5-6)
- `workspace.dir` - Base workspace directory
- `mlx.model_path` - HuggingFace model ID for local MLX inference
- `ollama.host` - Ollama server URL (default: `http://localhost:11434`)
- `ollama.embed_model` - Embedding model (default: `nomic-embed-text`)
- `ollama.chat_model` - Generation model (required when `llm_provider: "ollama"`)
- `ollama.chat_timeout` - HTTP timeout for generation requests (default: 120s)
- `docker.enabled` - Run agent tasks in Docker containers (default: false)
- `docker.task_image` - Docker image for task containers (default: `engineering-hub-task:latest`)
- `docker.network` - Docker network name (default: `engineering-hub-net`)
- `docker.cpu_limit` / `docker.memory_limit` / `docker.task_timeout` - Resource limits per container
- `docker.max_concurrent` - Maximum parallel task containers (default: 3)
- `docker.ollama_host` - Ollama URL as seen from inside containers (default: `http://ollama:11434`)
- `journal.org_journal_dir` - Daily `YYYY-MM-DD.org` directory (Journaler uses this path directly; parent is the roam root for searches)
- `journaler.*` - Journaler daemon settings (model, scan interval, briefing, chat, Slack)
- `journaler.pending_tasks_file` - Org file for **`/tasks commit`** output (default: `workspace_dir/.journaler/pending-tasks.org`); Orchestrator scans it in org mode with daily journals
- `journaler.default_task_mode` - **`immediate`** (default: classifier may auto-delegate) or **`propose`** (**`DISPATCH:`** + confirm in CLI)
- `journaler.scan_org_roam_tree` - When false, scan only `journal.org_journal_dir` and `journaler.watch_dirs` (default: true). Significance logging uses content hashes either way; false reduces walk/CPU on large roam trees
- `journaler.watch_dirs` - Extra org directories to include in scans
- `journaler.journal_lookback_days` / `journaler.journal_max_files` - Window for parsing daily journals (defaults: 30 / 30)
- `journaler.roam_task_lookback_days` / `journaler.roam_task_max_files` - Include checkboxes from recently modified org-roam project notes in the task registry (defaults: 14 / 30)
- `journaler.prose_completion_detection` - Treat journal prose (“finished X”, “X complete”) as task resolution when the checkbox is still open (default: true)
- `journaler.conversation_lookback_days` - Number of past daily conversation summaries included in the proactive context snapshot every tick (default: 7; independent of `journal_lookback_days`)
- `journaler.proactive_topic_scout_enabled` - Run a one-shot MLX topic scout when a scan tick detects significant journal / queue / output changes (default: **false**; Topic Finder is the interactive path)
- `journaler.proactive_topic_scout_max_tokens` - Generation budget for the topic scout (default: 512)
- `journaler.background_work_enabled` - Enable background agent work loop that extracts tasks from briefings and delegates them (default: false)
- `journaler.background_work_interval_min` - Interval in minutes between background work loop ticks (default: 60)
- `journaler.background_work_max_tasks_per_day` - Maximum background tasks per day (default: 6)
- `journaler.background_work_auto_approve` - Auto-delegate extracted tasks without user confirmation (default: false)
- `journaler.background_work_agent_backend` - Agent backend for background work tasks: `"mlx"`, `"claude"`, or `"auto"` (default: `"mlx"`)
- `journaler.background_work_chat_lookback_days` - Days of `conversation.jsonl` chat history to include in task extraction and delegation context (default: 3)
- `journaler.task_integrator_enabled` - Enable the inline call-and-response Task-Integrator loop over the daily journal (default: false)
- `journaler.task_integrator_interval_min` - Minutes between Task-Integrator cycles in the daemon (default: 15)
- `journaler.task_integrator_conversation_section` - Daily-journal heading where interview questions and proposals are written (default: "Agent Conversation")
- `journaler.task_integrator_output_section` - Daily-journal heading where approved `@agent:` tasks are queued (default: "Overnight Agent Tasks")
- `journaler.task_integrator_excluded_sections` - Daily-journal headings the integrator must not read as intake (agent-managed sections)
- `journaler.task_integrator_max_questions` - Maximum interview questions per topic (default: 3)
- `journaler.task_integrator_weekdays_only` - Only queue approved tasks Mon-Fri (default: true)
- `journaler.task_integrator_max_tokens` - Max tokens for Task-Integrator interview/resolution model calls (default: 1024)
- `journaler.topic_finder_enabled` - Enable the slow Topic Finder classification loop over the daily journal (default: false)
- `journaler.topic_finder_interval_min` - Minutes between Topic Finder cycles in the daemon (default: 30)
- `journaler.topic_finder_conversation_section` - Daily-journal heading for classification questions (default: "Topic Finder")
- `journaler.topic_finder_map_section` - Daily-journal heading for the upserted confirmed-topic map (default: "Topic Map")
- `journaler.topic_finder_max_questions` - Maximum interview questions per cycle (default: 2)
- `journaler.topic_finder_max_tokens` - Max tokens for Topic Finder interview/resolution model calls (default: 1024)
- `journaler.org_link_on_relation` - When true, write a cross-reference link into today's journal whenever a related past conversation is detected via semantic search (default: true). Links target the related day's org journal, with fallback to `.journaler/daily_summaries/YYYY-MM-DD.md`. Excerpt length is controlled by `context_management.org_link_excerpt_chars` (default: 400).
- `journaler.model_profile` - Name of the active entry in `journaler.models` (when the map is non-empty)
- `journaler.models` - Optional map of named MLX profiles (`model_path`, `model_context_window`, sampling, `mlx_backend`, `enable_thinking`, `max_thinking_tokens`)
- `journaler.model_context_window` - Context window for pressure math when not using per-profile values (default: 32768)
- `journaler.agent_backend` - Backend for `/agent` delegation: `"mlx"` (default), `"claude"`, or `"auto"` (used by **`journaler start`** and **`journaler chat`**)
- `journaler.anthropic_api_key` - Optional per-journaler Anthropic key (falls back to `anthropic.api_key` / env if unset; same scope as `agent_backend`)
- `journaler.skills_dir` - Path to skills YAML directory (default: `skills/` at repo root; loaded into the system prompt for daemon and interactive chat)
- `journaler.context_management.*` - Token pressure thresholds, compression triggers, EOD reset time, topic-shift behavior
- `memory.*` - Vector memory settings (enabled, search_k, threshold)
- `rental_scout.workspace_dir` - Rental Scout workspace holding the pipeline and its artifacts (default: `~/dev/rental_scout`; used by `/agent rental-scout` and the `rental_` MCP tools)
- `rental_scout.python_path` - Python interpreter for `rental_run_scan` subprocesses (default: auto-detect `{workspace_dir}/.venv/bin/python`, else current interpreter)
- `blender.enabled` - Enable Blender Lab MCP client for `/agent blender`, `/blender status`, and MCP tools (default: true)
- `blender.host` - Lab MCP TCP host (default: `127.0.0.1`)
- `blender.port` - Lab MCP TCP port (default: `9876`)
- `blender.connect_timeout_s` - TCP connect/read timeout seconds (default: 10)
- `mlx_server.enabled` - Prefer `mlx_lm.server` over HTTP for Journaler chat and `/agent --backend mlx` (default: true). If unreachable, interactive chat/tui/start prompt y/N to launch it; otherwise fall back to in-process `mlx_lm.load`. Set false to always load in-process.
- `mlx_server.offer_start` - When true (default), interactive Journaler prompts to start `mlx_lm.server` if it is not reachable
- `mlx_server.base_url` - OpenAI-compatible base URL (default: `http://127.0.0.1:8081/v1`)
- `mlx_server.api_key` - Placeholder for OpenAI clients (default: `not-needed`)
- `mlx_server.timeout_s` - HTTP timeout seconds (default: 600)
- `horn_iterator.enabled` - Enable the horn iterator agent, CLI, and `/horn` slash command (default: true)
- `horn_iterator.output_dir` - Directory for sweep exports (CSV/org); defaults to `{workspace_dir}/horn_iterator`
- `horn_iterator.flare_rate_per_m` - Override the exponential flare rate m (/m); blueprint default 17.8 (fc ≈ 486 Hz)
- `horn_iterator.slot_area_mm2` - Override the diffraction-slot throat area S_T (mm²); default 1050
- `horn_iterator.adapter_length_mm` - Override the fixed pre-flare adapter length (mm); default 52
- `corpus.enabled` - Enable PDF reference corpus RAG (requires `libraryfiles-corpus` and `corpus.db`)
- `corpus.db_path` - Path to `corpus.db` from libraryfiles-corpus ingest
- `corpus.search_k` / `corpus.threshold` - Max chunks and minimum similarity for corpus hits (defaults: 5 / 0.40)
- `agent_web_search.enabled` - Enable local-first web result injection for `/agent` by default (default: false; `--web` forces it per command)
- `agent_web_search.provider` - Web search provider for `/agent`; currently `searxng`
- `agent_web_search.searxng_url` - Base URL for the SearXNG instance (default: `http://localhost:8080`)
- `agent_web_search.max_results` / `agent_web_search.max_chars` - Result count and formatted context cap (defaults: 5 / 12000)
- `agent_web_search.anthropic_backup_enabled` - Allow Claude server-side web search fallback when local search fails and the backend is Claude (default: false)
- `diagnostics.context_pipeline.enabled` - Persist formatted context + results for each Orchestrator task under `outputs/diagnostics/context-pipeline/<run_id>/` (default: false)
- `diagnostics.context_pipeline.context_audit_prompt` - Append temporary CONTEXT AUDIT block to agent system prompts (default: false); env: `ENGINEERING_HUB_DIAGNOSTIC_CONTEXT_AUDIT_PROMPT`
- `diagnostics.context_pipeline.debug_context_max_chars` - Truncation cap for the extra DEBUG log of formatted context when diagnostics are enabled (default: 50000)
- CLI: `engineering-hub diagnostic context-pipeline` — run a YAML task suite with `--dry-run-context-only`, `--tasks`, `--max-tasks`, `--context-audit-prompt` (see [diagnostics/RUNBOOK.md](diagnostics/RUNBOOK.md))

## License

MIT
