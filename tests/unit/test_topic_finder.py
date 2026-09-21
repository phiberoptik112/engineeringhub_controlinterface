"""Unit tests for Topic Finder classification loop and taxonomy store."""

from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import MagicMock

from engineering_hub.journaler.context import JournalContext
from engineering_hub.journaler.org_writer import (
    _today_journal_path,
    read_section_body,
)
from engineering_hub.journaler.topic_finder import (
    _REPLY_MARKER,
    TopicFinder,
)
from engineering_hub.journaler.topic_taxonomy import (
    Topic,
    TopicTaxonomy,
    apply_confirmation,
    load_taxonomy,
    save_taxonomy,
    unlabeled_heuristic_seeds,
)


def _write_journal(journal_dir: Path, body: str) -> Path:
    journal_dir.mkdir(parents=True, exist_ok=True)
    path = _today_journal_path(journal_dir)
    path.write_text(body, encoding="utf-8")
    return path


def _build_finder(tmp_path: Path, engine: MagicMock) -> TopicFinder:
    journal_dir = tmp_path / "journals"
    state_dir = tmp_path / "state"
    state_dir.mkdir(parents=True)
    return TopicFinder(
        engine=engine,
        journal_dir=journal_dir,
        state_dir=state_dir,
    )


_BASE_NOTE = (
    ":PROPERTIES:\n:ID: abc\n:END:\n"
    "#+title: today\n\n"
    "* Notes\n"
    "Apartment walkthrough at 4pm; packing starts this weekend.\n\n"
    "Also sketched ASTM E336 scope for Project 42 in the same afternoon.\n\n"
    "* Overnight Agent Tasks\n"
    "- [ ] @research: a pre-existing managed task that must be ignored\n\n"
    "* Topic Hints\n"
    "Ignore this scout dump about mixing moving with Project 42.\n\n"
)


def test_taxonomy_roundtrip(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    taxonomy = TopicTaxonomy(
        topics=[
            Topic(
                id="moving-2026",
                name="Moving",
                kind="life",
                status="confirmed",
            )
        ]
    )
    save_taxonomy(state_dir, taxonomy)
    loaded = load_taxonomy(state_dir)
    assert len(loaded.confirmed()) == 1
    assert loaded.confirmed()[0].name == "Moving"
    assert loaded.is_labeled("moving")


def test_apply_confirmation_does_not_infer_relatedness_from_json_alone(
    tmp_path: Path,
) -> None:
    taxonomy = TopicTaxonomy(
        topics=[
            Topic(id="project-42", name="Project 42", kind="project", status="confirmed"),
        ]
    )
    reply = "Apartment walkthrough is about Moving, a life event. Not the client project."
    obj = {
        "action": "confirm",
        "name": "Moving",
        "kind": "life",
        "parent": None,
        "related": ["project-42"],
        "headings": ["Apartment walkthrough"],
    }
    topic = apply_confirmation(
        taxonomy, obj, today="2026-09-01", reply_text=reply
    )
    assert topic is not None
    assert topic.kind == "life"
    assert topic.related == []
    assert taxonomy.is_labeled("Apartment walkthrough")


def test_apply_confirmation_sets_related_only_when_reply_endorses() -> None:
    taxonomy = TopicTaxonomy(
        topics=[
            Topic(id="housing", name="Housing search", kind="life", status="confirmed"),
        ]
    )
    reply = "Yes, Apartment walkthrough is a sub-topic of Housing search."
    obj = {
        "action": "confirm",
        "name": "Apartment walkthrough",
        "kind": "life",
        "parent": "Housing search",
        "related": [],
        "headings": ["Apartment walkthrough"],
    }
    topic = apply_confirmation(
        taxonomy, obj, today="2026-09-01", reply_text=reply
    )
    assert topic is not None
    assert topic.parent == "housing"


def test_apply_confirmation_requires_kind() -> None:
    taxonomy = TopicTaxonomy()
    topic = apply_confirmation(
        taxonomy,
        {"action": "confirm", "name": "Moving", "headings": ["Packing"]},
        today="2026-09-01",
        reply_text="It's about moving.",
    )
    assert topic is None
    assert taxonomy.topics == []


def test_intake_excludes_managed_sections(tmp_path: Path) -> None:
    engine = MagicMock()
    finder = _build_finder(tmp_path, engine)
    _write_journal(tmp_path / "journals", _BASE_NOTE)

    chunks = finder._read_intake_chunks()
    joined = "\n".join(text for text, _ in chunks)

    assert "Apartment walkthrough" in joined
    assert "pre-existing managed task" not in joined
    assert "Ignore this scout dump" not in joined


def test_interview_writes_question_block_and_state(tmp_path: Path) -> None:
    engine = MagicMock()
    engine._raw_complete.return_value = (
        '{"topic": "Apartment walkthrough", '
        '"questions": ["Is this part of Moving [life] or Project 42?", '
        '"Or coincidental timing?"]}'
    )
    finder = _build_finder(tmp_path, engine)
    path = _write_journal(tmp_path / "journals", _BASE_NOTE)

    result = finder.run_cycle()

    assert result.questions_asked == 1
    assert result.awaiting_reply == 1
    body = read_section_body(path, "Topic Finder")
    assert ":CONV_ID:" in body
    assert "coincidental" in body.lower() or "Project 42" in body
    assert _REPLY_MARKER in body

    state = finder._store.load()
    assert len(state.conversations) == 1
    assert state.conversations[0].status == "awaiting_reply"


def test_no_second_interview_while_awaiting_reply(tmp_path: Path) -> None:
    engine = MagicMock()
    engine._raw_complete.return_value = (
        '{"topic": "Apartment walkthrough", "questions": ["Life or project?"]}'
    )
    finder = _build_finder(tmp_path, engine)
    _write_journal(tmp_path / "journals", _BASE_NOTE)

    finder.run_cycle()
    calls_after_first = engine._raw_complete.call_count

    finder.run_cycle()
    assert engine._raw_complete.call_count == calls_after_first
    state = finder._store.load()
    assert len(state.awaiting_reply()) == 1


def test_reply_updates_yaml_and_topic_map(tmp_path: Path) -> None:
    engine = MagicMock()
    engine._raw_complete.side_effect = [
        '{"topic": "Apartment walkthrough", "questions": ["Life or project?"]}',
        (
            '{"action": "confirm", "name": "Moving", "kind": "life", '
            '"parent": null, "related": [], '
            '"headings": ["Apartment walkthrough"]}'
        ),
    ]
    finder = _build_finder(tmp_path, engine)
    path = _write_journal(tmp_path / "journals", _BASE_NOTE)

    finder.run_cycle()
    raw = path.read_text(encoding="utf-8")
    raw = raw.replace(
        _REPLY_MARKER,
        _REPLY_MARKER + "\nLife event: moving. Not Project 42.",
        1,
    )
    path.write_text(raw, encoding="utf-8")

    result = finder.run_cycle()

    assert result.confirmations_written == 1
    taxonomy = load_taxonomy(finder._state_dir)
    assert len(taxonomy.confirmed()) == 1
    topic = taxonomy.confirmed()[0]
    assert topic.name == "Moving"
    assert topic.kind == "life"
    assert topic.related == []
    assert any(r.heading == "Apartment walkthrough" for r in topic.journal_refs)

    topic_map = read_section_body(path, "Topic Map")
    assert "Moving" in topic_map
    assert ":KIND: life" in topic_map
    assert "Apartment walkthrough" in topic_map

    finder_body = read_section_body(path, "Topic Finder")
    assert "Confirmed: Moving [life]" in finder_body


def test_heuristic_seeds_are_candidates_not_facts(tmp_path: Path) -> None:
    engine = MagicMock()
    engine._raw_complete.return_value = (
        '{"topic": "moving", "questions": ["Is this a real life theme?"]}'
    )
    finder = _build_finder(tmp_path, engine)
    # No new note chunks — only a silent heuristic seed.
    _write_journal(
        tmp_path / "journals",
        ":PROPERTIES:\n:ID: abc\n:END:\n#+title: today\n\n* Notes\n\n",
    )
    seeds = [
        {"topic": "moving", "days_seen": 3, "count": 4, "last_seen": "2026-09-01"}
    ]
    result = finder.run_cycle(heuristic_seeds=seeds)

    assert result.questions_asked == 1
    prompt = engine._raw_complete.call_args[0][0]
    assert "CANDIDATE (heuristic, not confirmed)" in prompt
    assert "NOT confirmed" in prompt or "not confirmed" in prompt.lower()


def test_unlabeled_seeds_skip_confirmed_names() -> None:
    taxonomy = TopicTaxonomy(
        topics=[Topic(id="moving-2026", name="Moving", kind="life", status="confirmed")]
    )
    recurring = [
        {"topic": "moving", "days_seen": 3, "count": 4, "last_seen": "2026-09-01"},
        {"topic": "dentist", "days_seen": 2, "count": 2, "last_seen": "2026-08-30"},
    ]
    unlabeled = unlabeled_heuristic_seeds(recurring, taxonomy)
    names = [str(i["topic"]) for i in unlabeled]
    assert "dentist" in names
    assert "moving" not in names


def test_confirmed_topics_injected_not_cross_journal_trends(tmp_path: Path) -> None:
    ctx = JournalContext(
        org_roam_dir=tmp_path,
        journal_dir=tmp_path,
        workspace_dir=tmp_path,
        memory_service=None,
        state_dir=tmp_path / "state",
    )
    (tmp_path / "state").mkdir()
    save_taxonomy(
        tmp_path / "state",
        TopicTaxonomy(
            topics=[
                Topic(
                    id="moving-2026",
                    name="Moving",
                    kind="life",
                    status="confirmed",
                )
            ]
        ),
    )
    ctx._snapshot.recurring_topics = [
        {"topic": "moving", "days_seen": 3, "count": 4, "last_seen": "2026-09-01"},
        {"topic": "project 42", "days_seen": 2, "count": 2, "last_seen": "2026-08-30"},
    ]

    current = ctx.get_current_context()
    briefing = ctx.get_briefing_context()

    assert "### Confirmed Topics" in current
    assert "**Moving** [life]" in current
    assert "Cross-Journal Content Trends" not in current
    assert "### Confirmed Topics" in briefing
    assert "Cross-Journal Content Trends" not in briefing


def test_recurring_topics_skip_agent_managed_headings() -> None:
    ctx = JournalContext(
        org_roam_dir=Path("/tmp"),
        journal_dir=Path("/tmp"),
        workspace_dir=Path("/tmp"),
        memory_service=None,
        state_dir=Path("/tmp/state"),
    )
    window = {
        "2026-08-31": [{"heading": "Topic Finder", "tags": "", "keywords": ""}],
        "2026-09-01": [
            {"heading": "Topic Finder", "tags": "", "keywords": ""},
            {"heading": "Moving", "tags": "", "keywords": ""},
        ],
        "2026-08-30": [{"heading": "Moving", "tags": "", "keywords": ""}],
    }
    results = ctx._build_recurring_topics(window)
    names = {str(r["topic"]) for r in results}
    assert "moving" in names
    assert "topic finder" not in names


def test_matching_topics_finds_aliases_in_prose() -> None:
    taxonomy = TopicTaxonomy(
        topics=[
            Topic(
                id="moving-2026",
                name="Moving",
                kind="life",
                aliases=["Apartment walkthrough"],
                status="confirmed",
            )
        ]
    )
    hits = taxonomy.matching_topics(
        "Apartment walkthrough follow-up; signed the lease today."
    )
    assert len(hits) == 1
    assert hits[0].id == "moving-2026"
    assert taxonomy.matching_topics("Unrelated ASTM lab notes") == []


def test_day_two_attaches_continuing_notes_without_reinterview(tmp_path: Path) -> None:
    engine = MagicMock()
    finder = _build_finder(tmp_path, engine)
    save_taxonomy(
        finder._state_dir,
        TopicTaxonomy(
            topics=[
                Topic(
                    id="moving-2026",
                    name="Moving",
                    kind="life",
                    aliases=["Apartment walkthrough"],
                    status="confirmed",
                )
            ]
        ),
    )
    path = _write_journal(
        tmp_path / "journals",
        ":PROPERTIES:\n:ID: abc\n:END:\n#+title: today\n\n"
        "* Notes\n"
        "Apartment walkthrough follow-up; signed the lease.\n",
    )

    result = finder.run_cycle()

    assert result.questions_asked == 0
    engine._raw_complete.assert_not_called()
    taxonomy = load_taxonomy(finder._state_dir)
    topic = taxonomy.confirmed()[0]
    today = date.today().isoformat()
    assert any(r.date == today for r in topic.journal_refs)
    topic_map = read_section_body(path, "Topic Map")
    assert "Moving" in topic_map
    assert ":KIND: life" in topic_map


def test_day_two_new_theme_prompt_builds_on_confirmed_roster(tmp_path: Path) -> None:
    engine = MagicMock()
    engine._raw_complete.return_value = (
        '{"topic": "ASTM E336 protocol", '
        '"questions": ["Attach to an existing confirmed topic, or a new work theme?"]}'
    )
    finder = _build_finder(tmp_path, engine)
    save_taxonomy(
        finder._state_dir,
        TopicTaxonomy(
            topics=[
                Topic(id="moving-2026", name="Moving", kind="life", status="confirmed")
            ]
        ),
    )
    _write_journal(
        tmp_path / "journals",
        ":PROPERTIES:\n:ID: abc\n:END:\n#+title: today\n\n"
        "* Notes\n"
        "Started a new ASTM E336 measurement protocol for the lab this morning.\n",
    )

    result = finder.run_cycle()

    assert result.questions_asked == 1
    prompt = engine._raw_complete.call_args[0][0]
    assert "Moving" in prompt
    assert "already confirmed" in prompt.lower() or "do not re-ask" in prompt.lower()
    assert "[life]" in prompt


def test_prior_day_pending_does_not_restart_similar_questions(tmp_path: Path) -> None:
    engine = MagicMock()
    finder = _build_finder(tmp_path, engine)
    yesterday = date.today() - timedelta(days=1)
    pending_dir = finder._state_dir / "topic_finder"
    pending_dir.mkdir(parents=True, exist_ok=True)
    (pending_dir / f"{yesterday.isoformat()}.json").write_text(
        json.dumps(
            {
                "conversations": [
                    {
                        "id": "abcd1234",
                        "source_hash": "deadbeef",
                        "topic": "Apartment walkthrough",
                        "status": "awaiting_reply",
                        "questions": ["Life or project?"],
                    }
                ],
                "processed_source_hashes": [],
            }
        ),
        encoding="utf-8",
    )
    _write_journal(
        tmp_path / "journals",
        ":PROPERTIES:\n:ID: abc\n:END:\n#+title: today\n\n"
        "* Notes\n"
        "Started a new ASTM E336 measurement protocol for the lab this morning.\n",
    )

    result = finder.run_cycle()

    assert result.questions_asked == 0
    engine._raw_complete.assert_not_called()
    assert "prior-day" in result.skipped_reason


def test_seeds_topic_map_on_new_day_without_new_confirmation(tmp_path: Path) -> None:
    engine = MagicMock()
    finder = _build_finder(tmp_path, engine)
    save_taxonomy(
        finder._state_dir,
        TopicTaxonomy(
            topics=[
                Topic(id="moving-2026", name="Moving", kind="life", status="confirmed")
            ]
        ),
    )
    path = _write_journal(
        tmp_path / "journals",
        ":PROPERTIES:\n:ID: abc\n:END:\n#+title: today\n\n* Notes\n\n",
    )

    finder.run_cycle()

    topic_map = read_section_body(path, "Topic Map")
    assert "Moving" in topic_map
    assert ":KIND: life" in topic_map

