"""Local privacy labels: cloud callers see only what a local model cleared."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from types import SimpleNamespace

import pytest

from engineering_hub.context.career_context import build_career_context
from engineering_hub.llm.profiles import guard_index
from engineering_hub.orchestration.weekly_review_builder import WeeklyReviewBuilder
from engineering_hub.vault import cloud_view
from engineering_hub.vault.access import VaultAccess
from engineering_hub.vault.index import VaultIndex
from engineering_hub.vault.sensitivity import (
    LabelerUnavailable,
    LocalLabeler,
    NotLocalError,
    PassageLabel,
    parse_label,
)

SECRET = "zebra"  # marks every private passage below
TODAY = date.today().isoformat()

JOURNAL = f"""#+title: {TODAY}
#+description: zebra in a keyword line

Preamble about zebra feelings.
* Today's Notes
** Resonance
Fixed the octave band lookup for the job interview demo.
** Home zebra heading
A zebra argument about the job.
* Morning Briefing
Agent summary mentioning zebra.
"""
HUB = """#+title: Resonance hub

* Status
Octave band work continues, resume updated.
* zebra matters
:PROPERTIES:
:ID: priv-heading
:END:
More zebra text.
"""


class FakeLabeler:
    key = "fake#v1"

    def label(self, title: str, heading: str, text: str) -> PassageLabel:
        private = SECRET in f"{heading} {text}".lower()
        return PassageLabel("private" if private else "cloud", "work", (heading or "top",), ())


@pytest.fixture
def vault(tmp_path: Path) -> Path:
    root = tmp_path / "vault"
    for rel, text in {
        f"journal/{TODAY}.org": JOURNAL,
        "projects/hub.org": HUB,
        "zebra_diary.org": "#+title: zebra diary\n\nAll zebra.\n",
    }.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text, encoding="utf-8")
    return root


def _access(vault: Path, db: Path, **kw) -> VaultAccess:
    return VaultAccess(vault, db_path=db, refresh_interval=0, cleared_by="fake#v1", **kw)


@pytest.fixture
def db(vault: Path, tmp_path: Path) -> Path:
    path = tmp_path / "vault.db"
    a = _access(vault, path, include_private=True)
    a.sync()
    a.store.label_pending(FakeLabeler())
    a.store.close()
    return path


@pytest.mark.parametrize(
    "url",
    ["https://api.example.com/v1", "http://127.0.0.1.evil.com/v1", "http://10.0.0.5:8081", ""],
)
def test_labeler_refuses_other_machines(url: str) -> None:
    with pytest.raises(NotLocalError):
        LocalLabeler("m", url)


def test_labeler_ignores_proxies_and_redirects(monkeypatch) -> None:
    lab = LocalLabeler("m", "http://localhost:8081/v1")
    assert lab._session.trust_env is False
    seen = {}

    def post(url, **kw):
        seen.update(kw)
        return SimpleNamespace(status_code=302)

    monkeypatch.setattr(lab._session, "post", post)
    with pytest.raises(LabelerUnavailable):
        lab.label("t", "h", "x")
    assert seen["allow_redirects"] is False


@pytest.mark.parametrize(
    ("answer", "ok"),
    [
        ('{"audience": "cloud", "kind": "work"}', True),
        ('<think>{"audience": "private"}</think>{"audience": "cloud", "kind": "meta"}', True),
        ('{"audience": "cloud", "kind": "personal"}', False),
        ('{"audience": "cloud"}', False),
        ('{"audience": "unsure", "kind": "work"}', False),
        ('{"audience": "private", "kind": "work"}', False),
        ("cloud", False),
        ("[]", False),
        ("", False),
    ],
)
def test_parse_label_fails_closed(answer: str, ok: bool) -> None:
    assert parse_label(answer).cloud_ok is ok


def test_every_access_method_hides_private_text(vault: Path, db: Path) -> None:
    a = _access(vault, db)
    out = [
        a.search(SECRET), a.passages(SECRET), a.get("priv-heading"), a.get("zebra diary"),
        a.get("Resonance hub"), a.get(f"journal/{TODAY}.org"), a.timeline("Resonance hub"),
        a.context_pack("Resonance hub"), a.neighbors("Resonance hub"), a.export_index(),
    ]
    assert SECRET not in repr(out).lower()
    assert "octave" in repr(out).lower()
    # The same database still answers local callers in full.
    local = _access(vault, db, include_private=True)
    assert SECRET in repr(local.passages(SECRET)).lower()


def test_unlabelled_and_edited_passages_are_withheld(vault: Path, db: Path) -> None:
    a = _access(vault, db)
    assert a.passages("octave")
    hub = vault / "projects/hub.org"
    hub.write_text(HUB.replace("resume updated", "resume updated, new line"), encoding="utf-8")
    assert "new line" not in repr([a.passages("octave"), a.get("projects/hub.org")])
    # Labels made by another process show up without a restart.
    other = _access(vault, db, include_private=True)
    other.sync()
    other.store.label_pending(FakeLabeler())
    assert "new line" in repr(a.passages("octave"))


def test_long_passages_do_not_share_a_label() -> None:
    from engineering_hub.vault.store import passage_hash

    same = "x" * 5000
    assert passage_hash("t", "h", same + "a") != passage_hash("t", "h", same + "b")


def test_topics_cover_private_passages_locally(vault: Path, db: Path) -> None:
    a = _access(vault, db, include_private=True)
    assert any(SECRET in t for t, *_ in a.store.label_topics("fake#v1"))
    assert a.store.label_counts("fake#v1").get("unlabelled", 0) == 0


def _settings(vault: Path, tmp_path: Path, provider: str = "anthropic", on: bool = True):
    return SimpleNamespace(
        llm_provider=provider, llm_local_labels=on, llm_label_model="m",
        llm_label_url="http://localhost:1/v1", org_journal_dir=vault / "journal",
        journaler_state_dir=tmp_path, output_dir=tmp_path / "outputs",
    )


@pytest.fixture
def fake_key(monkeypatch) -> None:
    monkeypatch.setattr(cloud_view, "label_key", lambda s: "fake#v1")


def test_weekly_review_journal_block(vault, db, tmp_path, fake_key) -> None:
    text = WeeklyReviewBuilder(_settings(vault, tmp_path))._read_journal_entries(1)
    assert "octave" in text and SECRET not in text.lower()
    for kw in ({"provider": "mlx"}, {"on": False}):
        text = WeeklyReviewBuilder(_settings(vault, tmp_path, **kw))._read_journal_entries(1)
        assert SECRET in text


def test_no_database_withholds_everything(vault, tmp_path, fake_key) -> None:
    s = _settings(vault, tmp_path / "nowhere")
    view = cloud_view.active_view(s)
    assert view is not None and view.index(VaultIndex.build(vault)).notes == {}


def test_career_context(vault, db, tmp_path, fake_key) -> None:
    view = cloud_view.active_view(_settings(vault, tmp_path))
    text = build_career_context(vault / "journal", view=view)
    assert "interview demo" in text and SECRET not in text.lower()
    assert SECRET in build_career_context(vault / "journal")


def test_guard_index_covers_the_global_provider(vault, db, tmp_path, fake_key, monkeypatch) -> None:
    index = VaultIndex.build(vault)
    monkeypatch.setattr(cloud_view, "_load_settings", lambda: _settings(vault, tmp_path))
    seen, dropped = guard_index(index, lambda: None)
    assert "zebra_diary.org" in dropped
    assert all(SECRET not in n.text.lower() for n in seen.notes.values())
    monkeypatch.setattr(cloud_view, "_load_settings", lambda: _settings(vault, tmp_path, "mlx"))
    assert guard_index(index, lambda: None)[0] is index


def test_unknown_backends_count_as_cloud() -> None:
    assert not cloud_view.backend_is_local(object())
    assert not cloud_view.backend_is_local(SimpleNamespace(base_url="https://ollama.com/v1"))
    assert cloud_view.backend_is_local(SimpleNamespace(_host="http://localhost:11434"))
