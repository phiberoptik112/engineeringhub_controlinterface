"""Tests for the vault policy, the writer, the change set and ``vault check``."""

from __future__ import annotations

import subprocess

import pytest

from engineering_hub.vault.check import changes_since
from engineering_hub.vault.check import main as check_main
from engineering_hub.vault.index import VaultIndex
from engineering_hub.vault.policy import Change, Policy, PolicyViolation, has_errors
from engineering_hub.vault.writer import VaultChangeSet, VaultWriter, slugify

SESAME = "2e4d2c11-0000-0000-0000-000000000001"
HUB = "08b99016-0000-0000-0000-000000000002"

JOURNAL = """:PROPERTIES:
:ID:       dddd-1216
:END:
#+title: 2026-12-16

* Today's Notes
** Sesame
Prep for the Sesame screen. Review DSP basics.
Also the agent hub needs a status update.
* Tasks
- [ ] book the room
* Thoughts
tired today.
* Overnight Agent Tasks
"""

FILES = {
    "journal/2026-12-16.org": JOURNAL,
    "projects/20251119-sesame.org": f""":PROPERTIES:
:ID:       {SESAME}
:ROAM_ALIASES: Sesame
:END:
#+title: sesame_interview_dsp_review

* Notes
DSP review.
""",
    "projects/20260215-agent_hub.org": f""":PROPERTIES:
:ID:       {HUB}
:END:
#+title: agent-first_control_hub

* Status
running.
""",
}


def _git(root, *args):
    return subprocess.run(
        ["git", "-C", str(root), *args], check=True, capture_output=True, text=True
    ).stdout


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "vault"
    root.mkdir()
    _git(root, "init", "-q", "-b", "main")
    _git(root, "config", "user.email", "test@example.com")
    _git(root, "config", "user.name", "Test")
    for rel, text in FILES.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    (root / ".gitignore").write_text("engineering-hub/scratch/\n")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "init")
    return root


def _check(root, base="main"):
    _, changes = changes_since(root, base)
    return Policy().check_changes(changes, VaultIndex.build(root))


def _rules(findings, severity="error"):
    return sorted({f.rule for f in findings if f.severity == severity})


def _edit(root, rel, fn):
    p = root / rel
    p.write_text(fn(p.read_text()), encoding="utf-8")


# -------------------------------------------------------------- policy


def test_clean_link_wrap_and_labeled_addition_pass(repo):
    _edit(repo, "journal/2026-12-16.org", lambda t: t.replace(
        "Prep for the Sesame screen", f"Prep for the [[id:{SESAME}][Sesame]] screen"
    ).replace("* Tasks\n", "*** Agent summary\nLinked Sesame.\n* Tasks\n"))
    assert _check(repo) == []


def test_reworded_and_deleted_human_lines(repo):
    _edit(repo, "journal/2026-12-16.org", lambda t: t.replace(
        "Review DSP basics.", "Review the DSP basics carefully."
    ).replace("tired today.\n", ""))
    findings = _check(repo)
    msgs = [f.message for f in findings if f.rule == "journal-text"]
    assert any("changed" in m and "Review DSP basics." in m for m in msgs)
    assert any("removed" in m and "tired today." in m for m in msgs)


def test_unlabeled_journal_addition(repo):
    _edit(repo, "journal/2026-12-16.org", lambda t: t.replace(
        "* Thoughts\n", "* Thoughts\nAn agent thought.\n"
    ))
    f = _check(repo)
    assert _rules(f) == ["journal-addition"]
    assert f[0].line == 13


def test_agent_sections_can_be_rewritten(repo):
    _edit(repo, "journal/2026-12-16.org", lambda t: t + "* Morning Briefing\nold\n")
    _git(repo, "commit", "-qam", "briefing")
    _edit(repo, "journal/2026-12-16.org", lambda t: t.replace("old\n", "new briefing\n"))
    assert _check(repo) == []


def test_journal_sections_reordered(repo):
    _edit(repo, "journal/2026-12-16.org", lambda t: t.replace(
        "* Thoughts\ntired today.\n", ""
    ).replace("* Tasks\n", "* Thoughts\ntired today.\n* Tasks\n"))
    assert "journal-sections" in _rules(_check(repo))


def test_heading_link_warns(repo):
    _edit(repo, "journal/2026-12-16.org", lambda t: t.replace(
        "** Sesame\n", f"** [[id:{SESAME}][Sesame]]\n"
    ))
    f = _check(repo)
    assert _rules(f, "warning") == ["journal-heading-link"]
    assert not has_errors(f)  # the visible heading text is unchanged


def test_id_changed_or_note_deleted(repo):
    _edit(repo, "projects/20251119-sesame.org", lambda t: t.replace(SESAME, "ffff-new"))
    assert _rules(_check(repo)) == ["id-removed"]
    _git(repo, "checkout", "-q", ".")
    (repo / "projects/20260215-agent_hub.org").unlink()
    f = _check(repo)
    assert _rules(f) == ["id-removed"] and "deleting" in f[0].message


def test_rename_keeps_ids(repo):
    _git(repo, "mv", "projects/20260215-agent_hub.org", "projects/20260215-hub.org")
    assert _check(repo) == []


def test_duplicate_id_and_dead_link(repo):
    (repo / "projects/20261222-copy.org").write_text(
        f":PROPERTIES:\n:ID: {HUB}\n:END:\n#+title: copy\n\nSee [[id:nope-0000][x]].\n"
    )
    assert _rules(_check(repo)) == ["dead-link", "duplicate-id"]


def test_existing_problems_are_not_blamed_on_a_change(repo):
    # A duplicate ID and a dead link already on main...
    (repo / "projects/old_dup.org").write_text(
        f":PROPERTIES:\n:ID: {HUB}\n:END:\n#+title: dup\n[[id:gone-1111][old]]\n"
    )
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "legacy")
    # ...then an unrelated edit to that file.
    _edit(repo, "projects/old_dup.org", lambda t: t + "\nmore text\n")
    assert _check(repo) == []
    standing = Policy().check_vault(VaultIndex.build(repo))
    assert {"duplicate-id", "dead-link"} <= {f.rule for f in standing}


def test_new_node_requirements(repo):
    (repo / "references/bad name.org").parent.mkdir(exist_ok=True)
    (repo / "references/bad name.org").write_text("no header\n")
    f = _check(repo)
    assert _rules(f) == ["new-node"]
    assert _rules(f, "warning") == ["filename"]


def test_protected_paths(repo):
    p = repo / "engineering-hub/code_projects.local.yaml"
    p.parent.mkdir(parents=True)
    p.write_text("x: 1\n")
    assert _rules(_check(repo)) == ["protected-path"]
    assert Policy().is_protected("attachments/a.png")
    assert Policy().is_protected("engineering-hub/memory.db-wal")
    assert not Policy().is_protected("projects/x.org")


def test_large_deletion_warns():
    before = "\n".join(f"line {i}" for i in range(20))
    findings = Policy().check_changes(
        [Change("projects/x.org", before, "line 0\n")], VaultIndex(None, {})
    )
    assert _rules(findings, "warning") == ["large-deletion"]


def test_github_annotation_format():
    from engineering_hub.vault.policy import Finding

    f = Finding("dead-link", "error", "a.org", "50% bad\nx", 3)
    assert f.github() == "::error file=a.org,line=3,title=vault dead-link::50%25 bad%0Ax"


# --------------------------------------------------------------- writer


def test_create_node(repo):
    w = VaultWriter(repo, actor="test")
    r = w.create_node("Open Loops Design", "Body text.", folder="projects",
                      tags=["design", "agents"], aliases=["Open Loops", "loops"])
    assert r.written and r.path.startswith("projects/") and r.path.endswith("open_loops_design.org")
    text = (repo / r.path).read_text()
    assert f":ID:       {r.node_id}" in text
    assert ':ROAM_ALIASES: "Open Loops" loops' in text
    assert "#+category: Project" in text and "#+filetags: :design:agents:" in text
    assert VaultIndex.build(repo).ids[r.node_id][0] == r.path
    with pytest.raises(FileExistsError):
        w.create_node("Open Loops Design", folder="projects", created=None)


def test_append_under_existing_and_new_heading(repo):
    w = VaultWriter(repo)
    w.append_under("projects/20260215-agent_hub.org", "Status", "- [2026-12-22] vault.db added")
    text = (repo / "projects/20260215-agent_hub.org").read_text()
    assert "running.\n- [2026-12-22] vault.db added\n" in text

    w.append_under("journal/2026-12-16.org", "Agent summary", "Linked two topics.",
                   parent="Today's Notes")
    j = (repo / "journal/2026-12-16.org").read_text()
    want = "Also the agent hub needs a status update.\n** Agent summary\nLinked two topics.\n"
    assert want + "* Tasks" in j
    assert _check(repo) == []


def test_append_refused_in_journal_without_label(repo):
    w = VaultWriter(repo)
    before = (repo / "journal/2026-12-16.org").read_text()
    with pytest.raises(PolicyViolation) as exc:
        w.append_under("journal/2026-12-16.org", "Thoughts", "an agent's thought")
    assert exc.value.findings[0].rule == "journal-addition"
    assert (repo / "journal/2026-12-16.org").read_text() == before  # nothing written


def test_add_link(repo):
    w = VaultWriter(repo)
    w.add_link("journal/2026-12-16.org", "agent hub", HUB)
    text = (repo / "journal/2026-12-16.org").read_text()
    assert f"Also the [[id:{HUB}][agent hub]] needs" in text
    w.add_link("journal/2026-12-16.org", "sesame", SESAME)  # skips the heading
    text = (repo / "journal/2026-12-16.org").read_text()
    assert f"Prep for the [[id:{SESAME}][Sesame]] screen" in text
    with pytest.raises(LookupError):
        w.add_link("journal/2026-12-16.org", "agent hub", HUB)  # already linked
    with pytest.raises(LookupError):
        w.add_link("journal/2026-12-16.org", "Tasks", "missing-id")
    assert _check(repo) == []


def test_dry_run_writes_nothing(repo):
    w = VaultWriter(repo, dry_run=True)
    r = w.add_link("journal/2026-12-16.org", "agent hub", HUB)
    assert not r.written and f"+Also the [[id:{HUB}][agent hub]]" in r.diff
    assert "[[id:" not in (repo / "journal/2026-12-16.org").read_text()


def test_write_text_refuses_id_change(repo):
    w = VaultWriter(repo)
    rel = "projects/20251119-sesame.org"
    with pytest.raises(PolicyViolation):
        w.write_text(rel, (repo / rel).read_text().replace(SESAME, "other"))


def test_slugify():
    assert slugify("Open-Loops: Design (v2)!") == "open_loops_design_v2"
    assert slugify("???") == "note"


# ------------------------------------------------------------ change set


def test_change_set_commits_on_branch_and_leaves_worktree_alone(repo):
    (repo / "journal/2026-12-16.org").write_text(JOURNAL + "uncommitted human edit\n")
    cs = VaultChangeSet(repo, "agent/links", actor="librarian", message="Link Sesame")
    with cs as w:
        w.add_link("journal/2026-12-16.org", "Sesame", SESAME)
        w.create_node("Loops", folder="references")
    res = cs.result
    assert res.commit and len(res.files) == 2 and not res.pushed
    log = _git(repo, "log", "-1", "--format=%B", "agent/links")
    assert "Link Sesame" in log and "Agent: librarian" in log
    # The user's checkout and uncommitted edit are untouched.
    assert _git(repo, "branch", "--show-current").strip() == "main"
    assert (repo / "journal/2026-12-16.org").read_text().endswith("uncommitted human edit\n")
    assert len(_git(repo, "worktree", "list").splitlines()) == 1


def test_change_set_failure_deletes_branch(repo):
    with pytest.raises(PolicyViolation):
        with VaultChangeSet(repo, "agent/bad", actor="x", message="bad") as w:
            w.write_text("journal/2026-12-16.org", JOURNAL.replace("tired today.\n", ""))
    assert "agent/bad" not in _git(repo, "branch", "--list", "agent/bad")


def test_change_set_pushes_to_remote(repo, tmp_path):
    remote = tmp_path / "remote.git"
    subprocess.run(["git", "init", "-q", "--bare", str(remote)], check=True)
    _git(repo, "remote", "add", "origin", str(remote))
    cs = VaultChangeSet(repo, "agent/push", actor="a", message="m", push=True)
    with cs as w:
        w.create_node("Pushed", folder="references")
    assert cs.result.pushed
    assert "agent/push" in subprocess.run(
        ["git", "-C", str(remote), "branch"], capture_output=True, text=True
    ).stdout


def test_empty_change_set_does_nothing(repo):
    cs = VaultChangeSet(repo, "agent/empty", actor="a", message="m")
    with cs:
        pass
    assert cs.result.commit is None
    assert "agent/empty" not in _git(repo, "branch", "--list", "agent/empty")


# ------------------------------------------------------------------ cli


def test_check_cli_exit_codes(repo, capsys):
    assert check_main(["--root", str(repo), "--base", "main"]) == 0
    _edit(repo, "journal/2026-12-16.org", lambda t: t.replace("tired today.\n", ""))
    assert check_main(["--root", str(repo), "--base", "main", "--github"]) == 1
    out = capsys.readouterr().out
    assert "::error file=journal/2026-12-16.org" in out
    assert check_main(["--root", str(repo), "--all"]) == 0
    assert check_main(["--root", str(repo / "nope"), "--base", "main"]) == 2


def test_check_runs_without_third_party_packages(repo):
    """CI runs it from a bare checkout: only the standard library may be needed."""
    import sys
    from pathlib import Path

    src = Path(__file__).resolve().parents[2] / "src"
    code = (
        "import sys, importlib.abc\n"
        "class Block(importlib.abc.MetaPathFinder):\n"
        "    def find_spec(self, name, path, target=None):\n"
        "        third = {'numpy','requests','fastmcp','pydantic','yaml','rich'}\n"
        "        if name.split('.')[0] in third:\n"
        "            raise ImportError('blocked ' + name)\n"
        "sys.meta_path.insert(0, Block())\n"
        f"sys.path.insert(0, {str(src)!r})\n"
        "from engineering_hub.vault.check import main\n"
        f"sys.exit(main(['--root', {str(repo)!r}, '--base', 'main']))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-I", "-c", code],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
