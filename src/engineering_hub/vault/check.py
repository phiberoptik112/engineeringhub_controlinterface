"""``vault check``: apply the vault policy to a git change set (for CI and hooks).

Compares the working tree (or a PR's head checkout) with the merge base of a
base ref and reports the problems the change introduces, using the rules in
:mod:`engineering_hub.vault.policy`.  Exit status 1 when there is an error.

Runs with the standard library alone, so a CI job can use a plain checkout of
the Hub repository::

    PYTHONPATH=hub/src python -m engineering_hub.vault.check --root vault --base origin/main

``--all`` reports standing problems in the whole vault instead (duplicate IDs,
dead links); they don't fail the run unless ``--strict`` is given.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from engineering_hub.vault.index import VaultIndex
from engineering_hub.vault.policy import Change, Finding, Policy, has_errors


class GitError(RuntimeError):
    pass


def _git(root: Path, *args: str, check: bool = True) -> str:
    proc = subprocess.run(
        ["git", "-C", str(root), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if check and proc.returncode != 0:
        raise GitError(f"git {' '.join(args)}: {proc.stderr.strip()}")
    return proc.stdout if proc.returncode == 0 else ""


def default_base(root: Path) -> str:
    """The PR's base in GitHub Actions, else origin/main, else HEAD."""
    gh = os.environ.get("GITHUB_BASE_REF")
    if gh:
        return f"origin/{gh}"
    for ref in ("origin/main", "main"):
        if _git(root, "rev-parse", "--verify", "--quiet", ref, check=False).strip():
            return ref
    return "HEAD"


def changes_since(root: Path, base: str) -> tuple[str, list[Change]]:
    """(merge base, changes) between the merge base of *base* and the working tree.

    Includes uncommitted and untracked files, so it works the same locally
    and on a CI checkout.  Renames count as a delete plus an add.
    """
    mb = _git(root, "merge-base", base, "HEAD", check=False).strip() or base
    names = _git(root, "diff", "--name-only", "--no-renames", "-z", mb).split("\0")
    names += _git(root, "ls-files", "--others", "--exclude-standard", "-z").split("\0")
    changes = []
    for path in sorted({n for n in names if n}):
        is_org = path.endswith(".org")
        before = None
        if _exists_at(root, mb, path):
            # Only .org text matters to the rules; other files count as present.
            before = _git(root, "show", f"{mb}:{path}", check=False) if is_org else ""
        file = root / path
        after = None
        if file.is_file():
            after = file.read_text(encoding="utf-8", errors="replace") if is_org else ""
        changes.append(Change(path, before, after))
    return mb, changes


def _exists_at(root: Path, rev: str, path: str) -> bool:
    proc = subprocess.run(
        ["git", "-C", str(root), "cat-file", "-e", f"{rev}:{path}"], capture_output=True
    )
    return proc.returncode == 0


def run_check(
    root: Path, base: str | None = None, policy: Policy | None = None
) -> tuple[str, list[Change], list[Finding]]:
    policy = policy or Policy()
    root = root.resolve()
    mb, changes = changes_since(root, base or default_base(root))
    findings = policy.check_changes(changes, VaultIndex.build(root)) if changes else []
    return mb, changes, findings


def _emit(findings: list[Finding], *, as_json: bool, github: bool, header: str) -> None:
    if as_json:
        print(json.dumps([f.to_dict() for f in findings], indent=2))
        return
    print(header)
    for f in findings:
        print(("  " + f.format()) if not github else f.github())
    errors = sum(1 for f in findings if f.severity == "error")
    warnings = len(findings) - errors
    print(f"{errors} error(s), {warnings} warning(s).")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="vault check", description="Check vault changes against the editing rules."
    )
    ap.add_argument("--root", default=".", help="Vault root (a git work tree)")
    ap.add_argument("--base", default=None, help="Base ref (default: PR base or origin/main)")
    ap.add_argument("--all", action="store_true", help="Report standing problems in the vault")
    ap.add_argument("--strict", action="store_true", help="With --all, fail on any error")
    ap.add_argument("--json", action="store_true", help="JSON output")
    ap.add_argument(
        "--github",
        action="store_true",
        default=bool(os.environ.get("GITHUB_ACTIONS")),
        help="GitHub Actions annotations (default inside Actions)",
    )
    args = ap.parse_args(argv)
    root = Path(args.root).expanduser().resolve()
    policy = Policy()

    if args.all:
        findings = policy.check_vault(VaultIndex.build(root))
        _emit(findings, as_json=args.json, github=args.github, header=f"Vault: {root}")
        return 1 if args.strict and has_errors(findings) else 0

    try:
        mb, changes, findings = run_check(root, args.base, policy)
    except GitError as exc:
        print(f"vault check: {exc}", file=sys.stderr)
        return 2
    header = f"{len(changes)} changed file(s) since {mb[:12]}"
    _emit(findings, as_json=args.json, github=args.github, header=header)
    return 1 if has_errors(findings) else 0


if __name__ == "__main__":
    sys.exit(main())
