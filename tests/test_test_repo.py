"""Offline fixture preparation and protection against committing target repositories."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from harness.test_repo import AFTER, BEFORE, MARKER, SOURCE, install_repo_guard, prepare_repository

PROJECT = Path(__file__).resolve().parents[1]
GUARD = PROJECT / "scripts/check_test_repos.py"


def git(root, *args):
    return subprocess.check_output(
        ["git", "-c", "user.name=Fixture Test", "-c", "user.email=fixture@example.invalid", *args],
        cwd=root,
        text=True,
    ).strip()


@pytest.fixture
def upstream(tmp_path):
    root = tmp_path / "upstream"
    root.mkdir()
    git(root, "init", "-q")
    (root / "schedule").mkdir()
    (root / SOURCE).write_text(
        "class Scheduler:\n    def get_jobs(self, tag):\n        " + BEFORE + "\n"
    )
    git(root, "add", ".")
    git(root, "commit", "-qm", "fixture baseline")
    return root, git(root, "rev-parse", "HEAD")


def test_preparation_changes_only_the_known_filter(upstream, tmp_path):
    source, revision = upstream
    target = tmp_path / "test-repos/schedule"
    prepare_repository(target, source_url=str(source), revision=revision, tag=None)
    text = (target / SOURCE).read_text()
    assert AFTER in text and BEFORE not in text
    diff = git(target, "diff", "--numstat")
    assert diff == f"1\t1\t{SOURCE}"
    original = (source / SOURCE).read_text()
    assert BEFORE in original and AFTER not in original
    # Execute the tiny offline fixture to demonstrate the same reversed filtering semantics.
    namespace = {}
    exec(text, namespace)
    scheduler = namespace["Scheduler"]()
    from types import SimpleNamespace

    alpha = SimpleNamespace(tags={"alpha"})
    beta = SimpleNamespace(tags={"beta"})
    scheduler.jobs = [alpha, beta]
    assert scheduler.get_jobs("alpha") == [beta]
    marker = json.loads((target / MARKER).read_text())
    assert marker["revision"] == revision
    before = (target / SOURCE).stat().st_mtime_ns
    prepare_repository(target, source_url=str(source), revision=revision, tag=None)
    assert (target / SOURCE).stat().st_mtime_ns == before


def test_existing_user_work_is_not_overwritten(upstream, tmp_path):
    source, revision = upstream
    target = tmp_path / "test-repos/schedule"
    prepare_repository(target, source_url=str(source), revision=revision, tag=None)
    (target / SOURCE).write_text("my modified code")
    with pytest.raises(RuntimeError, match="không tự ghi đè"):
        prepare_repository(target, source_url=str(source), revision=revision, tag=None)
    assert (target / SOURCE).read_text() == "my modified code"


def test_unmanaged_existing_folder_is_preserved(tmp_path):
    target = tmp_path / "schedule"
    target.mkdir()
    (target / "mine").write_text("keep")
    with pytest.raises(RuntimeError, match="không tự ghi đè"):
        prepare_repository(target)
    assert (target / "mine").read_text() == "keep"


def test_wrong_revision_fails_without_leaving_a_target(upstream, tmp_path):
    source, _ = upstream
    target = tmp_path / "test-repos/schedule"
    with pytest.raises(RuntimeError, match="không khớp"):
        prepare_repository(target, source_url=str(source), revision="0" * 40, tag=None)
    assert not target.exists()


def test_ignore_and_guard_reject_force_added_repo(tmp_path):
    git(tmp_path, "init", "-q")
    shutil.copyfile(PROJECT / ".gitignore", tmp_path / ".gitignore")
    (tmp_path / "test-repos/schedule").mkdir(parents=True)
    downloaded = tmp_path / "test-repos/schedule/lib.py"
    downloaded.write_text("downloaded code")
    assert (
        git(tmp_path, "check-ignore", "test-repos/schedule/lib.py") == "test-repos/schedule/lib.py"
    )
    git(tmp_path, "add", "-f", "test-repos/schedule/lib.py")
    rejected = subprocess.run(
        [sys.executable, str(GUARD)], cwd=tmp_path, capture_output=True, text=True
    )
    assert rejected.returncode == 1 and "test-repos/schedule/lib.py" in rejected.stderr
    git(tmp_path, "commit", "-qm", "forced mistake")
    git(tmp_path, "rm", "test-repos/schedule/lib.py")
    git(tmp_path, "commit", "-qm", "remove mistake")
    # History must still be rejected after the leaked files were deleted from HEAD.
    rejected = subprocess.run(
        [sys.executable, str(GUARD), "--history"], cwd=tmp_path, capture_output=True, text=True
    )
    assert rejected.returncode == 1
    head = git(tmp_path, "rev-parse", "HEAD")
    rejected = subprocess.run(
        [sys.executable, str(GUARD), "--pre-push"],
        cwd=tmp_path,
        input=f"refs/heads/test {head} refs/heads/test {'0' * 40}\n",
        capture_output=True,
        text=True,
    )
    assert rejected.returncode == 1


def test_readme_is_allowed_and_existing_hooks_are_preserved(tmp_path):
    git(tmp_path, "init", "-q")
    (tmp_path / "test-repos").mkdir()
    (tmp_path / "test-repos/README.md").write_text("folder documentation")
    git(tmp_path, "add", "test-repos/README.md")
    assert subprocess.run([sys.executable, str(GUARD)], cwd=tmp_path).returncode == 0
    (tmp_path / ".githooks").mkdir()
    (tmp_path / ".githooks/pre-push").write_text("#!/bin/sh\n")
    assert install_repo_guard(tmp_path)
    assert git(tmp_path, "config", "--get", "core.hooksPath") == ".githooks"
    git(tmp_path, "config", "core.hooksPath", "existing-hooks")
    assert not install_repo_guard(tmp_path)
    assert git(tmp_path, "config", "--get", "core.hooksPath") == "existing-hooks"


def test_hook_setup_does_not_require_git_checkout_for_zip_users(tmp_path):
    (tmp_path / ".githooks").mkdir()
    (tmp_path / ".githooks/pre-push").write_text("#!/bin/sh\n")
    assert install_repo_guard(tmp_path) is False


@pytest.mark.parametrize("operation", ["hooks", "prepare"])
def test_missing_git_has_actionable_error_and_preserves_files(tmp_path, monkeypatch, operation):
    def missing_git(*args, **kwargs):
        raise FileNotFoundError("[WinError 2] The system cannot find the file specified")

    monkeypatch.setattr(subprocess, "run", missing_git)
    if operation == "hooks":
        hooks = tmp_path / ".githooks"
        hooks.mkdir()
        (hooks / "pre-push").write_text("keep existing hook")

    with pytest.raises(RuntimeError, match="git --version.*Git.*PATH"):
        if operation == "hooks":
            install_repo_guard(tmp_path)
        else:
            prepare_repository(tmp_path / "schedule")
    assert not (tmp_path / "schedule").exists()
    assert not list(tmp_path.glob(".schedule-prepare-*"))
    if operation == "hooks":
        assert (hooks / "pre-push").read_text() == "keep existing hook"

