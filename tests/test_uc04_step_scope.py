"""UC4: phạm vi từng bước, gộp patch trùng tệp, nạp sẵn mã, và diff không lẫn .pytest_cache."""

from __future__ import annotations

import pytest

from harness.agents.feature_implementer import (
    _merge_same_path,
    later_step_files,
    load_step_code,
)
from harness.safety import PathJail
from harness.safety.unified_diff import parse_unified_diff
from harness.sandbox import Workspace
from harness.schemas.feature import FeatureTask, PlanStep


def _task(*steps: tuple[str, list[str]]) -> FeatureTask:
    return FeatureTask(
        task_id="t1", title="t", objective="o", acceptance_criteria=["a"],
        steps=[PlanStep(name=name, files=files) for name, files in steps],
    )


def test_later_step_files_reserve_only_files_not_shared_with_current_step():
    task = _task(("impl", ["src/m.py"]), ("export", ["src/__init__.py"]),
                 ("tests", ["tests/test_m.py", "src/m.py"]))
    assert later_step_files(task, 0) == {"src/__init__.py", "tests/test_m.py"}
    assert later_step_files(task, 2) == set()
    assert later_step_files(task, None) == set()


def test_same_path_sections_are_merged_or_explained():
    two = (
        "--- a/m.py\n+++ b/m.py\n@@ -1,1 +1,1 @@\n-a\n+A\n"
        "--- a/m.py\n+++ b/m.py\n@@ -5,1 +5,1 @@\n-e\n+E\n"
    )
    merged, changed = _merge_same_path(parse_unified_diff(two))
    assert changed and len(merged) == 1
    assert [h.old_start for h in merged[0].hunks] == [1, 5]

    overlap = two.replace("@@ -5,1 +5,1 @@\n-e\n+E", "@@ -1,1 +1,1 @@\n-a\n+B")
    with pytest.raises(ValueError, match="MỘT section"):
        _merge_same_path(parse_unified_diff(overlap))


def test_step_code_preloads_current_files_and_earlier_changes(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "m.py").write_text("".join(f"x{i} = {i}\n" for i in range(1, 400)))
    (tmp_path / "src" / "__init__.py").write_text("from .m import x1\n")
    task = _task(("impl", ["src/m.py"]), ("export", ["src/__init__.py"]))
    diff = "--- a/src/m.py\n+++ b/src/m.py\n@@ -200,1 +200,1 @@\n-x200 = 0\n+x200 = 200\n"
    block = load_step_code(task, 1, PathJail(tmp_path), diff)
    assert '<current_code path="src/__init__.py" lines="1-1">' in block
    assert '<current_code path="src/m.py" lines="185-215">' in block

    big = load_step_code(task, 0, PathJail(tmp_path), None)
    assert 'lines="1-30"' in big and 'lines="340-399"' in big


def test_workspace_diff_and_checkpoints_ignore_pytest_cache(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "a.py").write_text("a = 1\n")
    ws = Workspace(repo, "cache-test", base_dir=tmp_path / "ws")
    cache = ws.path / ".pytest_cache" / "v"
    cache.mkdir(parents=True)
    (cache / "lastfailed").write_text("{}")
    (ws.path / "a.py").write_text("a = 2\n")
    diff = ws.diff()
    assert "a.py" in diff and ".pytest_cache" not in diff
    ws.checkpoint("after")
    assert ".pytest_cache" not in ws.diff("base")


def test_workspace_diff_ignores_pycache_from_approved_commands(tmp_path):
    # Lệnh pytest được duyệt qua run_command từng để lại .pyc, làm diff có dòng "Binary files".
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "a.py").write_text("a = 1\n")
    ws = Workspace(repo, "pyc-test", base_dir=tmp_path / "ws")
    (ws.path / "__pycache__").mkdir()
    (ws.path / "__pycache__" / "a.cpython-312.pyc").write_bytes(b"\x00\x01binary")
    (ws.path / "a.py").write_text("a = 2\n")
    diff = ws.diff()
    assert "a.py" in diff and "__pycache__" not in diff and "Binary files" not in diff
    ws.checkpoint("after")
    assert "__pycache__" not in ws.diff("base")


def test_node_id_for_test_of_later_step_falls_back_to_file(tmp_path):
    from harness.agents.feature_implementer import prepare_step
    from harness.schemas.feature import FeatureStepResult

    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_m.py").write_text("def test_old():\n    assert True\n")
    result = FeatureStepResult(
        summary="impl", patch="",
        test_targets=["tests/test_m.py::test_new", "tests/test_m.py::test_old"],
    )
    execution = prepare_step(result, PathJail(tmp_path))
    assert execution.result.test_targets == ["tests/test_m.py", "tests/test_m.py::test_old"]
