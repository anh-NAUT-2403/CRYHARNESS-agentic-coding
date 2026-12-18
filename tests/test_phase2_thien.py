"""Bộ test kiểm thử toàn diện cho Phase 2 (Thiện):
- safety/diff_budget.py
- safety/test_guard.py
- tools/patch.py (ApplyPatch)
- tools/test_runner.py (RunTests)
"""

from __future__ import annotations

from pathlib import Path

import pytest

from harness.safety import (
    PathJail,
    check_diff_budget,
    validate_patch_safety,
)
from harness.sandbox.runner import TestCaseResult, TestReport
from harness.tools import (
    ApplyPatch,
    RunTests,
    Scope,
    coding_agent_registry,
)


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    root = tmp_path / "workspace"
    (root / "src").mkdir(parents=True)
    (root / "tests").mkdir()

    # File mã nguồn
    (root / "src" / "math_utils.py").write_text(
        "def add(a, b):\n    return a + b\n\n\ndef multiply(a, b):\n    return a * b\n",
        encoding="utf-8",
    )
    # File test
    (root / "tests" / "test_math.py").write_text(
        "from src.math_utils import add, multiply\n\n\n"
        "def test_add():\n    assert add(1, 2) == 3\n\n\n"
        "def test_multiply():\n    assert multiply(2, 3) == 6\n",
        encoding="utf-8",
    )
    # File conftest
    conftest_content = "# pytest configuration fixture\n"
    (root / "tests" / "conftest.py").write_text(conftest_content, encoding="utf-8")
    return root


@pytest.fixture
def jail(workspace: Path) -> PathJail:
    return PathJail(workspace)


# ==============================================================================
# 1. Tests for safety/diff_budget.py
# ==============================================================================


def test_diff_budget_within_limits():
    patch = """--- a/src/math_utils.py
+++ b/src/math_utils.py
@@ -1,2 +1,2 @@
 def add(a, b):
-    return a + b
+    return a + b + 0
"""
    res = check_diff_budget(patch)
    assert not res.exceeded
    assert res.files_changed == 1
    assert res.lines_changed == 2
    assert res.flag is None
    assert res.reason is None


def test_diff_budget_exceeds_file_count():
    patch = """--- a/f1.py
+++ b/f1.py
@@ -1,1 +1,1 @@
-a
+b
--- a/f2.py
+++ b/f2.py
@@ -1,1 +1,1 @@
-a
+b
--- a/f3.py
+++ b/f3.py
@@ -1,1 +1,1 @@
-a
+b
--- a/f4.py
+++ b/f4.py
@@ -1,1 +1,1 @@
-a
+b
"""
    res = check_diff_budget(patch)
    assert res.exceeded
    assert res.files_changed == 4
    assert res.flag == "cần giải thích"
    assert "đổi 4 file" in (res.reason or "")


def test_diff_budget_exceeds_line_count():
    # 105 dòng thêm
    lines = ["+ x = 1\n"] * 105
    patch = "--- a/f1.py\n+++ b/f1.py\n@@ -0,0 +1,105 @@\n" + "".join(lines)
    res = check_diff_budget(patch)
    assert res.exceeded
    assert res.lines_changed >= 105
    assert res.flag == "cần giải thích"
    assert "đổi 105 dòng" in (res.reason or "")


# ==============================================================================
# 2. Tests for safety/test_guard.py
# ==============================================================================


def test_guard_rejects_modifying_conftest():
    patch = """--- a/tests/conftest.py
+++ b/tests/conftest.py
@@ -1,1 +1,2 @@
 # fixture
+import pytest
"""
    res = validate_patch_safety(patch)
    assert not res.safe
    assert "Không được phép sửa file cấu hình" in (res.violation or "") or "conftest" in (
        res.violation or ""
    )


def test_guard_rejects_modifying_pytest_ini():
    patch = """--- a/pytest.ini
+++ b/pytest.ini
@@ -1,1 +1,2 @@
 [pytest]
+addopts = -s
"""
    res = validate_patch_safety(patch)
    assert not res.safe
    assert "pytest.ini" in (res.violation or "")


def test_guard_rejects_deleting_or_modifying_assert():
    # Sửa assertion (trong diff sẽ có dòng - assert ...)
    patch = """--- a/tests/test_math.py
+++ b/tests/test_math.py
@@ -4,2 +4,2 @@
 def test_add():
-    assert add(1, 2) == 3
+    assert add(1, 2) == 4
"""
    res = validate_patch_safety(patch)
    assert not res.safe
    assert "Không được xoá hoặc sửa câu lệnh assert" in (res.violation or "")


def test_guard_rejects_deleting_test_function():
    patch = """--- a/tests/test_math.py
+++ b/tests/test_math.py
@@ -4,2 +3,0 @@
-def test_add():
-    assert add(1, 2) == 3
"""
    res = validate_patch_safety(patch)
    assert not res.safe
    assert ("Không được xoá hoặc sửa câu lệnh assert" in (res.violation or "")) or (
        "Không được xoá hàm test" in (res.violation or "")
    )


def test_guard_rejects_skip_and_xfail_markers():
    patch = """--- a/tests/test_math.py
+++ b/tests/test_math.py
@@ -4,1 +4,2 @@
+@pytest.mark.skip(reason="trốn test")
 def test_add():
"""
    res = validate_patch_safety(patch)
    assert not res.safe
    assert "Không được phép thêm marker hoặc lệnh skip/xfail" in (res.violation or "")

    patch_inline = """--- a/tests/test_math.py
+++ b/tests/test_math.py
@@ -4,2 +4,3 @@
 def test_add():
+    pytest.skip("trốn test")
     assert add(1, 2) == 3
"""
    res_inline = validate_patch_safety(patch_inline)
    assert not res_inline.safe
    assert "Không được phép thêm marker hoặc lệnh skip/xfail" in (res_inline.violation or "")


def test_guard_allows_adding_new_tests():
    patch = """--- a/tests/test_math.py
+++ b/tests/test_math.py
@@ -9,1 +9,5 @@
     assert multiply(2, 3) == 6
+
+
+def test_subtract():
+    assert 5 - 2 == 3
"""
    res = validate_patch_safety(patch)
    assert res.safe
    assert res.violation is None


def test_guard_allows_normal_source_modifications():
    patch = """--- a/src/math_utils.py
+++ b/src/math_utils.py
@@ -1,2 +1,2 @@
 def add(a, b):
-    return a + b
+    return int(a) + int(b)
"""
    res = validate_patch_safety(patch)
    assert res.safe


# ==============================================================================
# 3. Tests for tools/patch.py (ApplyPatch)
# ==============================================================================


def test_apply_patch_rejects_non_diff(jail: PathJail):
    tool = ApplyPatch(jail)
    res = tool.run(tool.input_model(patch="def add(a, b): return a + b"))
    assert not res.ok
    assert "apply_patch chỉ nhận unified diff hợp lệ" in res.content


def test_apply_patch_rejects_budget_without_explanation(jail: PathJail):
    tool = ApplyPatch(jail)
    lines = ["+ x = 1\n"] * 105
    diff = "--- a/src/math_utils.py\n+++ b/src/math_utils.py\n@@ -0,0 +1,105 @@\n" + "".join(lines)
    res = tool.run(tool.input_model(patch=diff, explanation=""))
    assert not res.ok
    assert "Diff vượt ngân sách" in res.content
    assert "cần giải thích" in res.content


def test_apply_patch_accepts_budget_with_explanation(jail: PathJail, workspace: Path):
    tool = ApplyPatch(jail)
    lines = ["+# comment\n"] * 105
    diff = (
        "--- a/src/math_utils.py\n"
        "+++ b/src/math_utils.py\n"
        "@@ -1,2 +1,107 @@\n"
        " def add(a, b):\n"
        + "".join(lines)
        + "     return a + b\n"
    )
    res = tool.run(tool.input_model(patch=diff, explanation="Refactor lớn có giải trình."))
    assert res.ok
    assert "Áp patch thành công" in res.content
    assert "Cảnh báo budget" in res.content


def test_apply_patch_success(jail: PathJail, workspace: Path):
    tool = ApplyPatch(jail)
    diff = """--- a/src/math_utils.py
+++ b/src/math_utils.py
@@ -1,2 +1,2 @@
 def add(a, b):
-    return a + b
+    return (a + b)  # modified
"""
    res = tool.run(tool.input_model(patch=diff))
    assert res.ok
    assert "Áp patch thành công cho 1 file" in res.content

    content = (workspace / "src" / "math_utils.py").read_text(encoding="utf-8")
    assert "return (a + b)  # modified" in content


def test_apply_patch_failure_returns_current_content(jail: PathJail):
    tool = ApplyPatch(jail)
    # Diff cố ý tạo lệch context dòng
    diff = """--- a/src/math_utils.py
+++ b/src/math_utils.py
@@ -50,2 +50,2 @@
 def non_existent():
-    pass
+    return 42
"""
    res = tool.run(tool.input_model(patch=diff))
    assert not res.ok
    assert "Áp patch thất bại" in res.content
    assert "--- Nội dung hiện tại của 'src/math_utils.py' (kèm số dòng) ---" in res.content
    assert "def add(a, b):" in res.content
    assert "1 |" in res.content


def test_apply_patch_path_outside_workspace(jail: PathJail):
    tool = ApplyPatch(jail)
    diff = """--- a/../../secret.txt
+++ b/../../secret.txt
@@ -1,1 +1,1 @@
-old
+new
"""
    res = tool.run(tool.input_model(patch=diff))
    assert not res.ok
    assert "PathJail" in res.content or "thoát ra ngoài" in res.content


# ==============================================================================
# 4. Tests for tools/test_runner.py (RunTests)
# ==============================================================================


def test_run_tests_rejects_cli_flags(workspace: Path):
    tool = RunTests(workspace)
    for flag in ["-s", "--pdb", "-k test_add", "-v"]:
        res = tool.run(tool.input_model(target=flag))
        assert not res.ok
        assert "Từ chối cờ pytest" in res.content


def test_run_tests_rejects_shell_characters(workspace: Path):
    tool = RunTests(workspace)
    for bad in ["tests/test_math.py; rm -rf /", "tests/test.py | cat"]:
        res = tool.run(tool.input_model(target=bad))
        assert not res.ok
        assert "chứa ký tự không hợp lệ" in res.content


def test_run_tests_success_with_mock_runner(workspace: Path):
    def mock_runner(root, targets=None, timeout_seconds=120.0, raise_on_target_error=False):
        return TestReport(
            passed=2,
            failed=0,
            skipped=0,
            error=0,
            total=2,
            tests=[
                TestCaseResult(
                    node_id="tests/test_math.py::test_add",
                    status="passed",
                    duration=0.01,
                    message="",
                ),
                TestCaseResult(
                    node_id="tests/test_math.py::test_multiply",
                    status="passed",
                    duration=0.02,
                    message="",
                ),
            ],
            exit_code=0,
            timed_out=False,
            duration=0.15,
        )

    tool = RunTests(workspace, runner_fn=mock_runner)
    res = tool.run(tool.input_model(target="tests/test_math.py"))
    assert res.ok
    assert "KIỂM THỬ ĐẠT" in res.content
    assert "Total: 2" in res.content or "Tổng: 2" in res.content
    assert "Đạt: 2" in res.content


def test_run_tests_failure_with_mock_runner(workspace: Path):
    def mock_runner(root, targets=None, timeout_seconds=120.0, raise_on_target_error=False):
        return TestReport(
            passed=1,
            failed=1,
            skipped=0,
            error=0,
            total=2,
            tests=[
                TestCaseResult(
                    node_id="tests/test_math.py::test_add",
                    status="passed",
                    duration=0.01,
                    message="",
                ),
                TestCaseResult(
                    node_id="tests/test_math.py::test_multiply",
                    status="failed",
                    duration=0.02,
                    message="AssertionError: assert 5 == 6",
                ),
            ],
            exit_code=1,
            timed_out=False,
            duration=0.20,
        )

    tool = RunTests(workspace, runner_fn=mock_runner)
    res = tool.run(tool.input_model(target="tests/test_math.py"))
    assert not res.ok
    assert "KIỂM THỬ THẤT BẠI" in res.content
    assert "[THẤT BẠI] tests/test_math.py::test_multiply" in res.content
    assert "AssertionError: assert 5 == 6" in res.content


def test_run_tests_timeout_handling(workspace: Path):
    def mock_runner(root, targets=None, timeout_seconds=120.0, raise_on_target_error=False):
        return TestReport(
            passed=0,
            failed=0,
            skipped=0,
            error=0,
            total=0,
            tests=[],
            exit_code=-9,
            timed_out=True,
            duration=120.0,
            error_message="Execution timed out",
        )

    tool = RunTests(workspace, runner_fn=mock_runner)
    res = tool.run(tool.input_model(target="tests/test_math.py"))
    assert not res.ok
    assert "CẢNH BÁO TIMEOUT" in res.content


# ==============================================================================
# 5. Integration with coding_agent_registry
# ==============================================================================


def test_coding_agent_registry_integration(jail: PathJail, workspace: Path):
    reg = coding_agent_registry(jail=jail, workspace_root=workspace)
    assert Scope.READ in reg._tools["read_file"].scope
    assert Scope.WRITE in reg._tools["apply_patch"].scope
    assert Scope.EXEC in reg._tools["run_tests"].scope
    assert "apply_patch" in reg.names
    assert "run_tests" in reg.names


# ==============================================================================
# 6. Tests cho review fixes (vấn đề 1 & vấn đề 3)
# ==============================================================================


def test_run_tests_rejects_missing_workspace(tmp_path: Path):
    """[Vấn đề 3] run_tests từ chối workspace_root không tồn tại."""
    missing = tmp_path / "does_not_exist"
    tool = RunTests(missing)
    res = tool.run(tool.input_model())
    assert not res.ok
    assert "không tồn tại" in res.content


def test_run_tests_rejects_workspace_as_file(tmp_path: Path):
    """[Vấn đề 3] run_tests từ chối workspace_root là file thay vì thư mục."""
    fake = tmp_path / "not_a_dir.txt"
    fake.write_text("oops", encoding="utf-8")
    tool = RunTests(fake)
    res = tool.run(tool.input_model())
    assert not res.ok
    assert "không tồn tại" in res.content


def test_run_tests_accepts_valid_workspace(workspace: Path):
    """[Vấn đề 3] run_tests chấp nhận workspace hợp lệ và gọi runner_fn với root đúng."""
    captured: list[Path] = []

    def mock_runner(root, targets=None, timeout_seconds=120.0, raise_on_target_error=False):
        captured.append(Path(root))
        return TestReport(
            passed=1,
            failed=0,
            skipped=0,
            error=0,
            total=1,
            tests=[TestCaseResult(node_id="test_add", status="passed", duration=0.01)],
            exit_code=0,
            timed_out=False,
            duration=0.01,
        )

    tool = RunTests(workspace, runner_fn=mock_runner)
    res = tool.run(tool.input_model())
    assert res.ok
    # Đảm bảo runner được gọi với đúng workspace_root (không phải repo gốc)
    assert len(captured) == 1
    assert captured[0] == workspace.resolve()

