"""Regression cases reproduced in the review of UC3 phase 2."""

import difflib
import os
import py_compile

import pytest

from harness.safety import PathJail, check_diff_budget
from harness.sandbox import Workspace, run_pytest
from harness.sandbox.runner import LinuxNamespaceProvider, TestReport
from harness.tools import ApplyPatch, RunTests


def make_diff(path, before, after, *, prefixed=True, context=3):
    old = ("a/" if prefixed else "") + path if before is not None else "/dev/null"
    new = ("b/" if prefixed else "") + path if after is not None else "/dev/null"
    lines = difflib.unified_diff(
        (before or "").splitlines(keepends=True),
        (after or "").splitlines(keepends=True),
        fromfile=old,
        tofile=new,
        n=context,
    )
    return "".join(
        line if line.endswith("\n") else line + "\n\\ No newline at end of file\n" for line in lines
    )


def apply(root, patch, explanation=""):
    tool = ApplyPatch(PathJail(root))
    return tool.run(tool.input_model(patch=patch, explanation=explanation))


@pytest.mark.parametrize("prefixed", [False, True])
@pytest.mark.parametrize(
    "before,after",
    [
        ("def test_x():\n    assert 1 == 2\n", "def test_x():\n    assert 1 == 1\n"),
        (
            "def test_x():\n    assert (\n        1 == 2\n    )\n",
            "def test_x():\n    assert (\n        1 == 1\n    )\n",
        ),
        (
            "import pytest\ndef test_x():\n    assert False\n",
            "import pytest\npytestmark = pytest.mark.skip(reason='skip')\n"
            "def test_x():\n    assert False\n",
        ),
        (
            "def test_x():\n    assert False\n",
            "from pytest import skip as bypass\ndef test_x():\n    bypass()\n    assert False\n",
        ),
        ("def test_x():\n    assert False\n", "def test_x():\n    return\n    assert False\n"),
        ("def test_x():\n    print('test')\n", None),
    ],
)
def test_test_changes_are_blocked(tmp_path, prefixed, before, after):
    target = tmp_path / "test_demo.py"
    target.write_text(before)
    result = apply(tmp_path, make_diff(target.name, before, after, prefixed=prefixed))
    assert not result.ok, result.content
    assert target.read_text() == before


def test_symlink_alias_cannot_hide_test_path(tmp_path):
    before = "def test_x():\n    assert False\n"
    target = tmp_path / "test_demo.py"
    target.write_text(before)
    (tmp_path / "alias.py").symlink_to(target.name)
    result = apply(tmp_path, make_diff("alias.py", before, before.replace("False", "True")))
    assert not result.ok
    assert target.read_text() == before


def test_new_file_diff_cannot_replace_existing_test(tmp_path):
    before = "def test_x():\n    assert False\n"
    target = tmp_path / "test_demo.py"
    target.write_text(before)
    result = apply(tmp_path, make_diff(target.name, None, "def test_fake():\n    assert True\n"))
    assert not result.ok
    assert target.read_text() == before


@pytest.mark.parametrize(
    "path,before,after",
    [
        ("conftest.py", "# fixtures\n", "# changed\n"),
        ("pytest.ini", "[pytest]\n", "[pytest]\naddopts = --collect-only\n"),
        (
            "pyproject.toml",
            '[tool.pytest.ini_options]\ntestpaths = ["tests"]\n',
            '[tool.pytest.ini_options]\ntestpaths = ["empty"]\n',
        ),
        (
            "setup.cfg",
            "[tool:pytest]\npython_functions = test_*\n",
            "[tool:pytest]\npython_functions = hidden_*\n",
        ),
    ],
)
def test_pytest_configuration_cannot_be_changed(tmp_path, path, before, after):
    (tmp_path / path).write_text(before)
    assert not apply(tmp_path, make_diff(path, before, after)).ok
    assert (tmp_path / path).read_text() == before


def test_unrelated_project_config_remains_editable(tmp_path):
    before = '[project]\nversion = "1"\n[tool.pytest.ini_options]\ntestpaths = ["tests"]\n'
    after = before.replace('version = "1"', 'version = "2"')
    (tmp_path / "pyproject.toml").write_text(before)
    assert apply(tmp_path, make_diff("pyproject.toml", before, after)).ok
    assert (tmp_path / "pyproject.toml").read_text() == after


def test_adding_test_to_existing_file_is_allowed(tmp_path):
    before = "def test_old():\n    assert True\n"
    after = before + "\ndef test_new():\n    assert 1 + 1 == 2\n"
    (tmp_path / "test_demo.py").write_text(before)
    assert apply(tmp_path, make_diff("test_demo.py", before, after)).ok
    assert (tmp_path / "test_demo.py").read_text() == after


@pytest.mark.parametrize("git_headers", [False, True])
def test_multifile_diff_changes_only_the_requested_lines(tmp_path, git_headers):
    before = "left = 0\nright = 0\n"
    changes = {"one.py": "left = 1\nright = 0\n", "two.py": "left = 0\nright = 2\n"}
    patch = ""
    for name, after in changes.items():
        (tmp_path / name).write_text(before)
        if git_headers:
            patch += f"diff --git a/{name} b/{name}\n"
        patch += make_diff(name, before, after, context=0)
    result = apply(tmp_path, patch)
    assert result.ok, result.content
    assert {name: (tmp_path / name).read_text() for name in changes} == changes


@pytest.mark.parametrize("prefixed", [False, True])
def test_four_file_budget_cannot_be_bypassed(tmp_path, prefixed):
    patch = "".join(make_diff(f"f{i}.py", None, "value = 1\n", prefixed=prefixed) for i in range(4))
    budget = check_diff_budget(patch)
    assert budget.files_changed == 4
    assert budget.lines_changed == 4
    assert budget.exceeded
    assert not apply(tmp_path, patch).ok
    assert not list(tmp_path.iterdir())
    assert apply(tmp_path, patch, explanation="Bug affects all four modules").ok
    assert len(list(tmp_path.iterdir())) == 4


@pytest.mark.parametrize(
    "before,after,context",
    [
        ("first\nsecond\n", "first\ninserted\nsecond\n", 0),
        ("first\nsecond\n", "first\ninserted\nsecond\n", 3),
        ("first\n\n", "second\n\n", 3),
        ("old", "new", 3),
        ("old", "new\n", 3),
        ("old\n", "new", 3),
        ("old\r\nblank\r\n", "new\r\nblank\r\n", 3),
        ("old\n", None, 3),
        (None, "new", 3),
    ],
)
def test_diff_positions_and_line_endings_are_exact(tmp_path, before, after, context):
    target = tmp_path / "module.txt"
    if before is not None:
        target.write_bytes(before.encode())
    result = apply(tmp_path, make_diff(target.name, before, after, context=context))
    assert result.ok, result.content
    if after is None:
        assert not target.exists()
    else:
        assert target.read_bytes() == after.encode()


@pytest.mark.parametrize("tail", ["keep\r\n", "keep"])
def test_lf_patch_preserves_crlf_source_bytes(tmp_path, tail):
    target = tmp_path / "module.py"
    before = "old\r\n" + tail
    after = "new\r\n" + tail
    target.write_bytes(before.encode())
    patch = make_diff(target.name, before.replace("\r\n", "\n"), after.replace("\r\n", "\n"))
    result = apply(tmp_path, patch)
    assert result.ok, result.content
    assert target.read_bytes() == after.encode()


def test_lf_transport_does_not_guess_mixed_source_line_endings(tmp_path):
    target = tmp_path / "module.py"
    before = b"old\r\nkeep\n"
    target.write_bytes(before)
    result = apply(tmp_path, make_diff(target.name, "old\nkeep\n", "new\nkeep\n"))
    assert not result.ok
    assert target.read_bytes() == before


@pytest.mark.parametrize(
    "patch",
    [
        "--- a/a.py\n+++ b/a.py\n@@ -1,99 +1,99 @@\n-old\n+new\n",
        "--- a/a.py\n+++ b/a.py\n@@ -1 +1 @@\n-old\n+new\n+extra\n",
        "--- a/a.py\n+++ /dev/null\n@@ -1 +0,0 @@\n-old\n",
    ],
)
def test_malformed_or_partial_deletion_diff_is_rejected(tmp_path, patch):
    (tmp_path / "a.py").write_text("old\nkeep\n")
    assert not apply(tmp_path, patch).ok
    assert (tmp_path / "a.py").read_text() == "old\nkeep\n"


def test_patch_failure_does_not_write_previous_files_and_returns_context(tmp_path):
    for name in ("one.py", "two.py"):
        (tmp_path / name).write_text("old\n")
    patch = make_diff("one.py", "old\n", "new\n") + make_diff("two.py", "wrong\n", "new\n")
    result = apply(tmp_path, patch)
    assert not result.ok
    assert "1 | old" in result.content
    assert all((tmp_path / name).read_text() == "old\n" for name in ("one.py", "two.py"))


@pytest.mark.parametrize(
    "fields",
    [
        {"cleanup_success": False, "cleanup_error": "container still running"},
        {"cleanup_error": "container still running"},
        {"error_message": "runner error"},
        {"cleanup_success": False},
    ],
)
def test_runner_error_cannot_be_reported_as_pass(tmp_path, fields):
    report = TestReport(passed=1, total=1, exit_code=0, **fields)
    tool = RunTests(tmp_path, runner_fn=lambda **kwargs: report)
    result = tool.run(tool.input_model())
    assert not result.ok
    assert "KIỂM THỬ ĐẠT" not in result.content
    assert "DỌN DẸP" in result.content or "runner error" in result.content


@pytest.mark.parametrize("base_dir", [".workspaces", "build/workspaces"])
def test_workspace_inside_source_is_safe(tmp_path, base_dir):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "module.py").write_text("value = 1\n")
    (repo / ".gitignore").write_text(".workspaces/\n")
    ws = Workspace(repo, "nested", base_dir=repo / base_dir)
    assert (ws.path / "module.py").read_text() == "value = 1\n"
    assert not (ws.path / ".workspaces").exists()
    assert not (ws.path / base_dir / "nested").exists()
    ws.cleanup()
    assert (repo / "module.py").read_text() == "value = 1\n"


def test_real_runner_ignores_stale_bytecode_and_returns_reusable_node_ids(tmp_path):
    if not LinuxNamespaceProvider().is_available():
        pytest.skip("Requires Linux network/PID namespaces")
    source = tmp_path / "calc.py"
    before = "def add(a, b):\n    return a - b\n"
    source.write_text(before)
    timestamp = source.stat().st_mtime
    py_compile.compile(str(source), doraise=True)
    (tmp_path / "test_calc.py").write_text(
        "import pytest\nfrom calc import add\nclass TestCalc:\n"
        "    @pytest.mark.parametrize('a,b', [(2,3), (-2,3)], ids=['a.b', 'negative'])\n"
        "    def test_add(self, a, b):\n        assert add(a,b) == a+b\n"
    )
    assert apply(tmp_path, make_diff("calc.py", before, before.replace("a - b", "a + b"))).ok
    os.utime(source, (timestamp, timestamp))
    report = run_pytest(tmp_path, timeout_seconds=15)
    assert report.is_success, report
    assert report.passed == 2
    node_id = "test_calc.py::TestCalc::test_add[a.b]"
    assert node_id in [test.node_id for test in report.tests]
    rerun = run_pytest(tmp_path, [node_id], timeout_seconds=15)
    assert rerun.is_success, rerun
    assert [test.node_id for test in rerun.tests] == [node_id]

