import json
from difflib import unified_diff
from pathlib import Path

import pytest

from harness.llm import FakeLLM, Usage, reply_tools, tool_call
from harness.llm.base import OutputLimitError
from harness.sandbox.runner import (
    DockerContainerProvider,
    ModuleCoverage,
    NetworkIsolationProvider,
    TestCaseResult,
    TestReport,
    _read_module_coverage,
    _run_pytest_with_provider,
)
from harness.tracing import Tracer
from harness.workflows import UnitTestDeps, UnitTestRequest, run_unit_test_generation

MODULE = "src/pricing.py"
TEST = "tests/test_generated.py"
NODE = f"{TEST}::test_discount"
BASE_NODE = "tests/test_existing.py::test_no_discount"
CONTRACT = "Eligible customers save ten percent."
SOURCE = 'def price(amount, eligible):\n    """' + CONTRACT + '"""\n    return amount\n'
TEST_SOURCE = (
    "from pricing import price\n\ndef test_discount():\n    assert price(100, True) == 90\n"
)


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "source"
    (root / "src").mkdir(parents=True)
    (root / MODULE).write_bytes(SOURCE.encode())
    (root / "tests").mkdir()
    (root / "tests/test_existing.py").write_text(
        "from pricing import price\n\n"
        "def test_no_discount():\n    assert price(100, False) == 100\n",
        encoding="utf-8",
    )
    return root


def patch(path, text):
    return "".join(unified_diff([], text.splitlines(keepends=True), "/dev/null", f"b/{path}"))


def submit(text=TEST_SOURCE, path=TEST):
    return reply_tools(
        tool_call("submit_unit_tests", explanation="Cover discount", patch=patch(path, text))
    )


def read_source():
    return reply_tools(tool_call("read_file", path=MODULE))


def report(*nodes, coverage):
    tests = [TestCaseResult(*node[:2], message=node[2] if len(node) == 3 else "") for node in nodes]
    passed = sum(test.status == "passed" for test in tests)
    failed = sum(test.status == "failed" for test in tests)
    skipped = sum(test.status == "skipped" for test in tests)
    return TestReport(
        passed=passed,
        failed=failed,
        skipped=skipped,
        total=len(tests),
        tests=tests,
        exit_code=1 if failed else (0 if tests else 5),
        coverage=coverage,
    )


def dependencies(repo, tmp_path, script, results):
    calls = []
    pending = iter(results)

    def runner(**kwargs):
        calls.append(kwargs)
        return next(pending)

    return UnitTestDeps(FakeLLM(script), repo, Tracer(), tmp_path / "runs", runner_fn=runner), calls


def test_generate_and_measure_same_module(repo, tmp_path):
    baseline = report((BASE_NODE, "passed"), coverage=ModuleCoverage(2, 3, 1, 2))
    after = report((BASE_NODE, "passed"), (NODE, "passed"), coverage=ModuleCoverage(3, 3, 2, 2))
    deps, calls = dependencies(repo, tmp_path, [read_source(), submit()], [baseline, after])

    result = run_unit_test_generation(UnitTestRequest(MODULE), deps)

    assert result.status == "success", result.message
    assert result.baseline.coverage.percent == 60
    assert result.after.coverage.percent == 100
    assert [call["coverage_module"] for call in calls] == [MODULE, MODULE]
    assert all(call["targets"] is None for call in calls)
    assert result.workspace_path / TEST != repo / TEST
    assert (result.workspace_path / MODULE).read_bytes() == (repo / MODULE).read_bytes()
    assert not (repo / TEST).exists()
    assert f"+++ b/{TEST}" in result.diff
    assert "unit-test-generation" in deps.llm.calls[0].messages[0].content


def test_test_generation_retries_truncated_output_with_room_for_a_complete_patch(repo, tmp_path):
    limits = []

    class Model(FakeLLM):
        max_tokens = 4_096

        def complete(self, messages, tools=None):
            limits.append(self.max_tokens)
            return super().complete(messages, tools)

    def truncated(_messages):
        raise OutputLimitError("Output truncated", Usage(100, 16_384), None)

    cov = ModuleCoverage(1, 2)
    deps, _ = dependencies(
        repo, tmp_path, [],
        [report((BASE_NODE, "passed"), coverage=cov),
         report((BASE_NODE, "passed"), (NODE, "passed"), coverage=ModuleCoverage(2, 2))],
    )
    deps.llm = Model([read_source(), truncated, submit()])
    result = run_unit_test_generation(UnitTestRequest(MODULE), deps)
    assert result.status == "success", result.message
    assert limits == [16_384, 16_384, 32_000]
    assert deps.llm.max_tokens == 4_096


def test_repairs_an_incorrect_test_without_editing_source(repo, tmp_path):
    zero = ModuleCoverage(0, 2)
    wrong = TEST_SOURCE.replace("== 90", "== 60")
    corrected = TEST_SOURCE.replace("price(100, True) == 90", "price(100, False) == 100")
    failure = "AssertionError: assert 100 == 60"
    deps, calls = dependencies(
        repo,
        tmp_path,
        [read_source(), submit(wrong), submit(corrected)],
        [
            report(coverage=zero),
            report((NODE, "failed", failure), coverage=zero),
            report((NODE, "passed"), coverage=ModuleCoverage(2, 2)),
        ],
    )

    result = run_unit_test_generation(UnitTestRequest(MODULE), deps)

    assert result.status == "success", result.message
    assert len(calls) == 3
    assert failure in deps.llm.calls[-1].messages[1].content
    assert "+    assert price(100, False) == 100" in result.diff
    assert "== 60" not in result.diff
    assert (result.workspace_path / MODULE).read_bytes() == SOURCE.encode()


@pytest.mark.parametrize("reproduces", [True, False])
def test_keeps_contract_and_evidence_for_reproduced_product_bug(repo, tmp_path, reproduces):
    bug = reply_tools(
        tool_call(
            "submit_unit_tests",
            explanation="Discount branch violates the documented contract",
            bug={"contract": CONTRACT, "node_id": NODE},
        )
    )
    cov = ModuleCoverage(2, 2)
    failed = report((NODE, "failed", "AssertionError: assert 100 == 90"), coverage=cov)
    deps, calls = dependencies(
        repo,
        tmp_path,
        [read_source(), submit(), bug],
        [
            report((BASE_NODE, "passed"), coverage=cov),
            failed,
            failed if reproduces else report((NODE, "passed"), coverage=cov),
        ],
    )

    result = run_unit_test_generation(UnitTestRequest(MODULE), deps)

    assert result.status == ("product_bug" if reproduces else "stopped"), result.message
    assert calls[-1]["targets"] == [NODE]
    assert (result.workspace_path / TEST).read_bytes() == TEST_SOURCE.encode()
    assert (result.workspace_path / MODULE).read_bytes() == SOURCE.encode()
    assert not (repo / TEST).exists()
    if reproduces:
        saved = json.loads(result.evidence_path.read_text(encoding="utf-8"))
        assert saved["contract"] == CONTRACT and saved["test"]["node_id"] == NODE
        assert "assert 100 == 90" in saved["test"]["message"]
        assert "assert price(100, True) == 90" in saved["diff"]
    else:
        assert result.evidence_path is None


def test_rejects_product_patch_and_requires_reading_module(repo, tmp_path):
    cov = ModuleCoverage(2, 2)
    deps, calls = dependencies(
        repo,
        tmp_path,
        [submit(), read_source(), submit(path=MODULE), submit()],
        [
            report((BASE_NODE, "passed"), coverage=cov),
            report((BASE_NODE, "passed"), (NODE, "passed"), coverage=cov),
        ],
    )
    result = run_unit_test_generation(UnitTestRequest(MODULE), deps)
    assert result.status == "success", result.message
    assert len(calls) == 2
    assert "Read the requested source file" in deps.llm.calls[1].messages[-1].content
    assert "Only new pytest" in deps.llm.calls[3].messages[-1].content
    assert (result.workspace_path / MODULE).read_bytes() == SOURCE.encode()


def test_checks_baseline_before_asking_model(repo, tmp_path):
    deps, calls = dependencies(repo, tmp_path, [], [TestReport(exit_code=4)])
    result = run_unit_test_generation(UnitTestRequest(MODULE), deps)
    assert result.status == "stopped"
    assert not deps.llm.calls
    assert len(calls) == 1


def test_stops_if_after_report_has_no_coverage_for_the_module(repo, tmp_path):
    baseline = report((BASE_NODE, "passed"), coverage=ModuleCoverage(2, 2))
    after = report((BASE_NODE, "passed"), (NODE, "passed"), coverage=None)
    deps, calls = dependencies(repo, tmp_path, [read_source(), submit()], [baseline, after])

    result = run_unit_test_generation(UnitTestRequest(MODULE), deps)

    assert result.status == "stopped"
    assert "Generated tests could not be verified" in result.message
    assert len(calls) == 2


def test_rejects_mutation_of_source_by_generated_test(repo, tmp_path):
    cov = ModuleCoverage(2, 2)

    def runner(**kwargs):
        root = Path(kwargs["root"])
        if (root / TEST).exists():
            (root / MODULE).write_text("malformed", encoding="utf-8")
        return report((BASE_NODE, "passed"), coverage=cov)

    deps = UnitTestDeps(
        FakeLLM([read_source(), submit()]), repo, Tracer(), tmp_path / "runs", runner_fn=runner
    )
    result = run_unit_test_generation(UnitTestRequest(MODULE), deps)
    assert result.status == "error"
    assert "modified baseline" in result.message
    assert (result.workspace_path / MODULE).read_bytes() == SOURCE.encode()
    assert (repo / MODULE).read_bytes() == SOURCE.encode()


class _TrustedFixtureProvider(NetworkIsolationProvider):
    """Exercise the real pytest-cov subprocess only with test-owned source."""

    def is_available(self, timeout=2.0):
        return True


def test_workflow_measures_file_and_branches_with_real_pytest_cov(repo, tmp_path):
    pytest.importorskip("pytest_cov")
    (repo / MODULE).write_bytes(
        b"def price(amount, eligible):\n"
        b"    if eligible:\n        return amount * 9 // 10\n    return amount\n"
    )
    provider = _TrustedFixtureProvider()

    def runner(**kwargs):
        return _run_pytest_with_provider(**(kwargs | {"timeout_seconds": 45}), provider=provider)

    deps = UnitTestDeps(
        FakeLLM([read_source(), submit()]), repo, Tracer(), tmp_path / "runs", runner_fn=runner
    )
    result = run_unit_test_generation(UnitTestRequest(MODULE, CONTRACT), deps)
    assert result.status == "success", result.message
    assert result.baseline.coverage == ModuleCoverage(3, 4, 1, 2)
    assert result.after.coverage == ModuleCoverage(4, 4, 2, 2)
    assert not list(result.workspace_path.glob(".coverage*"))


def test_no_existing_tests_has_measured_zero_baseline(tmp_path):
    pytest.importorskip("pytest_cov")
    repo = tmp_path / "source"
    (repo / "src").mkdir(parents=True)
    (repo / MODULE).write_text(
        "def price(amount, eligible):\n    return amount * 9 // 10 if eligible else amount\n",
        encoding="utf-8",
    )
    provider = _TrustedFixtureProvider()

    def runner(**kwargs):
        return _run_pytest_with_provider(**(kwargs | {"timeout_seconds": 45}), provider=provider)

    deps = UnitTestDeps(
        FakeLLM([read_source(), submit()]), repo, Tracer(), tmp_path / "runs", runner_fn=runner
    )
    result = run_unit_test_generation(UnitTestRequest(MODULE), deps)
    assert result.status == "success", result.message
    assert result.baseline.empty_test_suite
    assert result.after.is_success and result.after.coverage.percent == 100


def test_workflow_rejects_real_coverage_report_that_omits_target(repo, tmp_path):
    pytest.importorskip("pytest_cov")
    (repo / ".coveragerc").write_text("[report]\nomit = */pricing.py\n", encoding="utf-8")
    (repo / "src/other.py").write_text("VALUE = 1\n", encoding="utf-8")
    with (repo / "tests/test_existing.py").open("a", encoding="utf-8") as tests:
        tests.write("\n\ndef test_other():\n    from other import VALUE\n    assert VALUE == 1\n")
    provider = _TrustedFixtureProvider()

    def runner(**kwargs):
        return _run_pytest_with_provider(**(kwargs | {"timeout_seconds": 45}), provider=provider)

    deps = UnitTestDeps(FakeLLM([]), repo, Tracer(), tmp_path / "runs", runner_fn=runner)
    result = run_unit_test_generation(UnitTestRequest(MODULE), deps)

    assert result.status == "stopped", result.message
    assert result.baseline.exit_code == 0 and result.baseline.passed == 2
    assert result.baseline.coverage is None
    assert f"did not report valid coverage for '{MODULE}'" in result.message
    assert not deps.llm.calls


@pytest.mark.parametrize("reported_file", [MODULE, "other/pricing.py"])
def test_distinguishes_measured_zero_coverage_from_missing_module(tmp_path, reported_file):
    path = tmp_path / "coverage.json"
    zero = ModuleCoverage(0, 4, 0, 2)
    summary = {
        "covered_lines": 0,
        "num_statements": 4,
        "covered_branches": 0,
        "num_branches": 2,
    }
    path.write_text(json.dumps({"files": {reported_file: {"summary": summary}}}), encoding="utf-8")

    expected = zero if reported_file == MODULE else None
    assert _read_module_coverage(path, MODULE, tmp_path) == expected


def test_coverage_arguments_for_docker_stay_inside_sandbox(tmp_path):
    cmd, _, _ = DockerContainerProvider("harness-pytest:local").build_command(
        tmp_path, tmp_path / "tmp", [NODE], {}, coverage_module=MODULE
    )
    assert ["--network", "none"] == cmd[cmd.index("--network") : cmd.index("--network") + 2]
    assert "--cov=src" in cmd and "--cov-branch" in cmd
    assert "--cov-report=json:/sandbox_tmp/coverage.json" in cmd
    assert "COVERAGE_FILE=/sandbox_tmp/coverage.data" in cmd
    assert cmd[-1] == NODE


def test_patch_files_normalizes_miscounted_hunk_header(repo, tmp_path):
    from harness.sandbox import Workspace
    from harness.workflows.unit_test_generation import _patch_files

    ws = Workspace(repo, "uc7-norm", tmp_path / "ws")
    miscounted_patch = (
        "--- /dev/null\n"
        "+++ b/tests/test_calc.py\n"
        "@@ -0,0 +1,2 @@\n"
        "+from src.calc import divide\n"
        "+\n"
        "+def test_divide():\n"
        "+    assert divide(4, 2) == 2\n"
    )
    assert _patch_files(ws, miscounted_patch, {}) == ["tests/test_calc.py"]
