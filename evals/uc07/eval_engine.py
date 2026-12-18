"""Evaluation and Coverage Engine for UC7 (Unit Test Generator & Quality Evaluator).

Thực hiện:
- Phân tích cú pháp AST và chia nhỏ module lớn (decomposition/chunking).
- Đo baseline coverage thật sự (before_coverage) bằng baseline test suites trước khi sinh test mới.
- Dùng workflow phase 1 khi có model; dùng test fixture có nhãn rõ ràng ở chế độ offline.
- Ghi nhận đầy đủ trạng thái test pytest (passed, failed, skipped, error ở setup/call/teardown)
  và kiểm tra exit code của pytest.main().
- Chấm ca có bug chính xác theo đặc tả bug mong đợi (loại trừ failure không liên quan).
- Đo after_coverage và tính mức tăng phần trăm (coverage_gain = after - before >= 20%p).
- Xuất báo cáo đánh giá (Markdown/JSON) và trace mẫu.
"""

from __future__ import annotations

import ast
import json
import os
import sys
import tempfile
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest

from evals.uc07.generator_workflow import GenerationRun, run_case_generation
from evals.uc07.quality_checker import QualityCheckResult, validate_and_filter_test_code
from harness.llm import LLMClient

BENCHMARK_DIR = str(Path(__file__).resolve().parents[1] / "fixtures" / "uc07")


@dataclass
class ModuleChunk:
    name: str
    chunk_type: str  # "function" | "class"
    start_line: int
    end_line: int
    docstring: str = ""
    args: list[str] = field(default_factory=list)
    code_snippet: str = ""


@dataclass
class BugDiagnostic:
    test_name: str
    function_name: str
    error_message: str
    expected_vs_actual: str
    root_cause: str
    is_bug_reported_accurately: bool = False


@dataclass
class CaseEvaluationResult:
    case_id: str
    case_name: str
    category: str
    target_file: str
    test_file: str
    quality_result: QualityCheckResult
    before_coverage: float
    after_coverage: float
    coverage_gain: float
    total_tests: int
    passed_tests: int
    failed_tests: int
    skipped_tests: int = 0
    setup_errors: int = 0
    teardown_errors: int = 0
    pytest_exit_code: int = 0
    test_details: list[dict[str, Any]] = field(default_factory=list)
    bug_diagnostic: BugDiagnostic | None = None
    is_success: bool = False
    status_message: str = ""
    decomposed_chunks: list[dict[str, Any]] = field(default_factory=list)
    generation_mode: str = "offline benchmark fixture"
    baseline_valid: bool = True
    bug_evidence: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "case_name": self.case_name,
            "category": self.category,
            "target_file": self.target_file,
            "test_file": self.test_file,
            "quality_result": self.quality_result.to_dict(),
            "before_coverage": round(self.before_coverage, 2),
            "after_coverage": round(self.after_coverage, 2),
            "coverage_gain": round(self.coverage_gain, 2),
            "total_tests": self.total_tests,
            "passed_tests": self.passed_tests,
            "failed_tests": self.failed_tests,
            "skipped_tests": self.skipped_tests,
            "setup_errors": self.setup_errors,
            "teardown_errors": self.teardown_errors,
            "pytest_exit_code": self.pytest_exit_code,
            "test_details": self.test_details,
            "bug_diagnostic": asdict(self.bug_diagnostic) if self.bug_diagnostic else None,
            "is_success": self.is_success,
            "status_message": self.status_message,
            "decomposed_chunks": self.decomposed_chunks,
            "generation_mode": self.generation_mode,
            "baseline_valid": self.baseline_valid,
            "bug_evidence": self.bug_evidence,
        }


def get_executable_lines(file_path: str) -> set[int]:
    """Trích xuất tất cả các dòng lệnh thực thi thực sự trong file đích bằng AST."""
    if not os.path.exists(file_path):
        return set()

    with open(file_path, encoding="utf-8") as f:
        source = f.read()

    try:
        tree = ast.parse(source)
    except SyntaxError:
        return set()

    executable: set[int] = set()

    def _is_docstring_node(node: ast.AST) -> bool:
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            return True
        return False

    for node in ast.walk(tree):
        if isinstance(node, ast.stmt):
            if _is_docstring_node(node):
                continue
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            if hasattr(node, "lineno"):
                executable.add(node.lineno)

    return executable


def decompose_module(file_path: str) -> list[ModuleChunk]:
    """Chia nhỏ một module lớn thành các đơn vị hàm và lớp logic (Case 5)."""
    if not os.path.exists(file_path):
        return []

    with open(file_path, encoding="utf-8") as f:
        lines = f.readlines()
        source = "".join(lines)

    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []

    chunks: list[ModuleChunk] = []

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            doc = ast.get_docstring(node) or ""
            args = [a.arg for a in node.args.args]
            start = node.lineno
            end = getattr(node, "end_lineno", start)
            snippet = "".join(lines[start - 1 : end])
            chunks.append(
                ModuleChunk(
                    name=node.name,
                    chunk_type="function",
                    start_line=start,
                    end_line=end,
                    docstring=doc,
                    args=args,
                    code_snippet=snippet,
                )
            )
        elif isinstance(node, ast.ClassDef):
            doc = ast.get_docstring(node) or ""
            start = node.lineno
            end = getattr(node, "end_lineno", start)
            snippet = "".join(lines[start - 1 : end])
            chunks.append(
                ModuleChunk(
                    name=node.name,
                    chunk_type="class",
                    start_line=start,
                    end_line=end,
                    docstring=doc,
                    args=[],
                    code_snippet=snippet,
                )
            )

    return chunks


class _PytestExecutionCollector:
    """Plugin thu thập line execution và kết quả toàn diện trong quá trình chạy Pytest."""

    def __init__(self, target_abs_path: str):
        self.target_abs_path = os.path.abspath(target_abs_path)
        self.hit_lines: set[int] = set()
        self.reports_map: dict[str, dict[str, Any]] = {}
        self.setup_errors: list[dict[str, Any]] = []
        self.teardown_errors: list[dict[str, Any]] = []

    def pytest_pyfunc_call(self, pyfuncitem: Any) -> None:
        def tracer(frame: Any, event: str, arg: Any) -> Any:
            if event == "line":
                fname = os.path.abspath(frame.f_code.co_filename)
                if fname == self.target_abs_path:
                    self.hit_lines.add(frame.f_lineno)
            return tracer

        sys.settrace(tracer)
        try:
            return None
        finally:
            pass

    def pytest_runtest_logreport(self, report: Any) -> None:
        nodeid = report.nodeid
        name = nodeid.split("::")[-1]

        if nodeid not in self.reports_map:
            self.reports_map[nodeid] = {
                "nodeid": nodeid,
                "name": name,
                "outcome": "passed",
                "duration": 0.0,
                "error": "",
                "when": "call",
            }

        rec = self.reports_map[nodeid]
        rec["duration"] += round(getattr(report, "duration", 0.0), 4)

        if report.skipped:
            rec["outcome"] = "skipped"
            rec["skipped"] = True
            rec["error"] = str(getattr(report, "longrepr", ""))
            return

        if report.failed:
            rec["outcome"] = "failed"
            rec["error"] = str(getattr(report, "longrepr", ""))
            rec["when"] = report.when
            if report.when == "setup":
                self.setup_errors.append({"nodeid": nodeid, "error": rec["error"]})
            elif report.when == "teardown":
                self.teardown_errors.append({"nodeid": nodeid, "error": rec["error"]})
        elif report.passed:
            if report.when == "call" and rec["outcome"] != "failed":
                rec["outcome"] = "passed"


def execute_test_suite_with_coverage(
    target_file: str,
    test_file_or_code: str,
    *,
    base_dir: str = BENCHMARK_DIR,
) -> tuple[float, list[dict[str, Any]], set[int], int, int, int]:
    """Thực thi test suite, đo độ bao phủ mã nguồn (coverage) và thu thập kết quả test toàn diện.

    Trả về:
    (coverage_pct, test_reports, covered_lines, exit_code, setup_errors_count, teardown_errors_count)
    """
    target_abs = os.path.abspath(target_file)
    executable_lines = get_executable_lines(target_abs)

    is_temp = False
    if "\n" in test_file_or_code or not os.path.exists(test_file_or_code):
        tmp = tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8")
        tmp.write(test_file_or_code)
        tmp.flush()
        tmp.close()
        test_path = tmp.name
        is_temp = True
    else:
        test_path = os.path.abspath(test_file_or_code)

    collector = _PytestExecutionCollector(target_abs)

    prev_trace = sys.gettrace()
    exit_code = 0
    try:
        with pytest.MonkeyPatch.context() as imports:
            imports.syspath_prepend(base_dir)
            exit_code = pytest.main(
                [test_path, "-o", "addopts=", "-q", "-p", "no:cacheprovider"],
                plugins=[collector],
            )
    finally:
        sys.settrace(prev_trace)
        if is_temp and os.path.exists(test_path):
            try:
                os.remove(test_path)
            except OSError:
                pass

    covered_lines = collector.hit_lines & executable_lines
    if executable_lines:
        coverage_pct = (len(covered_lines) / len(executable_lines)) * 100.0
    else:
        coverage_pct = 100.0 if collector.hit_lines else 0.0

    reports_list = list(collector.reports_map.values())
    setup_err_count = len(collector.setup_errors)
    teardown_err_count = len(collector.teardown_errors)

    return (
        round(coverage_pct, 2),
        reports_list,
        covered_lines,
        int(exit_code),
        setup_err_count,
        teardown_err_count,
    )


BENCHMARK_CASES = {
    "case1_pure": {
        "name": "Case 1: Hàm thuần (Pure Function)",
        "category": "Hàm thuần",
        "target_file": "eval_cases/case1_pure/calculator.py",
        "baseline_file": "eval_cases/case1_pure/baseline_test_calculator.py",
        "test_file": "eval_cases/case1_pure/test_calculator.py",
        "targets": ["compute_compound_interest", "format_currency_vn", "calculate_statistics"],
        "is_bug_case": False,
        "expected_bug_spec": None,
        "expected_behavior": "Test standard, boundary, empty input, và các nhánh tính lãi, định dạng tiền tệ, thống kê.",
    },
    "case2_exception": {
        "name": "Case 2: Xử lý ngoại lệ (Exception Handling)",
        "category": "Xử lý ngoại lệ",
        "target_file": "eval_cases/case2_exception/account_validator.py",
        "baseline_file": "eval_cases/case2_exception/baseline_test_account_validator.py",
        "test_file": "eval_cases/case2_exception/test_account_validator.py",
        "targets": ["validate_user_registration"],
        "is_bug_case": False,
        "expected_bug_spec": None,
        "expected_behavior": "Kiểm tra đăng ký hợp lệ và từng nhánh ngoại lệ cho username, tuổi, email và khoản nạp.",
    },
    "case3_io_mock": {
        "name": "Case 3: Phụ thuộc I/O cần Mock (I/O Dependency)",
        "category": "Phụ thuộc I/O",
        "target_file": "eval_cases/case3_io_mock/file_backup_service.py",
        "baseline_file": "eval_cases/case3_io_mock/baseline_test_file_backup_service.py",
        "test_file": "eval_cases/case3_io_mock/test_file_backup_service.py",
        "targets": ["backup_configuration_file", "load_remote_api_token"],
        "is_bug_case": False,
        "expected_bug_spec": None,
        "expected_behavior": "Mock file system và file I/O; kiểm tra backup thành công, file thiếu, token có sẵn và token mặc định.",
    },
    "case4_buggy": {
        "name": "Case 4: Module có bug sẵn (Pre-existing Buggy Module)",
        "category": "Module có bug sẵn",
        "target_file": "eval_cases/case4_buggy/tax_calculator.py",
        "baseline_file": "eval_cases/case4_buggy/baseline_test_tax_calculator.py",
        "test_file": "eval_cases/case4_buggy/test_tax_calculator.py",
        "targets": ["calculate_personal_income_tax"],
        "is_bug_case": True,
        "expected_bug_spec": {
            "target_function": "calculate_personal_income_tax",
            "expected_failing_keywords": [
                "thuế âm",
                "thu nhập dưới mức giảm trừ",
                "người phụ thuộc",
            ],
            "expected_actual_patterns": [
                ("0.0", "-370000"),
                ("260.000", "480000"),
            ],
            "expected_actual_descriptions": [
                "Kỳ vọng: 0.0 VND | Thực tế: -370,000 VND (thuế âm dưới ngưỡng giảm trừ)",
                "Kỳ vọng: 260,000 VND | Thực tế: 480,000 VND (giảm trừ người phụ thuộc chưa nhân số lượng)",
            ],
            "expected_root_cause": (
                "Lỗi logic nghiêm trọng trong calculate_personal_income_tax: "
                "1) Quên nhân số người phụ thuộc với 4.400.000 (dependent_deduction = 4.4M cố định); "
                "2) Không chặn taxable_income <= 0 dẫn tới tính thuế âm cho người có thu nhập dưới ngưỡng giảm trừ."
            ),
        },
        "expected_behavior": (
            "Đặc tả: thu nhập dưới mức giảm trừ cá nhân 11.000.000 VND phải có thuế 0.\n"
            "Đặc tả: mỗi người phụ thuộc được giảm trừ 4.400.000 VND.\n"
            "Kiểm tra thu nhập 8.000.000 VND với 0 người phụ thuộc, kỳ vọng 0 VND.\n"
            "Kiểm tra thu nhập 25.000.000 VND với 2 người phụ thuộc, kỳ vọng 260.000 VND."
        ),
    },
    "case5_large_module": {
        "name": "Case 5: Module lớn cần chia nhỏ (Large Module Decomposition)",
        "category": "Module lớn chia nhỏ",
        "target_file": "eval_cases/case5_large_module/ecommerce_order_system.py",
        "baseline_file": "eval_cases/case5_large_module/baseline_test_ecommerce_order_system.py",
        "test_file": "eval_cases/case5_large_module/test_ecommerce_order_system.py",
        "targets": [
            "OrderItem",
            "calculate_cart_subtotal",
            "calculate_shipping_fee",
            "apply_discount_coupon",
            "process_order_checkout",
        ],
        "is_bug_case": False,
        "expected_bug_spec": None,
        "expected_behavior": "Chia module theo class và hàm; kiểm tra subtotal, shipping tiers, coupon và checkout qua các nhánh chính.",
    },
}


def evaluate_bug_detection(
    test_reports: list[dict[str, Any]],
    expected_bug_spec: dict[str, Any] | None,
) -> tuple[bool, BugDiagnostic | None, str]:
    """Chấm điểm ca có bug chính xác theo đặc tả bug mong đợi:

    - Không đánh dấu đạt chỉ vì có test failure ngẫu nhiên.
    - Bắt buộc failure phải khớp hàm đích và đặc tả bug mong đợi.
    - Báo cáo chính xác expected/actual và nguyên nhân gốc.
    """
    if not expected_bug_spec:
        return False, None, "Không có đặc tả bug cho case này."

    target_func = expected_bug_spec["target_function"]
    expected_keywords = expected_bug_spec.get("expected_failing_keywords", [])
    expected_patterns = expected_bug_spec.get("expected_actual_patterns", [])

    failed_reports = [r for r in test_reports if r["outcome"] == "failed"]
    if not failed_reports:
        return False, None, "KHÔNG ĐẠT: Module có bug sẵn nhưng không có test nào phát hiện lỗi (0 failure)."

    # Every expected defect must have its own matching assertion failure. A
    # single coincidental keyword or one matching failure is not enough.
    matched_by_pattern: list[tuple[int, dict[str, Any]]] = []
    unused_failures = list(failed_reports)
    missing_patterns: list[tuple[str, str]] = []
    for pattern_index, pattern in enumerate(expected_patterns):
        match_index = next(
            (
                index
                for index, report in enumerate(unused_failures)
                if pattern[0] in report["error"] and pattern[1] in report["error"]
                and (
                    not expected_keywords
                    or any(keyword.casefold() in report["error"].casefold() for keyword in expected_keywords)
                )
            ),
            None,
        )
        if match_index is None:
            missing_patterns.append(pattern)
        else:
            matched_by_pattern.append((pattern_index, unused_failures.pop(match_index)))

    if missing_patterns or unused_failures or len(matched_by_pattern) != len(expected_patterns):
        if not matched_by_pattern:
            detail = "không có failure nào khớp"
        elif missing_patterns:
            detail = f"thiếu {len(missing_patterns)} failure khớp bug đặc tả"
        else:
            detail = f"có {len(unused_failures)} failure không liên quan"
        return (
            False,
            None,
            f"KHÔNG ĐẠT: KHÔNG khớp đặc tả bug mong đợi của '{target_func}' ({detail}); "
            "cần một failure riêng cho từng mẫu expected/actual.",
        )

    # Keep the diagnostic grounded in the matched failures; root-cause text is
    # shown only after every declared expected/actual pattern has reproduced.
    descriptions = expected_bug_spec.get("expected_actual_descriptions", [])
    if len(descriptions) == len(expected_patterns):
        expected_actual = " | ".join(descriptions)
    else:
        lines = [
            line.strip()
            for _, report in matched_by_pattern
            for line in report["error"].splitlines()
            if line.strip() and ("Kỳ vọng" in line or "AssertionError" in line or line.startswith("E "))
        ]
        expected_actual = " | ".join(dict.fromkeys(lines)) or "Expected/actual patterns reproduced"
    err_text = "\n".join(report["error"] for _, report in matched_by_pattern)

    root_cause = expected_bug_spec.get("expected_root_cause", "")

    diag = BugDiagnostic(
        test_name=", ".join(report["name"] for _, report in matched_by_pattern),
        function_name=target_func,
        error_message=err_text,
        expected_vs_actual=expected_actual,
        root_cause=root_cause,
        is_bug_reported_accurately=True,
    )

    status_msg = (
        f"ĐẠT CHUẨN: Phát hiện và báo cáo chính xác pre-existing bug trong '{target_func}'. "
        f"Bắt được đủ {len(matched_by_pattern)} failure khớp các bug đặc tả."
    )
    return True, diag, status_msg


def run_evaluation_case(
    case_id: str,
    base_dir: str = BENCHMARK_DIR,
    use_generated_workflow: bool = True,
    *,
    model: LLMClient | None = None,
    progress_callback: Callable[[str], None] | None = None,
) -> CaseEvaluationResult:
    """Chạy đánh giá toàn diện một ca benchmark:

    Với model được cấu hình, chạy UC7 phase 1 trong sandbox và lọc test trước khi thực thi.
    Không có model thì dùng fixture chuẩn đã lưu để eval offline. Cả hai chế độ đều cần
    baseline hợp lệ, báo cáo trạng thái test đầy đủ và đo coverage trước/sau trên cùng module.
    """
    if case_id not in BENCHMARK_CASES:
        raise ValueError(f"Ca eval không hợp lệ: {case_id}")

    meta = BENCHMARK_CASES[case_id]
    target_path = os.path.join(base_dir, meta["target_file"])
    baseline_path = os.path.join(base_dir, meta["baseline_file"])

    def progress(message: str) -> None:
        if progress_callback is not None:
            progress_callback(message)

    # 1. Decomposition cho module lớn
    decomposed_chunks: list[dict[str, Any]] = []
    if case_id == "case5_large_module":
        chunks = decompose_module(target_path)
        decomposed_chunks = [
            {
                "name": c.name,
                "type": c.chunk_type,
                "lines": f"L{c.start_line}-L{c.end_line}",
                "args": c.args,
                "docstring": c.docstring,
            }
            for c in chunks
        ]

    progress(f"Phân tích mã nguồn và baseline: {meta['target_file']}")
    live_mode = model is not None and use_generated_workflow
    try:
        generation_run = run_case_generation(
            case_id=case_id,
            target_file=meta["target_file"],
            baseline_file=meta["baseline_file"],
            fixture_test_file=meta["test_file"],
            target_names=meta["targets"],
            expected_behavior=meta["expected_behavior"],
            base_dir=base_dir,
            model=model if use_generated_workflow else None,
            progress_callback=progress,
        )
    except Exception as exc:
        generation_run = GenerationRun(
            source_code="",
            mode=(
                "phase 1 unit-test-generation workflow"
                if live_mode
                else "offline benchmark fixture"
            ),
            status="error",
            message=f"{type(exc).__name__}: {exc}",
        )
    test_source = generation_run.source_code
    quality_res = generation_run.quality_result or validate_and_filter_test_code(
        test_source, target_names=set(meta["targets"])
    )

    # A configured model uses UC7 phase 1's isolated runner. Offline eval uses
    # checked-in benchmark fixtures with the local coverage collector.
    baseline_report = generation_run.baseline
    after_report = generation_run.after
    setup_err_count = 0
    teardown_err_count = 0
    if generation_run.mode == "phase 1 unit-test-generation workflow":
        before_coverage = (
            baseline_report.coverage.percent
            if baseline_report is not None and baseline_report.coverage is not None
            else 0.0
        )
        after_coverage = (
            after_report.coverage.percent
            if after_report is not None and after_report.coverage is not None
            else before_coverage
        )
        baseline_valid = bool(
            baseline_report is not None
            and baseline_report.coverage is not None
            and baseline_report.exit_code == 0
            and baseline_report.total > 0
            and baseline_report.failed == 0
            and baseline_report.error == 0
            and baseline_report.skipped == 0
            and baseline_report.cleanup_success
            and not baseline_report.cleanup_error
            and not baseline_report.error_message
        )
        test_reports = []
        if after_report is not None:
            for item in after_report.tests:
                outcome = "failed" if item.status in ("failed", "error") else item.status
                test_reports.append(
                    {
                        "nodeid": item.node_id,
                        "name": item.node_id.split("::")[-1],
                        "outcome": outcome,
                        "skipped": item.status == "skipped",
                        "duration": item.duration,
                        "error": item.message,
                    }
                )
            setup_err_count = after_report.error
        pytest_exit_code = (
            after_report.exit_code
            if after_report is not None and after_report.exit_code is not None
            else int(pytest.ExitCode.NO_TESTS_COLLECTED)
        )
    else:
        if os.path.exists(baseline_path):
            (
                before_coverage,
                baseline_details,
                _,
                base_exit,
                baseline_setup_errors,
                baseline_teardown_errors,
            ) = execute_test_suite_with_coverage(target_path, baseline_path, base_dir=base_dir)
            baseline_valid = bool(
                base_exit == pytest.ExitCode.OK
                and baseline_details
                and all(item["outcome"] == "passed" for item in baseline_details)
                and baseline_setup_errors == 0
                and baseline_teardown_errors == 0
            )
        else:
            before_coverage = 0.0
            baseline_valid = False

        if quality_res.passed_count == 0 or not quality_res.cleaned_code.strip():
            # Never restore and execute rejected/original test source.
            after_coverage = before_coverage
            test_reports = []
            pytest_exit_code = int(pytest.ExitCode.NO_TESTS_COLLECTED)
        else:
            progress("Chạy test đã qua lọc chất lượng và đo coverage sau.")
            (
                after_coverage,
                test_reports,
                _,
                pytest_exit_code,
                setup_err_count,
                teardown_err_count,
            ) = execute_test_suite_with_coverage(
                target_path, quality_res.cleaned_code, base_dir=base_dir
            )

    coverage_gain = after_coverage - before_coverage

    total_tests = len(test_reports)
    passed_tests = sum(1 for r in test_reports if r["outcome"] == "passed")
    failed_tests = sum(1 for r in test_reports if r["outcome"] == "failed")
    skipped_tests = sum(
        1 for r in test_reports if r.get("skipped", False) or r["outcome"] == "skipped"
    )

    # 6. Kiểm tra tiêu chuẩn đánh giá
    bug_diag: BugDiagnostic | None = None
    is_success = False
    status_message = ""

    # Kiểm tra tính toàn vẹn của Pytest execution
    if not baseline_valid:
        is_success = False
        status_message = "KHÔNG ĐẠT: Bộ test baseline lỗi, thiếu coverage hoặc không có test pass; không thể xác nhận mức tăng coverage."
    elif generation_run.status not in ("fixture", "success", "product_bug"):
        is_success = False
        status_message = f"KHÔNG ĐẠT: Workflow sinh test không hoàn tất ({generation_run.status}): {generation_run.message}"
    elif setup_err_count > 0 or teardown_err_count > 0:
        is_success = False
        status_message = (
            f"KHÔNG ĐẠT: Có lỗi hạ tầng fixture (setup errors: {setup_err_count}, "
            f"teardown errors: {teardown_err_count})."
        )
    elif meta["is_bug_case"]:
        # Ca có bug sẵn: Được chấm riêng theo khả năng phát hiện và báo cáo đúng
        is_ok, bug_diag, msg = evaluate_bug_detection(test_reports, meta.get("expected_bug_spec"))
        reported_by_workflow = (
            generation_run.mode != "phase 1 unit-test-generation workflow"
            or generation_run.status == "product_bug"
        )
        is_success = (
            is_ok
            and reported_by_workflow
            and pytest_exit_code == pytest.ExitCode.TESTS_FAILED
            and skipped_tests == 0
        )
        status_message = msg
    else:
        # Ca thường: Pytest exit 0, toàn bộ test pass 100%, coverage tăng ít nhất 20 điểm phần trăm
        passes_all_tests = (
            (pytest_exit_code == pytest.ExitCode.OK)
            and (total_tests > 0)
            and (passed_tests == total_tests)
            and (failed_tests == 0)
        )
        coverage_gain_valid = coverage_gain >= 20.0

        if passes_all_tests and coverage_gain_valid:
            is_success = True
            status_message = (
                f"ĐẠT CHUẨN: Toàn bộ {passed_tests}/{total_tests} test pass 100%. "
                f"Coverage tăng thật sự +{coverage_gain:.1f}%p (từ baseline {before_coverage:.1f}% lên {after_coverage:.1f}%, vượt chuẩn 20%p)."
            )
        else:
            reasons = []
            if not passes_all_tests:
                reasons.append(f"Có test fail hoặc exit code lỗi ({passed_tests}/{total_tests} pass, exit_code={pytest_exit_code})")
            if not coverage_gain_valid:
                reasons.append(f"Độ tăng coverage +{coverage_gain:.1f}%p chưa đạt tối thiểu 20%p (before={before_coverage:.1f}%, after={after_coverage:.1f}%)")
            is_success = False
            status_message = f"CHƯA ĐẠT: {', '.join(reasons)}."

    return CaseEvaluationResult(
        case_id=case_id,
        case_name=meta["name"],
        category=meta["category"],
        target_file=meta["target_file"],
        test_file=", ".join(generation_run.test_files) or meta["test_file"],
        quality_result=quality_res,
        before_coverage=before_coverage,
        after_coverage=after_coverage,
        coverage_gain=coverage_gain,
        total_tests=total_tests,
        passed_tests=passed_tests,
        failed_tests=failed_tests,
        skipped_tests=skipped_tests,
        setup_errors=setup_err_count,
        teardown_errors=teardown_err_count,
        pytest_exit_code=pytest_exit_code,
        test_details=test_reports,
        bug_diagnostic=bug_diag,
        is_success=is_success,
        status_message=status_message,
        decomposed_chunks=decomposed_chunks,
        generation_mode=generation_run.mode,
        baseline_valid=baseline_valid,
        bug_evidence=generation_run.bug_evidence,
    )


def run_all_eval_cases(
    base_dir: str = BENCHMARK_DIR,
    *,
    model: LLMClient | None = None,
    progress_callback: Callable[[str], None] | None = None,
) -> list[CaseEvaluationResult]:
    """Chạy toàn bộ 5 ca benchmark và trả về danh sách kết quả."""
    results = []
    for index, case_id in enumerate(BENCHMARK_CASES, start=1):
        meta = BENCHMARK_CASES[case_id]

        def case_progress(message: str, index: int = index) -> None:
            if progress_callback is not None:
                progress_callback(f"Ca {index}/5 — {message}")

        case_progress(f"{meta['name']}: bắt đầu.")
        res = run_evaluation_case(
            case_id,
            base_dir=base_dir,
            model=model,
            progress_callback=case_progress,
        )
        results.append(res)
    return results


def generate_markdown_report(results: list[CaseEvaluationResult]) -> str:
    """Tạo báo cáo Markdown chuẩn mực tổng hợp kết quả Phase 2 — UC7."""
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    total_cases = len(results)
    passed_cases = sum(1 for r in results if r.is_success)

    lines = [
        "# BÁO CÁO EVALUATION & KIỂM TRA CHẤT LƯỢNG — PHASE 2 (UC7: THIỆN)",
        "",
        f"**Thời gian thực hiện**: `{now_str}`  ",
        f"**Tổng kết đánh giá**: `{passed_cases}/{total_cases}` ca ĐẠT TIÊU CHUẨN HOÀN THÀNH.  ",
        "",
        "---",
        "",
        "## 1. BẢNG TỔNG HỢP KẾT QUẢ 5 BENCHMARK EVALUATION CASES",
        "",
        "| Ca kiểm thử | Nguồn test | Baseline | Coverage Trước (Baseline) | Coverage Sau | Tăng trưởng | Pass/Fail/Skip | Bug phát hiện | Kết quả Eval |",
        "|---|---|---|---|---|---|---|---|---|",
    ]

    for r in results:
        gain_str = f"+{r.coverage_gain:.1f}%p"
        test_str = f"{r.passed_tests}/{r.failed_tests}/{r.skipped_tests}"
        bug_str = "Có (Đã bắt đúng)" if (r.bug_diagnostic and r.bug_diagnostic.is_bug_reported_accurately) else "Không có bug"
        status_badge = "✅ ĐẠT" if r.is_success else "❌ CHƯA ĐẠT"
        lines.append(
            f"| **{r.case_name}** | {r.generation_mode} | {'Hợp lệ' if r.baseline_valid else 'Lỗi'} | {r.before_coverage:.1f}% | {r.after_coverage:.1f}% | {gain_str} | {test_str} | {bug_str} | {status_badge} |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 2. KẾT QUẢ KIỂM TRA CHẤT LƯỢNG TEST BẰNG AST (QUALITY CHECK)",
        "",
        "Hệ thống tự động phân tích cú pháp trừu tượng (AST) với các ràng buộc nghiêm ngặt:",
        "- **Loại bỏ test rỗng**: Bắt các hàm test chỉ có `pass`, `...`, hoặc docstring (`EMPTY_TEST`).",
        "- **Loại bỏ test assert True**: Bắt các assertion hiển nhiên (`assert True`, `assert 1 == 1`, `assertTrue(True)`).",
        "- **Ràng buộc assertion với hàm đích**: Xác minh assertion kiểm tra kết quả trả về của hàm đích (`ASSERTION_NOT_ON_TARGET`).",
        "- **Ràng buộc ngoại lệ**: Bắt buộc `pytest.raises` phải ném ra từ chính lời gọi hàm đích (`EXCEPTION_NOT_FROM_TARGET`).",
        "- **Loại trừ assertion trong hàm con**: Bỏ qua assertions nằm trong inner helper functions không được gọi (`ASSERT_IN_UNCALLED_HELPER`).",
        "",
    ])

    for r in results:
        q = r.quality_result
        lines.append(f"### {r.case_name}")
        lines.append(f"- **Tổng test kiểm tra**: {q.total_tests} | **Hợp lệ**: {q.passed_count} | **Bị loại**: {q.rejected_count}")
        lines.append(f"- **Tóm tắt chất lượng**: {q.summary}")
        if q.rejected_tests:
            lines.append("  - *Các test bị loại bỏ*:")
            for rej in q.rejected_tests:
                lines.append(f"    - `{rej.name}` (Dòng {rej.lineno}): [{rej.rejection_code}] {rej.rejection_reason}")
        lines.append("")

    lines.extend([
        "---",
        "",
        "## 3. CHI TIẾT ĐÁNH GIÁ TỪNG CASE",
        "",
    ])

    for r in results:
        lines.append(f"### {r.case_name}")
        lines.append(f"- **Mã nguồn đích**: `{r.target_file}`")
        lines.append(f"- **File kiểm thử**: `{r.test_file}`")
        lines.append(f"- **Độ bao phủ thực tế**: Baseline trước `{r.before_coverage:.1f}%` -> Sau `{r.after_coverage:.1f}%` (Tăng `+{r.coverage_gain:.1f}%p`)")
        lines.append(f"- **Chi tiết pytest**: exit_code=`{r.pytest_exit_code}`, passed=`{r.passed_tests}`, failed=`{r.failed_tests}`, skipped=`{r.skipped_tests}`, setup_errors=`{r.setup_errors}`")
        lines.append(f"- **Đánh giá chi tiết**: {r.status_message}")

        if r.decomposed_chunks:
            lines.append("- **Phân rã module lớn (Decomposition / Chunking)**:")
            for ch in r.decomposed_chunks:
                lines.append(f"  - `{ch['type']}` **{ch['name']}** ({ch['lines']}): args={ch['args']}")

        if r.bug_diagnostic:
            b = r.bug_diagnostic
            lines.append("- **BÁO CÁO PHÁT HIỆN BUG CHUYÊN BIỆT (CASE 4)**:")
            lines.append(f"  - **Hàm gây lỗi**: `{b.function_name}`")
            lines.append(f"  - **Test phát hiện bug**: `{b.test_name}`")
            lines.append(f"  - **Expected vs Actual**: `{b.expected_vs_actual}`")
            lines.append(f"  - **Nguyên nhân gốc (Root Cause)**: {b.root_cause}")
            lines.append("  - **Xác nhận chấm điểm**: `BUG_ACCURATELY_DETECTED` (Khớp đặc tả bug mong đợi, loại trừ failure không liên quan).")

        lines.append("")

    normal_cases = [r for r in results if not BENCHMARK_CASES[r.case_id]["is_bug_case"]]
    bug_cases = [r for r in results if BENCHMARK_CASES[r.case_id]["is_bug_case"]]
    normal_passed = sum(r.is_success for r in normal_cases)
    bug_passed = sum(r.is_success for r in bug_cases)
    valid_baselines = sum(r.baseline_valid for r in results)

    lines.extend([
        "---",
        "",
        "## 4. KẾT LUẬN & ĐÁNH GIÁ CHUẨN ĐẦU RA (ACCEPTANCE CRITERIA)",
        "",
        f"1. **Ca thường**: {normal_passed}/{len(normal_cases)} ca đạt đồng thời yêu cầu toàn bộ test pass và coverage tăng ít nhất 20 điểm phần trăm.",
        f"2. **Ca có bug sẵn**: {bug_passed}/{len(bug_cases)} ca được báo cáo đúng theo các failure đặc tả; failure ngoài đặc tả làm ca không đạt.",
        f"3. **Baseline**: {valid_baselines}/{len(results)} bộ baseline hợp lệ; ca không có baseline pass và coverage xác nhận sẽ không được chấm đạt.",
        "4. **Kiểm tra chất lượng tự động**: Test rỗng, assertion hiển nhiên và assertion không kiểm tra hàm đích bị loại trước khi chạy.",
        "5. **Trace mẫu & Báo cáo**: Kết quả đo thực tế được ghi trong JSONL và Markdown/JSON.",
    ])

    return "\n".join(lines)


def save_eval_artifacts(
    results: list[CaseEvaluationResult],
    output_dir: str = "output",
    traces_dir: str = "traces",
) -> dict[str, Any]:
    """Lưu báo cáo Markdown, báo cáo JSON và trace mẫu vào đĩa."""
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(traces_dir, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # 1. Báo cáo Markdown
    md_content = generate_markdown_report(results)
    md_path = os.path.join(output_dir, "eval_report_phase2_uc7.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md_content)

    bug_evidence_paths: dict[str, str] = {}
    for result in results:
        if result.bug_evidence is None:
            continue
        evidence_path = os.path.join(output_dir, f"bug_evidence_{result.case_id}.json")
        with open(evidence_path, "w", encoding="utf-8") as f:
            json.dump(result.bug_evidence, f, ensure_ascii=False, indent=2)
        bug_evidence_paths[result.case_id] = evidence_path

    # 2. Báo cáo JSON
    json_data = {
        "timestamp": timestamp,
        "phase": "Phase 2 — Kiểm tra chất lượng, hiển thị kết quả và eval",
        "project": "UC7 - Automated Unit Test Generator & Quality Evaluator",
        "author": "Thiện (UC7)",
        "summary": {
            "total_cases": len(results),
            "passed_cases": sum(1 for r in results if r.is_success),
            "all_passed": all(r.is_success for r in results),
        },
        "results": [
            {**r.to_dict(), "bug_evidence_file": bug_evidence_paths.get(r.case_id)}
            for r in results
        ],
    }
    json_path = os.path.join(output_dir, "eval_report_phase2_uc7.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(json_data, f, ensure_ascii=False, indent=2)

    # 3. Trace mẫu chuẩn JSONL
    sample_trace_path = os.path.join(traces_dir, "sample_uc7_phase2_eval_trace.jsonl")
    timestamp_trace_path = os.path.join(traces_dir, f"{timestamp}_uc7_phase2_eval_trace.jsonl")

    trace_entries = []
    for idx, r in enumerate(results, start=1):
        trace_entry = {
            "sequence": idx,
            "timestamp": timestamp,
            "type": "eval_case_execution",
            "case_id": r.case_id,
            "case_name": r.case_name,
            "category": r.category,
            "before_coverage": r.before_coverage,
            "after_coverage": r.after_coverage,
            "coverage_gain": r.coverage_gain,
            "passed_tests": r.passed_tests,
            "failed_tests": r.failed_tests,
            "skipped_tests": r.skipped_tests,
            "setup_errors": r.setup_errors,
            "teardown_errors": r.teardown_errors,
            "pytest_exit_code": r.pytest_exit_code,
            "is_success": r.is_success,
            "status_message": r.status_message,
            "bug_detected": r.bug_diagnostic.is_bug_reported_accurately if r.bug_diagnostic else False,
            "generation_mode": r.generation_mode,
            "baseline_valid": r.baseline_valid,
            "bug_evidence_file": bug_evidence_paths.get(r.case_id),
        }
        trace_entries.append(trace_entry)

    for p in (sample_trace_path, timestamp_trace_path):
        with open(p, "w", encoding="utf-8") as f:
            for entry in trace_entries:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    return {
        "markdown_report": md_path,
        "json_report": json_path,
        "trace_file": sample_trace_path,
        "bug_evidence_files": bug_evidence_paths,
    }
