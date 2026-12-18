"""Comprehensive Automated Test Suite for Phase 2 — UC7 (Thiện).

Kiểm thử:
1. AST Test Quality Checker:
   - Loại bỏ test rỗng, test assert True.
   - Ràng buộc assertion kiểm tra hàm đích (loại test assert hàm khác hoặc pytest.raises hàm khác).
   - Chỉ chấp nhận assertion trong hàm con nếu test gọi hàm đó.
2. Module Decomposition (chia nhỏ module lớn theo hàm/lớp).
3. Benchmark Evaluation 5 cases:
   - Đo before_coverage thật sự từ baseline tests (>0%).
   - Nối workflow sinh test UC7 động.
   - Case 1: Hàm thuần -> pass 100%, coverage gain >= 20%p.
   - Case 2: Xử lý ngoại lệ -> pass 100%, coverage gain >= 20%p.
   - Case 3: Phụ thuộc I/O cần mock -> pass 100%, coverage gain >= 20%p.
   - Case 4: Báo cáo đúng bug theo đặc tả và loại trừ failure không liên quan.
   - Case 5: Module lớn chia nhỏ -> pass 100%, coverage gain >= 20%p.
4. Ghi nhận đầy đủ trạng thái Pytest (setup/call/teardown/skipped) và exit code.
5. Xuất và lưu trữ báo cáo Markdown, JSON, và Trace mẫu.
"""

import json
import os
import tempfile
from pathlib import Path

from evals.uc07 import (
    BENCHMARK_CASES,
    decompose_module,
    evaluate_bug_detection,
    execute_test_suite_with_coverage,
    generator_workflow,
    run_all_eval_cases,
    run_evaluation_case,
    save_eval_artifacts,
    validate_and_filter_test_code,
)
from evals.uc07.eval_engine import BENCHMARK_DIR

from harness.llm import FakeLLM
from harness.skills import load_skill
from harness.workflows.unit_test_generation import UnitTestOutcome

# ---------------------------------------------------------------- AST Quality Checker Tests


def test_quality_checker_rejects_empty_tests():
    """Kiểm tra loại bỏ các test rỗng (chỉ có pass, ..., docstring hoặc không có lệnh)."""
    bad_code = """
def test_empty_pass():
    pass

def test_empty_ellipsis():
    ...

def test_empty_docstring_only():
    '''Chỉ có docstring mô tả, không có code thực thi.'''

def test_valid_function():
    result = abs(-42)
    assert result == 42
"""
    res = validate_and_filter_test_code(bad_code, target_names={"abs"})

    assert res.total_tests == 4
    assert res.passed_count == 1
    assert res.rejected_count == 3

    rejected_names = {t.name for t in res.rejected_tests}
    assert rejected_names == {"test_empty_pass", "test_empty_ellipsis", "test_empty_docstring_only"}

    for rej in res.rejected_tests:
        assert rej.rejection_code == "EMPTY_TEST"

    assert "test_valid_function" in res.cleaned_code
    assert "test_empty_pass" not in res.cleaned_code


def test_quality_checker_rejects_trivial_assert_true():
    """Kiểm tra loại bỏ các test chỉ assert True, assert 1 == 1, assert not False."""
    trivial_code = """
def test_trivial_bool():
    assert True

def test_trivial_numeric():
    assert 1 == 1

def test_trivial_unary():
    assert not False

def test_meaningful_assert():
    val = round(3.14159, 2)
    assert val == 3.14
"""
    res = validate_and_filter_test_code(trivial_code, target_names={"round"})

    assert res.passed_count == 1
    assert res.rejected_count == 3

    for rej in res.rejected_tests:
        assert rej.rejection_code == "TRIVIAL_ASSERTION"

    assert "test_meaningful_assert" in res.cleaned_code
    assert "test_trivial_bool" not in res.cleaned_code


def test_quality_checker_verifies_target_call_and_behavior():
    """Xác nhận test phải gọi hàm đích và kiểm tra kết quả hoặc ngoại lệ."""
    code = """
import pytest

def test_no_target_call():
    other = 10 + 20
    assert other == 30

def test_target_call_no_assertion():
    target_func(5)

def test_valid_return_assertion():
    res = target_func(5)
    assert res == 25

def test_valid_exception_assertion():
    with pytest.raises(ValueError):
        target_func(-1)
"""
    res = validate_and_filter_test_code(code, target_names={"target_func"})

    assert res.passed_count == 2
    assert res.rejected_count == 2

    rej_map = {t.name: t.rejection_code for t in res.rejected_tests}
    assert rej_map["test_no_target_call"] == "NO_TARGET_CALL"
    assert rej_map["test_target_call_no_assertion"] == "NO_BEHAVIOR_ASSERTION"

    valid_names = {t.name for t in res.valid_tests}
    assert valid_names == {"test_valid_return_assertion", "test_valid_exception_assertion"}


def test_quality_checker_rejects_assert_on_other_function():
    """Ràng buộc 2: Test gọi hàm đích nhưng assertion lại kiểm tra một hàm/biến khác."""
    code = """
def test_target_called_but_assert_other():
    target_func(10)
    other = other_func(20)
    assert other == 20
"""
    res = validate_and_filter_test_code(code, target_names={"target_func"})
    assert res.passed_count == 0
    assert res.rejected_count == 1
    assert res.rejected_tests[0].rejection_code == "ASSERTION_NOT_ON_TARGET"


def test_quality_checker_rejects_pytest_raises_on_other_function():
    """Ràng buộc 2: Test gọi hàm đích nhưng with pytest.raises lại bao bọc hàm khác."""
    code = """
import pytest

def test_target_called_but_raises_on_other():
    target_func(10)
    with pytest.raises(ValueError):
        other_func(-1)
"""
    res = validate_and_filter_test_code(code, target_names={"target_func"})
    assert res.passed_count == 0
    assert res.rejected_count == 1
    assert res.rejected_tests[0].rejection_code == "EXCEPTION_NOT_FROM_TARGET"


def test_quality_checker_rejects_assert_in_uncalled_inner_helper():
    """Ràng buộc 2: Assertion nằm trong hàm con (inner helper) nhưng hàm con không được gọi."""
    code = """
def test_with_uncalled_inner_helper():
    target_func(10)
    def helper():
        assert target_func(10) == 100
    # Không gọi helper()!
"""
    res = validate_and_filter_test_code(code, target_names={"target_func"})
    assert res.passed_count == 0
    assert res.rejected_count == 1
    assert res.rejected_tests[0].rejection_code == "ASSERT_IN_UNCALLED_HELPER"


def test_quality_checker_accepts_assert_in_called_inner_helper():
    """Ràng buộc 2: Assertion nằm trong hàm con và hàm con có được gọi trong test."""
    code = """
def test_with_called_inner_helper():
    def helper(x):
        res = target_func(x)
        assert res == 100
    helper(10)
"""
    res = validate_and_filter_test_code(code, target_names={"target_func"})
    assert res.passed_count == 1
    assert res.rejected_count == 0
    assert res.valid_tests[0].name == "test_with_called_inner_helper"


# ---------------------------------------------------------------- Module Decomposition (Case 5)


def test_decompose_large_module():
    """Kiểm tra phân rã module lớn thành các đơn vị hàm và lớp riêng biệt."""
    target_path = str(Path(BENCHMARK_DIR) / BENCHMARK_CASES["case5_large_module"]["target_file"])
    chunks = decompose_module(target_path)

    assert len(chunks) >= 5
    chunk_names = {c.name for c in chunks}

    assert "OrderItem" in chunk_names
    assert "calculate_cart_subtotal" in chunk_names
    assert "calculate_shipping_fee" in chunk_names
    assert "apply_discount_coupon" in chunk_names
    assert "process_order_checkout" in chunk_names

    ship_chunk = next(c for c in chunks if c.name == "calculate_shipping_fee")
    assert ship_chunk.chunk_type == "function"
    assert "total_weight_kg" in ship_chunk.args
    assert ship_chunk.start_line > 0


# ---------------------------------------------------------------- 5 Benchmark Cases Evaluation


def test_case1_pure_function_baseline_and_coverage_gain():
    """Case 1: Đo baseline thật (>0%), sinh test động, pass 100%, coverage tăng >= 20%p."""
    res = run_evaluation_case("case1_pure")

    assert res.is_success is True
    assert res.before_coverage > 0.0  # Đo được baseline thật
    assert res.after_coverage > res.before_coverage
    assert res.coverage_gain >= 20.0
    assert res.passed_tests == res.total_tests
    assert res.failed_tests == 0
    assert res.pytest_exit_code == 0
    assert "ĐẠT CHUẨN" in res.status_message


def test_benchmark_passes_harness_client_to_workflow(monkeypatch):
    model = FakeLLM([])
    case = BENCHMARK_CASES["case1_pure"]

    def check_workflow(request, deps):
        assert request.module == case["target_file"]
        assert deps.llm is model
        assert deps.test_filter is not None
        assert load_skill(deps.project_root, "unit-test-generation")
        return UnitTestOutcome(status="success", message="verified")

    monkeypatch.setattr(generator_workflow, "run_unit_test_generation", check_workflow)
    result = generator_workflow.run_case_generation(
        case_id="case1_pure",
        target_file=case["target_file"],
        baseline_file=case["baseline_file"],
        fixture_test_file=case["test_file"],
        target_names=case["targets"],
        expected_behavior=case["expected_behavior"],
        base_dir=BENCHMARK_DIR,
        model=model,
    )

    assert result.status == "success"


def test_case2_exception_handling_baseline_and_coverage_gain():
    """Case 2: Đo baseline thật (>0%), sinh test động, pass 100%, coverage tăng >= 20%p."""
    res = run_evaluation_case("case2_exception")

    assert res.is_success is True
    assert res.before_coverage > 0.0
    assert res.after_coverage > res.before_coverage
    assert res.coverage_gain >= 20.0
    assert res.passed_tests == res.total_tests
    assert res.failed_tests == 0
    assert res.pytest_exit_code == 0


def test_case3_io_mock_baseline_and_coverage_gain():
    """Case 3: Đo baseline thật (>0%), sinh test động, pass 100%, coverage tăng >= 20%p."""
    res = run_evaluation_case("case3_io_mock")

    assert res.is_success is True
    assert res.before_coverage > 0.0
    assert res.after_coverage > res.before_coverage
    assert res.coverage_gain >= 20.0
    assert res.passed_tests == res.total_tests
    assert res.failed_tests == 0
    assert res.pytest_exit_code == 0


def test_case4_buggy_module_accurately_detects_and_reports_bug():
    """Case 4: Module có bug sẵn - chấm riêng theo khả năng phát hiện và báo cáo đúng."""
    res = run_evaluation_case("case4_buggy")

    assert res.is_success is True
    assert res.failed_tests == 2
    assert res.bug_diagnostic is not None
    assert res.bug_diagnostic.is_bug_reported_accurately is True
    assert res.pytest_exit_code == 1

    # Kiểm tra expected vs actual được trích xuất chính xác
    assert "0.0" in res.bug_diagnostic.expected_vs_actual
    assert "-370,000" in res.bug_diagnostic.expected_vs_actual
    assert "calculate_personal_income_tax" in res.bug_diagnostic.function_name
    assert "người phụ thuộc" in res.bug_diagnostic.root_cause


def test_case4_unrelated_failure_not_graded_as_bug_detection():
    """Yêu cầu 4: Failure không liên quan KHÔNG được chấm là phát hiện bug chính xác."""
    expected_spec = BENCHMARK_CASES["case4_buggy"]["expected_bug_spec"]

    # Giả lập một lỗi không liên quan đến hành vi cần kiểm tra.
    unrelated_reports = [
        {
            "nodeid": "test_unrelated.py::test_random",
            "name": "test_random",
            "outcome": "failed",
            "duration": 0.01,
            "error": "ZeroDivisionError: division by zero in mock helper",
        }
    ]

    is_ok, diag, msg = evaluate_bug_detection(unrelated_reports, expected_spec)

    assert is_ok is False
    assert diag is None
    assert "KHÔNG khớp đặc tả bug mong đợi" in msg


def test_case5_large_module_decomposition_and_coverage():
    """Case 5: Chia module lớn, chạy test thành công và tăng coverage ít nhất 20 điểm."""
    res = run_evaluation_case("case5_large_module")

    assert res.is_success is True
    assert len(res.decomposed_chunks) >= 5
    assert res.before_coverage > 0.0
    assert res.after_coverage > res.before_coverage
    assert res.coverage_gain >= 20.0
    assert res.passed_tests == res.total_tests
    assert res.failed_tests == 0
    assert res.pytest_exit_code == 0


def test_pytest_collector_handles_setup_teardown_and_skipped():
    """Yêu cầu 5: Ghi nhận đầy đủ trạng thái test, phát hiện lỗi setup/teardown."""
    target_path = str(Path(BENCHMARK_DIR) / BENCHMARK_CASES["case1_pure"]["target_file"])

    # Test suite có test bị skip
    code_with_skip = """
import pytest
from eval_cases.case1_pure.calculator import format_currency_vn

def test_normal():
    assert format_currency_vn(100) == "100 VND"

@pytest.mark.skip(reason="Tính năng đang phát triển")
def test_skipped():
    assert False
"""
    cov, reports, _, exit_code, setup_errs, teardown_errs = execute_test_suite_with_coverage(
        target_path, code_with_skip
    )

    assert exit_code == 0
    assert len(reports) == 2
    skipped_item = next(r for r in reports if r["name"] == "test_skipped")
    assert skipped_item["outcome"] == "skipped"
    assert setup_errs == 0
    assert teardown_errs == 0


# ---------------------------------------------------------------- Report & Trace Saving


def test_save_eval_artifacts_generates_markdown_json_and_trace():
    """Kiểm tra xuất và lưu trữ báo cáo Markdown, JSON, và Trace mẫu."""
    results = run_all_eval_cases()
    assert len(results) == 5
    assert all(r.is_success for r in results)

    # Xác nhận tất cả ca thành công đều có before_coverage > 0 và gain >= 20%p
    for r in results:
        assert r.before_coverage > 0.0
        assert r.coverage_gain >= 20.0

    with tempfile.TemporaryDirectory() as tmpdir:
        out_dir = os.path.join(tmpdir, "output")
        tr_dir = os.path.join(tmpdir, "traces")

        saved = save_eval_artifacts(results, output_dir=out_dir, traces_dir=tr_dir)

        # 1. Markdown Report
        md_file = saved["markdown_report"]
        assert os.path.exists(md_file)
        md_text = open(md_file, encoding="utf-8").read()
        assert "PHASE 2" in md_text
        assert "Coverage Trước (Baseline)" in md_text
        assert "Case 1: Hàm thuần" in md_text
        assert "BUG_ACCURATELY_DETECTED" in md_text

        # 2. JSON Report
        json_file = saved["json_report"]
        assert os.path.exists(json_file)
        json_obj = json.loads(open(json_file, encoding="utf-8").read())
        assert json_obj["summary"]["total_cases"] == 5
        assert json_obj["summary"]["all_passed"] is True
        for res_entry in json_obj["results"]:
            assert res_entry["before_coverage"] > 0.0
            assert res_entry["coverage_gain"] >= 20.0

        # 3. Trace JSONL
        trace_file = saved["trace_file"]
        assert os.path.exists(trace_file)
        with open(trace_file, encoding="utf-8") as handle:
            trace_lines = [json.loads(line) for line in handle if line.strip()]
        assert len(trace_lines) == 5
        assert trace_lines[0]["type"] == "eval_case_execution"
        assert trace_lines[0]["before_coverage"] > 0.0
