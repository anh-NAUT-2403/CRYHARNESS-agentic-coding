"""Evaluator package for UC7 Phase 2."""

from evals.uc07.eval_engine import (
    BENCHMARK_CASES,
    BugDiagnostic,
    CaseEvaluationResult,
    ModuleChunk,
    decompose_module,
    evaluate_bug_detection,
    execute_test_suite_with_coverage,
    generate_markdown_report,
    get_executable_lines,
    run_all_eval_cases,
    run_evaluation_case,
    save_eval_artifacts,
)
from evals.uc07.quality_checker import (
    QualityCheckResult,
    TestAnalysis,
    analyze_test_function,
    validate_and_filter_test_code,
)

__all__ = [
    "BENCHMARK_CASES",
    "BugDiagnostic",
    "CaseEvaluationResult",
    "ModuleChunk",
    "QualityCheckResult",
    "TestAnalysis",
    "analyze_test_function",
    "decompose_module",
    "evaluate_bug_detection",
    "execute_test_suite_with_coverage",
    "generate_markdown_report",
    "get_executable_lines",
    "run_all_eval_cases",
    "run_evaluation_case",
    "save_eval_artifacts",
    "validate_and_filter_test_code",
]
