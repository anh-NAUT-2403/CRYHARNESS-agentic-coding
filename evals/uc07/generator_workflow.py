"""UC7 benchmark adapter around the mandatory phase 1 generation workflow."""

from __future__ import annotations

import json
import re
import shutil
import tempfile
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from evals.uc07.quality_checker import (
    QualityCheckResult,
    validate_and_filter_test_code,
)
from harness.llm import LLMClient
from harness.sandbox.runner import run_pytest
from harness.tracing import Tracer
from harness.workflows import UnitTestDeps, UnitTestRequest, run_unit_test_generation


@dataclass
class GenerationRun:
    source_code: str
    mode: str
    status: str = "fixture"
    message: str = ""
    baseline: Any = None
    after: Any = None
    quality_result: QualityCheckResult | None = None
    test_files: list[str] = field(default_factory=list)
    bug_evidence: dict[str, Any] | None = None


def _combine_quality(results: list[QualityCheckResult]) -> QualityCheckResult:
    valid = [test for result in results for test in result.valid_tests]
    rejected = [test for result in results for test in result.rejected_tests]
    total = sum(result.total_tests for result in results)
    syntax_errors = [result.summary for result in results if result.total_tests == 0 and not result.is_valid]
    return QualityCheckResult(
        is_valid=bool(valid) and not rejected and not syntax_errors,
        total_tests=total,
        passed_count=len(valid),
        rejected_count=len(rejected),
        valid_tests=valid,
        rejected_tests=rejected,
        cleaned_code="\n\n".join(result.cleaned_code for result in results),
        summary=(
            f"Kiểm tra AST hoàn tất: {len(valid)}/{total} test đạt chuẩn, "
            f"{len(rejected)} test bị loại bỏ."
            + (" " + " ".join(syntax_errors) if syntax_errors else "")
        ),
    )


def run_case_generation(
    *,
    case_id: str,
    target_file: str,
    baseline_file: str,
    fixture_test_file: str,
    target_names: set[str] | list[str],
    expected_behavior: str,
    base_dir: str = ".",
    model: LLMClient | None = None,
    progress_callback: Callable[[str], None] | None = None,
) -> GenerationRun:
    """Run UC7 phase 1 for a live eval, or load the checked-in offline benchmark fixture.

    Fixture mode keeps evaluations deterministic. A configured client runs the harness
    workflow with its skill, sandbox, repair loop and trace handling.
    """
    base = Path(base_dir).resolve()
    target = base / target_file
    if not target.is_file():
        raise FileNotFoundError(f"Target module không tồn tại: {target}")

    if model is None:
        fixture = base / fixture_test_file
        if not fixture.is_file():
            raise FileNotFoundError(f"Benchmark test fixture không tồn tại: {fixture}")
        return GenerationRun(
            source_code=fixture.read_text(encoding="utf-8"),
            mode="offline benchmark fixture",
            message="Dùng bộ test chuẩn đã lưu để chạy eval offline, không gọi model.",
            test_files=[fixture_test_file],
        )

    names = set(target_names)
    quality_attempts: list[QualityCheckResult] = []
    generated_names: set[str] = set()

    def filter_tests(files: dict[str, str]) -> tuple[dict[str, str], str]:
        generated_names.clear()
        generated_names.update(files)
        results = [
            validate_and_filter_test_code(source, target_names=names)
            for source in files.values()
        ]
        quality_attempts[:] = results
        if any(result.passed_count == 0 for result in results):
            details = [result.summary for result in results if result.passed_count == 0]
            return {}, "Quality filter rejected all generated tests in a file: " + " ".join(details)
        return {
            name: result.cleaned_code
            for name, result in zip(files, results, strict=True)
        }, ""

    def scoped_runner(*, root, targets, **kwargs):
        selected = list(targets or [])
        if not selected:
            source_baseline = Path(root) / baseline_file
            if not source_baseline.name.startswith("test_") and not source_baseline.name.endswith("_test.py"):
                baseline_target = source_baseline.with_name(f"test_{source_baseline.name}")
                if not baseline_target.exists():
                    shutil.copy2(source_baseline, baseline_target)
                baseline_name = baseline_target.relative_to(root).as_posix()
            else:
                baseline_name = baseline_file
            selected = [baseline_name, *sorted(generated_names)]
        return run_pytest(root=root, targets=selected, **kwargs)

    def progress(message: str) -> None:
        if progress_callback is not None:
            progress_callback(message)

    with tempfile.TemporaryDirectory(prefix="uc7-phase2-") as temp_dir:
        deps = UnitTestDeps(
            llm=model,
            repo_src=base,
            tracer=Tracer(),
            workspace_dir=Path(temp_dir) / "workspaces",
            runner_fn=scoped_runner,
            max_repairs=2,
            test_filter=filter_tests,
            progress_callback=progress,
        )

        outcome = run_unit_test_generation(
            UnitTestRequest(target_file, expected_behavior=expected_behavior), deps
        )

        test_files = [
            match.group(1)
            for match in re.finditer(r"^\+\+\+ b/(.+)$", outcome.diff, flags=re.MULTILINE)
        ]
        test_files = list(dict.fromkeys(test_files))
        source_code = "\n\n".join(
            (outcome.workspace_path / name).read_text(encoding="utf-8")
            for name in test_files
            if outcome.workspace_path is not None
            and (outcome.workspace_path / name).is_file()
        )
        quality = _combine_quality(quality_attempts) if quality_attempts else None
        bug_evidence = None
        if outcome.evidence_path is not None and outcome.evidence_path.is_file():
            bug_evidence = json.loads(outcome.evidence_path.read_text(encoding="utf-8"))
        return GenerationRun(
            source_code=source_code,
            mode="phase 1 unit-test-generation workflow",
            status=outcome.status,
            message=outcome.message,
            baseline=outcome.baseline,
            after=outcome.after,
            quality_result=quality,
            test_files=test_files,
            bug_evidence=bug_evidence,
        )
