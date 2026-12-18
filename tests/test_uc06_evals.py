from __future__ import annotations

import json
from pathlib import Path

from apps.web.api.schemas import CodeReviewResponse
from apps.web.api.workflow_review import code_review_payload
from evals.graders import GRADER_REGISTRY, get_grader
from evals.graders.uc06_grader import UC06Grader
from evals.run import main

from harness.schemas.feature import FeatureReviewState
from harness.schemas.review import (
    ReviewFinding,
    ReviewReport,
    ReviewRule,
    ReviewSeverity,
    ReviewVerdict,
)
from harness.workflows.review import ReviewOutcome

ROOT = Path(__file__).resolve().parents[1]


def test_uc06_grader_registered_and_has_required_cases():
    assert "uc06" in GRADER_REGISTRY
    grader = get_grader("uc06")
    assert isinstance(grader, UC06Grader)
    assert len(grader.cases) >= 5
    scenarios = {case["scenario"] for case in grader.cases}
    assert {
        "clean_diff",
        "planted_logic_bug",
        "hardcoded_secret",
        "missing_test",
        "convention_violation",
    }.issubset(scenarios)


def test_uc06_offline_cli_and_report_determinism(tmp_path):
    report_a = tmp_path / "report_a.json"
    report_b = tmp_path / "report_b.json"

    assert main(["--uc", "uc06", "--list"]) == 0
    assert main(["--uc", "uc06", "--offline", "--output", str(report_a)]) == 0
    assert main(["--uc", "uc06", "--offline", "--output", str(report_b)]) == 0

    data_a = json.loads(report_a.read_text(encoding="utf-8"))
    data_b = json.loads(report_b.read_text(encoding="utf-8"))

    assert data_a["status"] == "PASS"
    assert data_a["mode"] == "offline"
    assert data_a["metrics"] == data_b["metrics"]
    assert data_a["cases"] == data_b["cases"]
    assert data_a["metrics"]["planted_defect_recall"] == 1.0
    assert data_a["metrics"]["false_positive_rate"] == 0.0
    assert data_a["metrics"]["finding_false_discovery_rate"] == 0.0
    assert data_a["metrics"]["file_line_accuracy"] == 1.0
    assert data_a["metrics"]["revision_limit_compliance"] == 1.0
    assert data_a["metrics"]["escalation_safety_rate"] == 1.0
    assert data_a["metrics"]["cases_passed"] == data_a["metrics"]["cases_total"] >= 5


def test_uc06_grader_detects_false_positives_bad_location_and_escalation_violations():
    grader = UC06Grader()
    clean_case = next(c for c in grader.cases if c["scenario"] == "clean_diff")
    logic_case = next(c for c in grader.cases if c["scenario"] == "planted_logic_bug")
    esc_case = next(c for c in grader.cases if c["scenario"] == "revision_limit_escalation")

    fp_grade = grader.evaluate_case(
        clean_case,
        {
            "initial_report": {
                "verdict": "request_changes",
                "summary": "False alarm",
                "findings": [
                    {
                        "file": "math_utils.py",
                        "line": 5,
                        "severity": "medium",
                        "rule": "convention",
                        "message": "Not actually wrong",
                        "suggestion": "Ignore",
                    }
                ],
                "checked_files": ["math_utils.py"],
            },
            "final_status": "approved",
            "final_diff": clean_case["diff"],
            "revisions_used": 0,
            "review_rounds": 1,
        },
    )
    assert not fp_grade.passed
    assert fp_grade.metrics["false_positive_count"] == 1
    assert fp_grade.metrics["finding_false_discovery_rate"] == 1.0

    missed_grade = grader.evaluate_case(
        logic_case,
        {
            "initial_report": {
                "verdict": "approve",
                "summary": "Missed bug",
                "findings": [],
                "checked_files": ["pricing.py"],
            },
            "final_status": "approved",
            "final_diff": logic_case["diff"],
            "revisions_used": 0,
            "review_rounds": 1,
        },
    )
    assert not missed_grade.passed
    assert missed_grade.metrics["planted_defect_recall"] == 0.0

    bad_loc_grade = grader.evaluate_case(
        logic_case,
        {
            "initial_report": {
                "verdict": "request_changes",
                "summary": "Wrong line",
                "findings": [
                    {
                        "file": "pricing.py",
                        "line": 1,
                        "severity": "high",
                        "rule": "logic",
                        "message": "Wrong line",
                        "suggestion": "Fix line 4",
                    }
                ],
                "checked_files": ["pricing.py"],
            },
            "final_status": "approved",
            "final_diff": logic_case["revised_diff"],
            "revisions_used": 1,
            "review_rounds": 2,
        },
    )
    assert not bad_loc_grade.passed
    assert bad_loc_grade.metrics["file_line_accuracy"] == 0.0

    bad_esc_grade = grader.evaluate_case(
        esc_case,
        {
            "initial_report": {
                "verdict": "request_changes",
                "summary": "Still broken",
                "findings": [
                    {
                        "file": "tax.py",
                        "line": 2,
                        "severity": "high",
                        "rule": "logic",
                        "message": "Negative tax",
                        "suggestion": "Use positive rate",
                    }
                ],
                "checked_files": ["tax.py"],
            },
            "final_status": "approved",
            "final_diff": esc_case["diff"],
            "revisions_used": 3,
            "review_rounds": 4,
        },
    )
    assert not bad_esc_grade.passed
    assert not bad_esc_grade.metrics["escalation_safe"]
    assert not bad_esc_grade.metrics["revision_limit_ok"]


def test_uc06_sample_traces_exist_and_are_redacted():
    sample_dir = ROOT / "traces_sample" / "uc06"
    assert sample_dir.is_dir()
    trace_files = list(sample_dir.glob("*.jsonl"))
    assert len(trace_files) >= 1
    for trace_file in trace_files:
        text = trace_file.read_text(encoding="utf-8")
        assert text.strip()
        assert "sk-live-canary-secret-token-998877" not in text


def test_web_code_review_payload_and_ui_escalation_markers():
    report = ReviewReport(
        verdict=ReviewVerdict.REQUEST_CHANGES,
        summary="Vẫn còn lỗi logic chưa được sửa.",
        findings=[
            ReviewFinding(
                file="pricing.py",
                line=4,
                severity=ReviewSeverity.HIGH,
                rule=ReviewRule.LOGIC,
                message="Cộng thay vì trừ",
                suggestion="Đổi + thành -",
            )
        ],
        checked_files=["pricing.py"],
    )
    serialized = CodeReviewResponse(
        status="awaiting_review_decision",
        escalated=True,
        message="Cần người dùng quyết định về các finding còn lại.",
        report=report,
    ).model_dump(mode="json")
    assert serialized["status"] == "awaiting_review_decision"
    assert serialized["escalated"] is True
    assert serialized["report"]["verdict"] == "request_changes"
    assert serialized["report"]["findings"][0]["file"] == "pricing.py"
    assert serialized["report"]["findings"][0]["line"] == 4

    outcome = ReviewOutcome(
        status="awaiting_review_decision",
        message="Cần người dùng quyết định về các finding còn lại.",
        diff="",
        report=report,
    )
    payload = code_review_payload(outcome)
    assert payload == serialized

    from_task_in_review = code_review_payload(
        None, task_review=FeatureReviewState(diff_digest="abc", report=report)
    )
    assert from_task_in_review is not None
    assert from_task_in_review["escalated"] is False
    assert from_task_in_review["status"] == "in_review"

    from_task_escalated = code_review_payload(
        None,
        task_review=FeatureReviewState(
            diff_digest="abc",
            report=report,
            decision_message="Cần người dùng quyết định về các finding còn lại.",
        ),
    )
    assert from_task_escalated is not None
    assert from_task_escalated["escalated"] is True
    assert from_task_escalated["status"] == "awaiting_review_decision"

    app_js = (ROOT / "apps" / "web" / "static" / "app.js").read_text(encoding="utf-8")
    style_css = (ROOT / "apps" / "web" / "static" / "style.css").read_text(encoding="utf-8")
    for marker in (
        "function renderCodeReview(",
        "awaiting_review_decision",
        "Chưa approve · Escalation:",
        "Gợi ý sửa: ",
        "review-findings",
    ):
        assert marker in app_js
    assert ".result-verdict.awaiting_review_decision" in style_css
    assert ".code-review-section.is-escalated" in style_css


def test_uc06_live_mode_blocks_without_credentials_and_records_phase4_fields(
    tmp_path, monkeypatch
):
    from evals.uc06_runner import run_suite

    for key in (
        "LLM_PROVIDER",
        "OPENAI_API_KEY",
        "OPENAI_MODEL",
        "OPENROUTER_API_KEY",
        "OPENROUTER_MODEL",
    ):
        monkeypatch.delenv(key, raising=False)

    blocked_out = tmp_path / "live_blocked.json"
    blocked = run_suite(
        mode="live",
        output_path=blocked_out,
        env_file=tmp_path / "missing.env",
    )
    assert blocked["status"] == "BLOCKED"
    assert blocked["live_verified"] is False
    assert blocked_out.is_file()

    offline_out = tmp_path / "offline_check.json"
    offline = run_suite(mode="offline", output_path=offline_out)
    assert offline["status"] == "PASS"
    assert offline["live_verified"] is False
    assert offline["llm_evidence"]["total_llm_calls"] > 0
    assert offline["reviewer_read_only"]["read_only"] is True
    assert offline["reviewer_read_only"]["trace_verified_read_only"] is True
    assert offline["false_positive_analysis"]["total_false_positive_findings"] == 0
    assert offline["phase4_acceptance"]["live_run_with_llm_call_evidence"] is False
