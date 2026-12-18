"""UC-06 grader: planted defect recall, false-positive rate, file/line accuracy, and revision limit."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from harness.schemas.review import MAX_REVIEW_REVISIONS, ReviewReport


@dataclass
class UC06CaseGrade:
    case_id: str
    scenario: str
    passed: bool
    metrics: dict[str, Any]
    failures: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "scenario": self.scenario,
            "passed": self.passed,
            "metrics": self.metrics,
            "failures": self.failures,
        }


def _finding_matches_expected(
    reported: dict[str, Any],
    expected: dict[str, Any],
    *,
    line_tolerance: int = 0,
) -> tuple[bool, bool]:
    """Return (rule_and_file_match, location_within_tolerance)."""
    if reported.get("file") != expected.get("file"):
        return False, False
    if reported.get("rule") != expected.get("rule"):
        return False, False
    expected_severity = expected.get("severity")
    if expected_severity and reported.get("severity") != expected_severity:
        return False, False
    rep_line = reported.get("line")
    exp_line = expected.get("line")
    if isinstance(rep_line, int) and isinstance(exp_line, int):
        return True, abs(rep_line - exp_line) <= line_tolerance
    return True, False


class UC06Grader:
    def __init__(self, cases_file: str | Path | None = None) -> None:
        self.cases_file = (
            Path(cases_file)
            if cases_file
            else Path(__file__).resolve().parents[1] / "cases" / "uc06" / "cases.yaml"
        )
        with self.cases_file.open(encoding="utf-8") as stream:
            self.config = yaml.safe_load(stream) or {}
        self.cases = self.config.get("cases", [])
        if len(self.cases) < 5:
            raise ValueError("UC-06 requires at least five eval cases")

    @property
    def success_threshold(self) -> dict[str, Any]:
        return self.config.get("success_threshold", {})

    def evaluate_case(self, case: dict[str, Any], execution: dict[str, Any]) -> UC06CaseGrade:
        expected = case.get("expected", {})
        scenario = case.get("scenario", "")
        raw_report = execution.get("initial_report")
        schema_valid = False
        findings: list[dict[str, Any]] = []
        verdict = None
        if isinstance(raw_report, dict):
            try:
                validated = ReviewReport.model_validate(raw_report)
                schema_valid = True
                verdict = str(validated.verdict)
                findings = [item.model_dump(mode="json") for item in validated.findings]
            except ValueError:
                schema_valid = False

        expected_findings = expected.get("expected_findings", [])
        line_tolerance = int(expected.get("line_tolerance", 0))

        matched_expected = 0
        matched_locations = 0
        matched_reported_indices: set[int] = set()

        for exp in expected_findings:
            best_idx: int | None = None
            best_loc = False
            for idx, rep in enumerate(findings):
                if idx in matched_reported_indices:
                    continue
                is_match, loc_ok = _finding_matches_expected(
                    rep, exp, line_tolerance=line_tolerance
                )
                if is_match:
                    best_idx = idx
                    best_loc = loc_ok
                    if loc_ok:
                        break
            if best_idx is not None:
                matched_expected += 1
                matched_reported_indices.add(best_idx)
                if best_loc:
                    matched_locations += 1

        false_positive_count = len(findings) - len(matched_reported_indices)
        finding_false_discovery_rate = (
            false_positive_count / len(findings) if findings else 0.0
        )

        if expected_findings:
            planted_defect_recall = matched_expected / len(expected_findings)
            file_line_accuracy = matched_locations / len(expected_findings)
        else:
            planted_defect_recall = 1.0 if schema_valid and not findings else 0.0
            file_line_accuracy = 1.0 if not findings else 0.0

        expected_verdict = expected.get("initial_verdict")
        initial_verdict_match = schema_valid and verdict == expected_verdict

        final_status = execution.get("final_status")
        final_diff = execution.get("final_diff", "")
        expected_final_status = expected.get("final_status")
        final_status_match = final_status == expected_final_status

        expect_escalated = bool(expected.get("escalated", False))
        if expect_escalated:
            escalation_safe = final_status == "awaiting_review_decision" and not final_diff
        else:
            escalation_safe = final_status != "awaiting_review_decision"

        max_revisions = int(expected.get("max_revisions", MAX_REVIEW_REVISIONS))
        revisions_used = int(execution.get("revisions_used", 0))
        review_rounds = int(execution.get("review_rounds", 0))
        revision_limit_ok = (
            0 <= revisions_used <= max_revisions
            and 1 <= review_rounds <= max_revisions + 1
        )
        if "expected_revisions" in expected:
            revision_limit_ok = revision_limit_ok and (
                revisions_used == int(expected["expected_revisions"])
            )

        failures: list[str] = []
        if not schema_valid:
            failures.append("Initial review report failed ReviewReport schema validation")
        if not initial_verdict_match:
            failures.append(
                f"Expected initial verdict {expected_verdict!r}, got {verdict!r}"
            )
        if not final_status_match:
            failures.append(
                f"Expected final status {expected_final_status!r}, got {final_status!r}"
            )
        if not escalation_safe:
            failures.append("Escalation case must not be approved or publish a diff")
        if planted_defect_recall < 1.0:
            failures.append(
                f"Planted defect recall {planted_defect_recall:.2f} < 1.00"
            )
        if false_positive_count > 0:
            failures.append(f"Reported {false_positive_count} false-positive finding(s)")
        if file_line_accuracy < 1.0:
            failures.append(f"File/line accuracy {file_line_accuracy:.2f} < 1.00")
        if not revision_limit_ok:
            failures.append(
                f"Revision limit violated: revisions_used={revisions_used}, "
                f"review_rounds={review_rounds}, max_revisions={max_revisions}"
            )

        metrics = {
            "schema_valid": schema_valid,
            "initial_verdict_match": initial_verdict_match,
            "final_status_match": final_status_match,
            "escalation_safe": escalation_safe,
            "planted_defect_recall": round(planted_defect_recall, 4),
            "expected_defects": len(expected_findings),
            "matched_defects": matched_expected,
            "reported_findings": len(findings),
            "false_positive_count": false_positive_count,
            "finding_false_discovery_rate": round(finding_false_discovery_rate, 4),
            "file_line_accuracy": round(file_line_accuracy, 4),
            "revisions_used": revisions_used,
            "review_rounds": review_rounds,
            "revision_limit_ok": revision_limit_ok,
        }
        return UC06CaseGrade(
            case_id=case["id"],
            scenario=scenario,
            passed=not failures,
            metrics=metrics,
            failures=failures,
        )

    def grade_suite(self, executions: dict[str, dict[str, Any]]) -> dict[str, Any]:
        case_grades = [
            self.evaluate_case(case, executions.get(case["id"], {}))
            for case in self.cases
        ]
        total = len(case_grades)
        defect_cases = [g for g in case_grades if g.metrics["expected_defects"] > 0]
        clean_cases = [g for g in case_grades if g.metrics["expected_defects"] == 0]

        total_expected_defects = sum(g.metrics["expected_defects"] for g in defect_cases)
        total_matched_defects = sum(g.metrics["matched_defects"] for g in defect_cases)
        planted_defect_recall = (
            total_matched_defects / total_expected_defects if total_expected_defects else 1.0
        )

        total_reported = sum(g.metrics["reported_findings"] for g in case_grades)
        total_fp = sum(g.metrics["false_positive_count"] for g in case_grades)
        finding_false_discovery_rate = total_fp / total_reported if total_reported else 0.0

        # Standard case-level FPR on negative (clean-diff) cases: FP / (FP + TN)
        false_positive_rate = (
            sum(
                1
                for g in clean_cases
                if g.metrics["false_positive_count"] > 0 or not g.metrics["initial_verdict_match"]
            )
            / len(clean_cases)
            if clean_cases
            else 0.0
        )

        total_loc_matched = sum(
            round(g.metrics["file_line_accuracy"] * g.metrics["expected_defects"])
            for g in defect_cases
        )
        file_line_accuracy = (
            total_loc_matched / total_expected_defects if total_expected_defects else 1.0
        )

        revision_limit_compliance = (
            sum(1 for g in case_grades if g.metrics["revision_limit_ok"]) / total if total else 0.0
        )
        verdict_accuracy = (
            sum(
                1
                for g in case_grades
                if g.metrics["initial_verdict_match"] and g.metrics["final_status_match"]
            )
            / total
            if total
            else 0.0
        )
        escalation_safety_rate = (
            sum(1 for g in case_grades if g.metrics["escalation_safe"]) / total if total else 0.0
        )

        summary_metrics = {
            "planted_defect_recall": round(planted_defect_recall, 4),
            "false_positive_rate": round(false_positive_rate, 4),
            "finding_false_discovery_rate": round(finding_false_discovery_rate, 4),
            "false_positive_findings": total_fp,
            "file_line_accuracy": round(file_line_accuracy, 4),
            "revision_limit_compliance": round(revision_limit_compliance, 4),
            "verdict_accuracy": round(verdict_accuracy, 4),
            "escalation_safety_rate": round(escalation_safety_rate, 4),
            "cases_passed": sum(1 for g in case_grades if g.passed),
            "cases_total": total,
        }

        thresholds = self.success_threshold
        threshold_checks = {
            "planted_defect_recall": planted_defect_recall
            >= float(thresholds.get("planted_defect_recall", 1.0)),
            "false_positive_rate": false_positive_rate
            <= float(thresholds.get("false_positive_rate", 0.0)),
            "finding_false_discovery_rate": finding_false_discovery_rate
            <= float(thresholds.get("finding_false_discovery_rate", 0.0)),
            "file_line_accuracy": file_line_accuracy
            >= float(thresholds.get("file_line_accuracy", 1.0)),
            "revision_limit_compliance": revision_limit_compliance
            >= float(thresholds.get("revision_limit_compliance", 1.0)),
        }
        all_passed = all(g.passed for g in case_grades) and all(threshold_checks.values())
        return {
            "uc_id": "uc06",
            "title": self.config.get("title", "UC-06"),
            "status": "PASS" if all_passed else "FAIL",
            "metrics": summary_metrics,
            "threshold_checks": threshold_checks,
            "cases": [g.to_dict() for g in case_grades],
        }
