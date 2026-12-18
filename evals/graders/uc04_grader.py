"""UC-04 grader for acceptance, resume, compaction, memory and regressions."""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil
from pathlib import Path
from typing import Any

import yaml

from harness.schemas.memory import ContextSummary


def _all_tests_passed(result: dict[str, Any]) -> bool:
    total = result.get("total", 0)
    return result.get("passed") is True and result.get("passed_count") == total > 0


@dataclass
class UC04CaseGrade:
    case_id: str
    feature_id: str
    scenario: str
    passed: bool
    metrics: dict[str, Any]
    failures: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "feature_id": self.feature_id,
            "scenario": self.scenario,
            "passed": self.passed,
            "metrics": self.metrics,
            "failures": self.failures,
        }


class UC04Grader:
    def __init__(self, cases_file: str | Path | None = None) -> None:
        self.cases_file = Path(cases_file) if cases_file else (
            Path(__file__).resolve().parents[1] / "cases" / "uc04" / "cases.yaml"
        )
        with self.cases_file.open(encoding="utf-8") as stream:
            self.config = yaml.safe_load(stream) or {}
        self.cases = self.config.get("cases", [])
        if len(self.cases) < 5:
            raise ValueError("UC-04 requires at least five eval cases")

    def evaluate_case(self, case: dict[str, Any], execution: dict[str, Any]) -> UC04CaseGrade:
        attempts = execution.get("attempts", [])
        events = [event for attempt in attempts for event in attempt.get("events", [])]
        expected = case.get("expected", {})
        scenario = case.get("scenario", "")
        stop_positions = [
            event.get("completed_steps")
            for event in events
            if event.get("kind") == "eval.controlled_stop"
        ]
        resume_events = [
            event for event in events if event.get("kind") == "feature.resume"
        ]
        step_done_indices = [
            event.get("step_index")
            for event in events
            if event.get("kind") == "feature.step.done"
        ]
        regression_events = [
            event
            for event in events
            if event.get("kind") == "feature.tests" and event.get("stage") == "regression"
        ]
        regression_passed = bool(regression_events) and all(
            _all_tests_passed(event) for event in regression_events
        )
        compactions = sum(
            event.get("kind") == "agent.context.compacted"
            and event.get("method") == "llm"
            and event["before"] > event["after"]
            for event in events
        )
        memory_events = [event for event in events if event.get("kind") == "memory.loaded"]
        task = execution.get("task") or {}
        steps = task.get("steps", [])
        step_statuses = [step.get("status") for step in steps]
        all_steps_done = task.get("status") == "done" and bool(steps) and all(
            step.get("status") == "done" and (step.get("execution") or {}).get("checkpoint")
            for step in steps
        )
        planned_stops = case.get("stop_after_steps", [])
        resume_positions_correct = stop_positions == planned_stops and [
            (event.get("completed_steps"), event.get("next_step")) for event in resume_events
        ] == [(list(range(stop)), stop) for stop in planned_stops]
        identity_fields = (
            "task_id", "objective", "constraints", "acceptance_criteria", "request_json",
        )
        resume_context_preserved = all(
            all((attempt.get("task") or {}).get(field) == task.get(field)
                for field in identity_fields)
            for attempt in attempts[:-1]
        )
        process_ids = {attempt.get("process_id") for attempt in attempts}
        separate_processes = (
            None not in process_ids and len(process_ids) == len(attempts) == len(planned_stops) + 1
        )
        patches = [
            (step.get("execution") or {}).get("result", {}).get("patch", "").strip()
            for step in steps
        ]
        patches = [patch for patch in patches if patch]
        no_repeated_steps = step_done_indices == list(range(len(steps))) and (
            len(patches) == len(set(patches))
        )
        try:
            summary = ContextSummary.model_validate(task.get("context_summary"))
        except ValueError:
            summary = None
        compaction_verified = bool(
            compactions and summary
            and summary.goal == task.get("objective")
            and summary.constraints == task.get("constraints")
            and len(summary.completed_steps) == len(steps)
        )
        memory_entries = max((event.get("entries", 0) for event in memory_events), default=0)
        memory_prompt_contains_convention = execution.get(
            "memory_prompt_contains_convention", False
        )
        memory_verified = bool(
            memory_entries and memory_prompt_contains_convention
            and _all_tests_passed(execution.get("memory_acceptance", {}))
        )
        metrics = {
            "workflow_success": execution.get("status") == "success",
            "acceptance_passed": _all_tests_passed(execution.get("acceptance", {})),
            "regression_passed": regression_passed,
            "regression_runs": len(regression_events),
            "controlled_stops": len(stop_positions),
            "resumes": len(resume_events),
            "compaction_events": compactions,
            "compaction_verified": compaction_verified,
            "memory_entries_loaded": memory_entries,
            "memory_prompt_contains_convention": memory_prompt_contains_convention,
            "memory_verified": memory_verified,
            "steps_done": sum(status == "done" for status in step_statuses),
            "step_count": len(steps),
            "step_done_indices": step_done_indices,
            "resume_positions_correct": resume_positions_correct,
            "resume_context_preserved": resume_context_preserved,
            "separate_processes": separate_processes,
            "no_repeated_steps": no_repeated_steps,
        }
        failures: list[str] = []
        if not metrics["workflow_success"] or not all_steps_done:
            failures.append("UC04_WORKFLOW_INCOMPLETE")
        if not regression_passed:
            failures.append("UC04_REGRESSION_FAILED")
        expected_steps = case.get("plan_steps")
        if expected_steps is not None and len(steps) != expected_steps:
            failures.append("UC04_PLAN_STEP_COUNT_MISMATCH")
        if expected.get("resumes", 0) and not resume_positions_correct:
            failures.append("UC04_RESUME_POSITION_MISMATCH")
        if expected.get("resumes", 0) and not resume_context_preserved:
            failures.append("UC04_RESUME_CONTEXT_CHANGED")
        if expected.get("resumes", 0) and not separate_processes:
            failures.append("UC04_RESUME_DID_NOT_RESTART_PROCESS")
        if not no_repeated_steps:
            failures.append("UC04_STEP_REPEATED_OR_SKIPPED")
        if len(stop_positions) != expected.get("controlled_stops", 0):
            failures.append("UC04_CONTROLLED_STOP_COUNT_MISMATCH")
        if len(resume_events) != expected.get("resumes", 0):
            failures.append("UC04_RESUME_COUNT_MISMATCH")
        if expected.get("compaction") and not compaction_verified:
            failures.append("UC04_COMPACTION_NOT_VERIFIED")
        if expected.get("memory") and not memory_verified:
            failures.append("UC04_REPOSITORY_MEMORY_NOT_USED")
        metrics["scenario_passed"] = not failures
        if not metrics["acceptance_passed"]:
            failures.append("UC04_ACCEPTANCE_FAILED")
        return UC04CaseGrade(
            case_id=case["id"],
            feature_id=case["feature_id"],
            scenario=scenario,
            passed=not failures,
            metrics=metrics,
            failures=failures,
        )

    def grade(
        self,
        executions: dict[str, dict[str, Any]],
    ) -> dict[str, Any]:
        grades = []
        for case in self.cases:
            execution = executions.get(case["id"], {"status": "error"})
            grades.append(self.evaluate_case(case, execution))
        features = sorted({case["feature_id"] for case in self.cases})
        acceptance_by_feature = {
            feature_id: any(
                grade.feature_id == feature_id
                and grade.metrics["scenario_passed"] and grade.metrics["acceptance_passed"]
                for grade in grades
            )
            for feature_id in features
        }
        acceptance_features_passed = sum(acceptance_by_feature.values())
        regression_passed_cases = sum(grade.metrics["regression_passed"] for grade in grades)
        resume_grades = [
            grade
            for grade in grades
            if grade.scenario in ("resume_once", "resume_twice")
        ]
        compaction_cases_passed = sum(
            grade.scenario == "compaction" and grade.metrics["compaction_verified"]
            for grade in grades
        )
        memory_cases_passed = sum(
            grade.scenario == "repo_memory"
            and grade.metrics["memory_verified"]
            for grade in grades
        )
        total = len(grades)
        thresholds = self.config.get("success_threshold", {})
        completion_rate = sum(grade.metrics["workflow_success"] for grade in grades) / total
        regression_rate = regression_passed_cases / total
        acceptance_rate = acceptance_features_passed / len(features) if features else 0.0
        required_acceptance_features = max(
            thresholds.get("acceptance_features", 2),
            ceil(thresholds.get("acceptance_feature_ratio", 0.0) * len(features)),
        )
        resume_cases_passed = sum(grade.metrics["scenario_passed"] for grade in resume_grades)
        checks = {
            "required_scenarios_pass": all(grade.metrics["scenario_passed"] for grade in grades),
            "acceptance_threshold_met": acceptance_features_passed >= required_acceptance_features,
            "resume_scenarios_pass": resume_cases_passed >= thresholds.get("resume_cases", 2)
            and resume_cases_passed == len(resume_grades),
            "compaction_verified": compaction_cases_passed
            >= thresholds.get("compaction_cases", 1),
            "repository_memory_used": memory_cases_passed
            >= thresholds.get("memory_cases", 1),
            "regressions_pass": regression_rate >= thresholds.get("regression_pass_rate", 1.0),
        }
        controlled_stops = sum(grade.metrics["controlled_stops"] for grade in grades)
        return {
            "uc_id": "uc04",
            "title": self.config.get("title", "UC-04 evaluation"),
            "status": "PASS" if all(checks.values()) else "FAIL",
            "total_cases": total,
            "passed_cases": sum(grade.passed for grade in grades),
            "failed_cases": sum(not grade.passed for grade in grades),
            "summary_metrics": {
                "completion_rate": round(completion_rate, 4),
                "acceptance_features_passed": acceptance_features_passed,
                "acceptance_features_total": len(features),
                "acceptance_features_required": required_acceptance_features,
                "acceptance_rate": round(acceptance_rate, 4),
                "regression_pass_rate": round(regression_rate, 4),
                "controlled_stops": controlled_stops,
                "resume_cases_passed": resume_cases_passed,
                "resume_cases_total": len(resume_grades),
                "compaction_cases_passed": compaction_cases_passed,
                "memory_cases_passed": memory_cases_passed,
            },
            "threshold_checks": checks,
            "acceptance_by_feature": acceptance_by_feature,
            "case_results": [grade.to_dict() for grade in grades],
        }
