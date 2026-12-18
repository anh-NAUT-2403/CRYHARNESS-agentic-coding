from copy import deepcopy
from shutil import copytree

import pytest

from evals.graders.uc04_grader import UC04Grader
from evals.run import main
from evals.uc04_runner import FEATURE_ROOT, _local_pytest_runner, _run_case, _run_worker
from harness.llm import FakeLLM, OpenRouterClient, reply
from harness.llm.base import Message
from harness.workflows.feature import FeatureOutcome


@pytest.fixture
def completed_suite():
    grader = UC04Grader()
    executions = {}
    passing_test = {"passed": True, "total": 1, "passed_count": 1}
    for case in grader.cases:
        task = {
            "task_id": case["id"],
            "objective": "Implement fixture",
            "constraints": ["Preserve behavior"],
            "acceptance_criteria": ["Pass API tests"],
            "request_json": "{}",
            "status": "done",
            "steps": [
                {"status": "done", "execution": {
                    "checkpoint": f"step-{index}", "result": {"patch": f"patch {index}"},
                }}
                for index in range(4)
            ],
            "context_summary": {
                "goal": "Implement fixture",
                "constraints": ["Preserve behavior"],
                "completed_steps": ["step 1", "step 2", "step 3", "step 4"],
                "current_state": "done: 4/4 steps complete.",
                "open_risks": [],
                "next_step": "Task complete.",
            },
        }
        attempts = []
        start = 0
        stops = case.get("stop_after_steps", [])
        for attempt_index, end in enumerate([*stops, 4]):
            snapshot = deepcopy(task)
            events = []
            if start:
                events.append({
                    "kind": "feature.resume", "completed_steps": list(range(start)),
                    "next_step": start,
                })
            events.extend(
                {"kind": "feature.step.done", "step_index": index}
                for index in range(start, end)
            )
            if end in stops:
                events.append({"kind": "eval.controlled_stop", "completed_steps": end})
                snapshot["status"] = "doing"
            else:
                events += [
                    {"kind": "feature.tests", "stage": "regression", **passing_test},
                    {"kind": "agent.context.compacted", "method": "llm", "before": 100, "after": 50},
                    {"kind": "memory.loaded", "entries": 1},
                ]
            attempts.append({
                "process_id": attempt_index + 1, "events": events, "task": snapshot,
            })
            start = end
        executions[case["id"]] = {
            "task": task, "status": "success", "attempts": attempts,
            "acceptance": passing_test,
            "memory_acceptance": passing_test,
            "memory_prompt_contains_convention": True,
        }
    return grader, executions


def test_offline_resume_restarts_and_does_not_apply_duplicate_patches(tmp_path):
    grader = UC04Grader()
    case = next(case for case in grader.cases if case["scenario"] == "resume_once")
    execution = _run_case(case, mode="offline", provider_options={},
                          runner_fn=_local_pytest_runner, trace_dir=tmp_path)
    grade = grader.evaluate_case(case, execution)
    assert grade.passed, (grade.failures, execution)
    assert [attempt["status"] for attempt in execution["attempts"]] == [
        "controlled_stop", "success",
    ]
    assert len({attempt["process_id"] for attempt in execution["attempts"]}) == 2
    steps = execution["task"]["steps"]
    assert all(step["execution"]["result"]["patch"] for step in steps)
    assert {"bool_values.py", "parsing.py", "config_cli.py"} <= {
        name for step in steps for name in step["execution"]["after"]
    }


def test_grader_rejects_wrong_resume_position_duplicate_patch_and_lost_context(completed_suite):
    grader, executions = completed_suite
    case = next(case for case in grader.cases if case["scenario"] == "resume_once")
    execution = executions[case["id"]]
    first, second = execution["attempts"]
    second["events"][0].update(next_step=1, completed_steps=[0])
    second["process_id"] = first["process_id"]
    first["task"]["constraints"] = []
    steps = execution["task"]["steps"]
    steps[-1]["execution"]["result"]["patch"] = steps[0]["execution"]["result"]["patch"]
    failures = grader.evaluate_case(case, execution).failures
    assert set(failures) == {
        "UC04_RESUME_POSITION_MISMATCH",
        "UC04_RESUME_CONTEXT_CHANGED",
        "UC04_RESUME_DID_NOT_RESTART_PROCESS",
        "UC04_STEP_REPEATED_OR_SKIPPED",
    }


@pytest.mark.parametrize("missing", ["summary_field", "token_reduction", "memory_behavior"])
def test_suite_requires_compaction_and_memory_evidence(completed_suite, missing):
    grader, executions = completed_suite
    assert grader.grade(executions)["status"] == "PASS"
    if missing == "memory_behavior":
        case = next(case for case in grader.cases if case["scenario"] == "repo_memory")
        executions[case["id"]]["memory_acceptance"] = {"passed": False}
        failure = "UC04_REPOSITORY_MEMORY_NOT_USED"
    else:
        case = next(case for case in grader.cases if case["scenario"] == "compaction")
        execution = executions[case["id"]]
        if missing == "summary_field":
            del execution["task"]["context_summary"]["next_step"]
        else:
            event = next(event for event in execution["attempts"][0]["events"]
                         if event["kind"] == "agent.context.compacted")
            event["after"] = event["before"]
        failure = "UC04_COMPACTION_NOT_VERIFIED"
    assert failure in grader.evaluate_case(case, executions[case["id"]]).failures
    assert grader.grade(executions)["status"] == "FAIL"


def test_skipped_acceptance_and_incomplete_workflow_are_graded_separately(completed_suite):
    grader, executions = completed_suite
    case = next(case for case in grader.cases if case["scenario"] == "resume_once")
    execution = executions[case["id"]]
    execution["acceptance"] = {"passed": True, "total": 1, "passed_count": 0, "skipped": 1}
    result = grader.grade(executions)
    assert result["status"] == "PASS"  # Other two features meet the acceptance threshold.
    assert result["summary_metrics"]["acceptance_features_passed"] == 2
    assert grader.evaluate_case(case, execution).failures == ["UC04_ACCEPTANCE_FAILED"]
    end_to_end = next(case for case in grader.cases if case["scenario"] == "end_to_end")
    executions[end_to_end["id"]]["status"] = "error"
    assert grader.grade(executions)["status"] == "FAIL"


def test_list_uc04_cases_never_runs_the_suite(monkeypatch, capsys):
    def unexpected_run(**_kwargs):
        pytest.fail("Listing cases must not start the eval suite")

    monkeypatch.setattr("evals.uc04_runner.run_suite", unexpected_run)
    assert main(["--uc", "uc04", "--list"]) == 0
    assert len(capsys.readouterr().out.splitlines()) == 5


def test_recording_memory_prompt_keeps_deepseek_profile(monkeypatch, tmp_path):
    case = next(case for case in UC04Grader().cases if case["scenario"] == "repo_memory")
    fixtures = tmp_path / "external-fixtures"
    fixture = fixtures / case["feature_id"]
    copytree(FEATURE_ROOT / case["feature_id"], fixture)
    client = OpenRouterClient(model="deepseek/deepseek-v4.1-flash-1214", client=object())
    fake = FakeLLM([reply("offline")])
    monkeypatch.setattr(client, "complete", fake.complete)
    monkeypatch.setattr("evals.uc04_runner._live_llm", lambda **_options: client)

    def feature(_request, deps, *, task_id):
        assert isinstance(deps.llm, OpenRouterClient)
        assert deps.llm.is_deepseek_flash_1214
        assert deps.repo_src == fixture / "repo"
        deps.llm.complete([Message("user", case["memory"]["convention"])])
        return FeatureOutcome("success", "offline", task_id)

    monkeypatch.setattr("evals.uc04_runner.run_feature", feature)
    result = _run_worker(
        case, mode="live", provider_options={}, case_root=str(tmp_path),
        trace_dir=str(tmp_path), task_id="mock", attempt=1, stop_after=None,
        feature_root=str(fixtures),
    )
    assert result["memory_prompt_contains_convention"]
    assert len(fake.calls) == 1
