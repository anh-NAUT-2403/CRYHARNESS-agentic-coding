import pytest
from pydantic import ValidationError

from harness.schemas import ContextSummary, FeatureStepResult, FeatureTask, PlanStep
from harness.schemas.feature import StepExecution, StepStatus, TaskStatus
from harness.state.compaction import CompactionPolicy, compact_task


@pytest.fixture
def task():
    return FeatureTask(
        title="Cart discounts",
        objective="Add cart discounts",
        constraints=["Preserve the public API"],
        status=TaskStatus.DOING,
        steps=[
            PlanStep(
                name="Confirm rounding behavior",
                status=StepStatus.DONE,
                execution=StepExecution(
                    result=FeatureStepResult(summary="Rounding behavior confirmed"),
                    checkpoint="step-0",
                    tests_passed=True,
                ),
            ),
            PlanStep(
                name="Implement rounding",
                status=StepStatus.DOING,
                execution=StepExecution(result=FeatureStepResult(summary="Proposed rounding")),
            ),
        ],
    )


@pytest.mark.parametrize("missing", ContextSummary.model_fields)
def test_summary_requires_all_six_sections(task, missing):
    summary = compact_task(task, [], CompactionPolicy(max_steps=1)).model_dump()
    del summary[missing]
    with pytest.raises(ValidationError, match=missing):
        ContextSummary.model_validate(summary)


@pytest.mark.parametrize("field", ["goal", "current_state", "next_step"])
def test_summary_rejects_blank_required_text(task, field):
    summary = compact_task(task, [], CompactionPolicy(max_steps=1)).model_dump()
    summary[field] = "   "
    with pytest.raises(ValidationError, match=field):
        ContextSummary.model_validate(summary)


def test_compaction_at_threshold_keeps_full_context(task):
    assert (
        compact_task(
            task, [{"message": "Checked"}], CompactionPolicy(max_steps=2, max_history_entries=1)
        )
        is None
    )


@pytest.mark.parametrize(
    ("policy", "history"),
    [
        (CompactionPolicy(max_steps=1), []),
        (CompactionPolicy(max_history_entries=1), [{"message": "Checked"}] * 2),
        (CompactionPolicy(max_chars=2_000), [{"message": "Long result " * 400}]),
    ],
)
def test_compaction_triggers_and_preserves_task_facts(task, policy, history):
    summary = compact_task(task, history, policy)
    assert summary.goal == task.objective
    assert summary.constraints == task.constraints
    assert summary.completed_steps == ["1. Confirm rounding behavior — Rounding behavior confirmed"]
    assert summary.current_state == "doing: 1/2 steps complete."
    assert summary.next_step == "Step 2. Implement rounding (doing)"
    assert summary.open_risks == ["Step 2. Implement rounding still needs passing checks."]
    assert task.context_summary is None
    assert task.steps[0].execution.checkpoint == "step-0"


def test_large_execution_evidence_triggers_compaction(task):
    task.steps[0].execution.test_output = "Verbose result " * 2_000
    assert compact_task(task, []).completed_steps


def test_saved_summary_is_refreshed_from_current_state(task):
    task.context_summary = compact_task(task, [], CompactionPolicy(max_chars=1))
    task.steps[1].execution.tests_passed = True
    task.steps[1].status = StepStatus.DONE
    restored = FeatureTask.model_validate_json(task.model_dump_json())
    assert restored.context_summary == task.context_summary
    refreshed = compact_task(restored, [])
    assert refreshed.next_step == "Run final regression checks."
    assert len(refreshed.completed_steps) == 2


def test_legacy_task_loads_without_summary(task):
    legacy = task.model_dump_json(exclude={"context_summary"})
    assert FeatureTask.model_validate_json(legacy).context_summary is None
