"""Kiểm thử schema FeatureTask và PlanStep (UC-04 phase 1 - Thiện).

Bao gồm:
- Tạo PlanStep và FeatureTask hợp lệ.
- Từ chối trạng thái bước không hợp lệ (chuyển trạng thái sai quy tắc).
- Từ chối trạng thái task không hợp lệ.
- Từ chối tên bước rỗng.
- Từ chối tiêu chí chấp nhận chứa chuỗi rỗng.
- Kiểm tra task_id tự sinh UUID khi không truyền vào.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from harness.schemas.feature import (
    FeatureTask,
    PlanStep,
    StepStatus,
    TaskStatus,
    validate_step_transition,
    validate_task_transition,
)

# ==============================================================================
# 1. PlanStep
# ==============================================================================


def test_plan_step_default_status():
    step = PlanStep(name="Phân tích yêu cầu")
    assert step.status == StepStatus.TODO


def test_plan_step_rejects_empty_name():
    with pytest.raises(ValidationError):
        PlanStep(name="")


def test_plan_step_rejects_blank_name():
    with pytest.raises(ValidationError):
        PlanStep(name="   ")


def test_plan_step_valid_statuses():
    for s in StepStatus:
        step = PlanStep(name="Bước test", status=s)
        assert step.status == s


def test_plan_step_rejects_invalid_status():
    with pytest.raises(ValidationError):
        PlanStep(name="Bước test", status="invalid_status")  # type: ignore[arg-type]


# ==============================================================================
# 2. StepStatus transitions
# ==============================================================================


def test_step_transition_todo_to_doing():
    assert validate_step_transition(StepStatus.TODO, StepStatus.DOING) is True


def test_step_transition_doing_to_done():
    assert validate_step_transition(StepStatus.DOING, StepStatus.DONE) is True


def test_step_transition_doing_to_failed():
    assert validate_step_transition(StepStatus.DOING, StepStatus.FAILED) is True


def test_step_transition_failed_to_todo_retry():
    assert validate_step_transition(StepStatus.FAILED, StepStatus.TODO) is True


def test_step_transition_todo_to_done_invalid():
    assert validate_step_transition(StepStatus.TODO, StepStatus.DONE) is False


def test_step_transition_done_to_anything_invalid():
    for target in StepStatus:
        assert validate_step_transition(StepStatus.DONE, target) is False


def test_step_transition_todo_to_failed_invalid():
    assert validate_step_transition(StepStatus.TODO, StepStatus.FAILED) is False


# ==============================================================================
# 3. TaskStatus transitions
# ==============================================================================


def test_task_transition_todo_to_doing():
    assert validate_task_transition(TaskStatus.TODO, TaskStatus.DOING) is True


def test_task_transition_doing_to_done():
    assert validate_task_transition(TaskStatus.DOING, TaskStatus.DONE) is True


def test_task_transition_doing_to_failed():
    assert validate_task_transition(TaskStatus.DOING, TaskStatus.FAILED) is True


def test_task_transition_done_to_anything_invalid():
    for target in TaskStatus:
        assert validate_task_transition(TaskStatus.DONE, target) is False


# ==============================================================================
# 4. FeatureTask
# ==============================================================================


def test_feature_task_auto_generates_task_id():
    task = FeatureTask(title="Thêm tính năng X", objective="Mục tiêu Y")
    assert task.task_id  # không rỗng
    assert len(task.task_id) == 36  # UUID4 format


def test_feature_task_unique_ids():
    t1 = FeatureTask(title="Task 1", objective="Obj 1")
    t2 = FeatureTask(title="Task 2", objective="Obj 2")
    assert t1.task_id != t2.task_id


def test_feature_task_custom_task_id():
    task = FeatureTask(task_id="my-custom-id", title="T", objective="O")
    assert task.task_id == "my-custom-id"


def test_feature_task_rejects_empty_title():
    with pytest.raises(ValidationError):
        FeatureTask(title="", objective="Mục tiêu")


def test_feature_task_rejects_blank_objective():
    with pytest.raises(ValidationError):
        FeatureTask(title="Tiêu đề", objective="   ")


def test_feature_task_rejects_empty_acceptance_criteria():
    with pytest.raises(ValidationError):
        FeatureTask(
            title="T",
            objective="O",
            acceptance_criteria=["Tiêu chí hợp lệ", ""],
        )


def test_feature_task_with_steps():
    task = FeatureTask(
        title="Tính năng mới",
        objective="Làm X",
        steps=[
            PlanStep(name="Bước 1"),
            PlanStep(name="Bước 2"),
        ],
    )
    assert len(task.steps) == 2
    assert task.steps[0].status == StepStatus.TODO


def test_feature_task_with_status_transitions():
    task = FeatureTask(title="T", objective="O")
    task2 = task.with_status(TaskStatus.DOING)
    assert task2.status == TaskStatus.DOING
    assert task.status == TaskStatus.TODO  # immutable — bản gốc không đổi


def test_feature_task_invalid_status_transition_raises():
    task = FeatureTask(title="T", objective="O")
    with pytest.raises(ValueError, match="không hợp lệ"):
        task.with_status(TaskStatus.DONE)  # todo → done không được phép


def test_feature_task_with_step_status():
    task = FeatureTask(
        title="T",
        objective="O",
        steps=[PlanStep(name="Phân tích"), PlanStep(name="Triển khai")],
    )
    updated = task.with_step_status(0, StepStatus.DOING)
    assert updated.steps[0].status == StepStatus.DOING
    assert task.steps[0].status == StepStatus.TODO  # bản gốc không đổi


def test_feature_task_step_status_invalid_transition_raises():
    task = FeatureTask(
        title="T",
        objective="O",
        steps=[PlanStep(name="Bước A")],
    )
    with pytest.raises(ValueError, match="không hợp lệ"):
        task.with_step_status(0, StepStatus.DONE)  # todo → done không được phép


def test_feature_task_step_index_out_of_range():
    task = FeatureTask(title="T", objective="O", steps=[PlanStep(name="B")])
    with pytest.raises(IndexError):
        task.with_step_status(99, StepStatus.DOING)

