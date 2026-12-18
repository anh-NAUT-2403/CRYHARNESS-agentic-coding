"""Schema cho yêu cầu tính năng (feature request) và kế hoạch triển khai (UC-04).

Mô tả:
- `StepStatus`: trạng thái hợp lệ của từng bước trong kế hoạch.
- `TaskStatus`: trạng thái tổng thể của một task.
- `PlanStep`: một bước trong kế hoạch triển khai (tên + mô tả + trạng thái).
- `FeatureTask`: task đầy đủ — lưu mục tiêu, ràng buộc, tiêu chí chấp nhận, danh sách
  bước và trạng thái. Mỗi task có `task_id` riêng để tìm lại sau khi chương trình dừng.

Schema này là "hợp đồng" giữa agent và lớp lưu trữ: mọi ràng buộc (tên bước không rỗng,
chuyển trạng thái hợp lệ...) được kiểm ở đây để đảm bảo dữ liệu ghi xuống SQLite luôn hợp lệ.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from enum import StrEnum
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator

from .memory import ContextSummary
from .review import MAX_REVIEW_REVISIONS, ReviewReport, ReviewUserDecision

NonEmptyStr = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class FeatureStepResult(BaseModel):
    """Read-only agent proposal; the workflow journals it before applying the patch."""

    model_config = ConfigDict(extra="forbid")
    summary: NonEmptyStr
    patch: str = Field(default="", description="Raw unified diff for the current step.")
    explanation: str = ""
    test_targets: list[NonEmptyStr] = Field(default_factory=list)
    commands: list[NonEmptyStr] = Field(
        default_factory=list,
        description="Optional CLI commands to run inside Docker sandbox after applying patch.",
    )


class StepExecution(BaseModel):
    model_config = ConfigDict(extra="forbid")
    result: FeatureStepResult
    before: dict[str, str | None] = Field(default_factory=dict)
    after: dict[str, str | None] = Field(default_factory=dict)
    commands_done: int = 0
    command_checkpoint: str | None = None
    tests_passed: bool = False
    test_output: str = ""
    checkpoint: str | None = None


class StepStatus(StrEnum):
    """Trạng thái hợp lệ của một bước trong kế hoạch."""

    TODO = "todo"
    DOING = "doing"
    DONE = "done"
    FAILED = "failed"


class TaskStatus(StrEnum):
    """Trạng thái tổng thể của một task."""

    TODO = "todo"
    DOING = "doing"
    DONE = "done"
    FAILED = "failed"


# Tập hợp chuyển trạng thái hợp lệ cho từng bước
_VALID_STEP_TRANSITIONS: dict[StepStatus, frozenset[StepStatus]] = {
    StepStatus.TODO: frozenset({StepStatus.DOING}),
    StepStatus.DOING: frozenset({StepStatus.DONE, StepStatus.FAILED}),
    StepStatus.DONE: frozenset(),
    StepStatus.FAILED: frozenset({StepStatus.TODO}),  # cho phép retry
}

# Tập hợp chuyển trạng thái hợp lệ cho task
_VALID_TASK_TRANSITIONS: dict[TaskStatus, frozenset[TaskStatus]] = {
    TaskStatus.TODO: frozenset({TaskStatus.DOING}),
    TaskStatus.DOING: frozenset({TaskStatus.DONE, TaskStatus.FAILED}),
    TaskStatus.DONE: frozenset(),
    TaskStatus.FAILED: frozenset({TaskStatus.TODO}),  # cho phép retry
}


def validate_step_transition(current: StepStatus, next_status: StepStatus) -> bool:
    """Kiểm tra chuyển trạng thái bước có hợp lệ không."""
    return next_status in _VALID_STEP_TRANSITIONS.get(current, frozenset())


def validate_task_transition(current: TaskStatus, next_status: TaskStatus) -> bool:
    """Kiểm tra chuyển trạng thái task có hợp lệ không."""
    return next_status in _VALID_TASK_TRANSITIONS.get(current, frozenset())


class PlanStep(BaseModel):
    """Một bước trong kế hoạch triển khai tính năng."""

    model_config = ConfigDict(extra="forbid")

    name: NonEmptyStr = Field(description="Short name for this step.")
    description: str = Field(default="", description="Work and expected result for this step.")
    files: list[str] = Field(
        default_factory=list, description="Repository paths this step is allowed to change."
    )
    execution: StepExecution | None = None
    status: StepStatus = Field(
        default=StepStatus.TODO,
        description="Current status of the step.",
    )

    @field_validator("name")
    @classmethod
    def name_not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("Tên bước không được rỗng hoặc chỉ chứa khoảng trắng.")
        return v.strip()


class FeatureReviewState(BaseModel):
    model_config = ConfigDict(extra="forbid")

    diff_digest: str
    report: ReviewReport | None = None
    revisions: list[StepExecution] = Field(default_factory=list, max_length=MAX_REVIEW_REVISIONS)
    decision_message: str | None = None
    user_decision: ReviewUserDecision | None = None
    user_note: str = ""


class FeatureTask(BaseModel):
    """Task yêu cầu tính năng đầy đủ — schema lưu trữ bền vững qua SQLite (UC-04).

    Mỗi task có `task_id` riêng (UUID4) để tìm lại sau khi chương trình dừng.
    Các bước được lưu theo thứ tự; trạng thái từng bước được cập nhật độc lập.
    """

    model_config = ConfigDict(extra="forbid")

    task_id: str = Field(
        default_factory=lambda: str(uuid.uuid4()),
        description="UUID duy nhất định danh task; tự tạo nếu không truyền vào.",
    )
    title: NonEmptyStr = Field(description="Tiêu đề ngắn gọn của yêu cầu tính năng.")
    objective: NonEmptyStr = Field(description="Mục tiêu tổng thể cần đạt được.")
    constraints: list[str] = Field(
        default_factory=list,
        description="Danh sách ràng buộc hoặc giới hạn (kỹ thuật, kinh doanh...).",
    )
    acceptance_criteria: list[NonEmptyStr] = Field(
        default_factory=list,
        description="Tiêu chí chấp nhận — điều kiện để task được coi là hoàn thành.",
    )
    steps: list[PlanStep] = Field(
        default_factory=list,
        description="Danh sách các bước thực hiện theo thứ tự.",
    )
    status: TaskStatus = Field(
        default=TaskStatus.TODO,
        description="Trạng thái tổng thể của task.",
    )
    repo_src: str | None = None
    workspace_path: str | None = None
    request_json: str = ""
    checkpoint: str | None = None
    context_summary: ContextSummary | None = None
    regression_repair: StepExecution | None = None
    review: FeatureReviewState | None = None
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(UTC),
        description="Thời điểm tạo task (UTC).",
    )
    updated_at: datetime = Field(
        default_factory=lambda: datetime.now(UTC),
        description="Thời điểm cập nhật gần nhất (UTC).",
    )

    @field_validator("acceptance_criteria")
    @classmethod
    def criteria_not_empty_strings(cls, v: list[str]) -> list[str]:
        cleaned = [c.strip() for c in v]
        if any(not c for c in cleaned):
            raise ValueError("Tiêu chí chấp nhận không được chứa chuỗi rỗng.")
        return cleaned

    def with_status(self, new_status: TaskStatus) -> FeatureTask:
        """Trả về bản sao mới với trạng thái task đã cập nhật (kiểm tra chuyển trạng thái)."""
        if not validate_task_transition(self.status, new_status):
            raise ValueError(
                f"Chuyển trạng thái task không hợp lệ: {self.status!r} → {new_status!r}"
            )
        return self.model_copy(
            update={"status": new_status, "updated_at": datetime.now(UTC)}
        )

    def with_step_status(self, step_index: int, new_status: StepStatus) -> FeatureTask:
        """Trả về bản sao mới với trạng thái bước `step_index` đã cập nhật."""
        if step_index < 0 or step_index >= len(self.steps):
            raise IndexError(
                f"step_index {step_index} nằm ngoài danh sách bước (độ dài {len(self.steps)})."
            )
        current_step = self.steps[step_index]
        if not validate_step_transition(current_step.status, new_status):
            raise ValueError(
                f"Chuyển trạng thái bước {step_index} không hợp lệ: "
                f"{current_step.status!r} → {new_status!r}"
            )
        new_steps = list(self.steps)
        new_steps[step_index] = current_step.model_copy(update={"status": new_status})
        return self.model_copy(
            update={"steps": new_steps, "updated_at": datetime.now(UTC)}
        )

