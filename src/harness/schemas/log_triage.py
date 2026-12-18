"""UC-08 output schemas: CI/test failure log triage report."""

from __future__ import annotations

from enum import Enum

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from harness.schemas.issue import NonEmptyStr


class FailureCategory(str, Enum):
    CODE_BUG = "code_bug"
    BAD_TEST = "bad_test"
    FLAKY_TEST = "flaky_test"
    ENVIRONMENT_DEPENDENCY = "environment_dependency"


class PastIncidentMatch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    incident_id: int
    error_signature: NonEmptyStr
    category: FailureCategory
    root_cause: NonEmptyStr
    recommended_action: NonEmptyStr
    match_reason: NonEmptyStr


def _trim_lists(data: Any, limits: dict[str, int]) -> Any:
    """Cắt bớt danh sách quá dài thay vì loại cả báo cáo (model hay liệt kê dư)."""
    if not isinstance(data, dict):
        return data
    trimmed = dict(data)
    for key, limit in limits.items():
        value = trimmed.get(key)
        if isinstance(value, list) and len(value) > limit:
            trimmed[key] = value[:limit]
    return trimmed


class FailureGroup(BaseModel):
    """Một nhóm lỗi phụ khi log có nhiều nguyên nhân độc lập."""

    model_config = ConfigDict(extra="forbid")

    category: FailureCategory
    root_cause: NonEmptyStr = Field(description="Nguyên nhân gốc của nhóm này (tiếng Việt).")
    affected_files: list[NonEmptyStr] = Field(default_factory=list, max_length=3)
    evidence_lines: list[NonEmptyStr] = Field(
        min_length=1, max_length=4, description="Dòng lỗi trích nguyên văn từ log rút gọn."
    )
    failing_tests: list[NonEmptyStr] = Field(default_factory=list, max_length=8)

    @model_validator(mode="before")
    @classmethod
    def _trim(cls, data: Any) -> Any:
        return _trim_lists(data, {"affected_files": 3, "evidence_lines": 4, "failing_tests": 8})


class LogTriageReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    category: FailureCategory
    root_cause: NonEmptyStr = Field(description="Giải thích ngắn gọn nguyên nhân gốc bằng tiếng Việt.")
    error_signature: NonEmptyStr = Field(description="Chữ ký lỗi chuẩn hoá dùng để đối chiếu bộ nhớ lỗi.")
    affected_files: list[NonEmptyStr] = Field(
        default_factory=list,
        max_length=5,
        description="Tối đa 5 tệp liên quan tồn tại trong repository.",
    )
    evidence_lines: list[NonEmptyStr] = Field(
        min_length=1,
        max_length=12,
        description="Các dòng lỗi gốc hoặc traceback trích từ log rút gọn.",
    )
    past_matches: list[PastIncidentMatch] = Field(
        default_factory=list,
        max_length=3,
        description="Chẩn đoán cũ tương tự đã từng gặp (nếu có).",
    )
    recommended_action: NonEmptyStr = Field(
        description="Hành động đề xuất; với flaky_test bắt buộc đề xuất chạy lại có kiểm soát."
    )
    rerun_command: str | None = Field(
        default=None,
        description="Lệnh pytest chạy lại có kiểm soát khi category là flaky_test.",
    )
    other_groups: list[FailureGroup] = Field(
        default_factory=list,
        max_length=4,
        description=(
            "Các nhóm lỗi độc lập KHÁC nhóm chính ở trên (log có nhiều nguyên nhân). "
            "Để trống nếu chỉ có một nhóm. Không nộp nhiều báo cáo."
        ),
    )

    @model_validator(mode="before")
    @classmethod
    def _trim(cls, data: Any) -> Any:
        return _trim_lists(
            data, {"affected_files": 5, "evidence_lines": 12, "past_matches": 3, "other_groups": 4}
        )
