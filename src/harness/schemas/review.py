"""Schema của UC-06 (Code Review): ReviewFinding, ReviewReport và các enum/validator liên quan.

Schema là hợp đồng nghiêm ngặt giữa reviewer agent (LLM) và hệ thống:
- Từ chối mọi trường thừa (`extra="forbid"`).
- Ràng buộc `severity`, `rule`, `verdict` theo enum cố định.
- Ràng buộc `file` và `checked_files` phải là đường dẫn tương đối hợp lệ trong repo.
- Ràng buộc `line` (và `end_line` nếu có) là số nguyên dương `>= 1` hợp lệ.
"""

from __future__ import annotations

from enum import StrEnum
from pathlib import PurePosixPath
from typing import Annotated

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from .issue import NonEmptyStr

MAX_REVIEW_REVISIONS = 2


def _relative_repo_file(value: str) -> str:
    """Kiểm tra đường dẫn tệp phải là đường dẫn POSIX tương đối, thuộc phạm vi repo."""
    if (
        any(char in value for char in ("\\", ":", "\x00"))
        or value.startswith("~")
        or value.endswith("/")
    ):
        raise ValueError("Đường dẫn tệp phải nằm trong repo và ở dạng tương đối POSIX.")
    parts_raw = value.split("/")
    if any(part in ("", ".", "..") for part in parts_raw):
        raise ValueError("Đường dẫn tệp không hợp lệ hoặc vượt ra ngoài repo.")
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or not path.parts:
        raise ValueError("Đường dẫn tệp phải là đường dẫn tương đối thuộc repo.")
    return value


ReviewRepoFile = Annotated[NonEmptyStr, AfterValidator(_relative_repo_file)]


class ReviewSeverity(StrEnum):
    """Mức độ nghiêm trọng của finding trong code review."""

    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class ReviewRule(StrEnum):
    """Nhóm quy tắc kiểm tra chuẩn cho UC-06."""

    CONVENTION = "convention"
    LOGIC = "logic"
    EDGE_CASE = "edge_case"
    SECURITY = "security"
    MISSING_TEST = "missing_test"


class ReviewVerdict(StrEnum):
    """Kết luận tổng thể của phiên code review."""

    APPROVE = "approve"
    REQUEST_CHANGES = "request_changes"


class _StrictReviewModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ReviewFinding(_StrictReviewModel):
    """Một phát hiện cụ thể trong diff hoặc mã nguồn liên quan."""

    file: ReviewRepoFile
    line: int = Field(ge=1, strict=True)
    end_line: int | None = Field(default=None, ge=1, strict=True)
    severity: ReviewSeverity
    rule: ReviewRule
    message: NonEmptyStr
    suggestion: NonEmptyStr
    evidence: str = ""
    user_question: str = Field(
        default="",
        max_length=300,
        description=(
            "Only when this finding contradicts an explicit user requirement (e.g. the user "
            "demanded a camelCase name that AGENTS.md forbids): one short question for the user. "
            "Leave empty for ordinary findings."
        ),
    )

    @field_validator("evidence")
    @classmethod
    def _strip_evidence(cls, value: str) -> str:
        return value.strip()

    @model_validator(mode="after")
    def _check_line_range(self) -> ReviewFinding:
        if self.end_line is not None and self.end_line < self.line:
            raise ValueError("end_line phải lớn hơn hoặc bằng line.")
        return self


class ReviewUserDecision(StrEnum):
    """Lựa chọn của người dùng cho finding mâu thuẫn với yêu cầu."""

    KEEP_REQUEST = "keep_request"
    FOLLOW_REVIEW = "follow_review"


class ReviewReport(_StrictReviewModel):
    """Báo cáo code review có cấu trúc do reviewer agent nộp."""

    verdict: ReviewVerdict
    summary: NonEmptyStr
    findings: list[ReviewFinding] = Field(default_factory=list)
    checked_files: list[ReviewRepoFile] = Field(default_factory=list)

    @field_validator("checked_files")
    @classmethod
    def _unique_checked_files(cls, files: list[str]) -> list[str]:
        if len(set(files)) != len(files):
            raise ValueError("checked_files có đường dẫn trùng lặp.")
        return files

    @model_validator(mode="after")
    def _check_verdict_consistency(self) -> ReviewReport:
        has_blocking = any(
            finding.severity in (ReviewSeverity.CRITICAL, ReviewSeverity.HIGH)
            for finding in self.findings
        )
        if self.verdict is ReviewVerdict.APPROVE and has_blocking:
            raise ValueError(
                "Không thể đặt verdict='approve' khi còn finding mức critical hoặc high."
            )
        if self.verdict is ReviewVerdict.REQUEST_CHANGES and not self.findings:
            raise ValueError("verdict='request_changes' yêu cầu ít nhất một finding.")
        return self
