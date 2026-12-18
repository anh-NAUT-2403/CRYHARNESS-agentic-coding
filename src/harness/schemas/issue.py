"""Schema của UC-01.

- `IssueInput`: issue người dùng đưa vào (tiêu đề + nội dung tự do).
- `TicketDraft`: phần LLM điền. Không có `route` và `warnings`: route do code tính từ `type` và
  `missing_info`, `warnings` do hệ thống ghi. Không bắt LLM đoán một trường máy móc.
- `IssueTicket`: phiếu hoàn chỉnh, đầu ra của UC-01 (= TicketDraft + route + warnings).

Schema là "hợp đồng" giữa LLM và phần còn lại của hệ thống. Mọi ràng buộc của đề tài
(≤5 file, ≥1 tiêu chí chấp nhận, missing_info -> ask_user...) được kiểm ở đây, nên một ticket
đã tạo được thì chắc chắn hợp lệ. LLM trả sai thì lỗi validate được đưa lại cho nó tự sửa.
"""

from __future__ import annotations

from collections.abc import Iterable
from enum import StrEnum
from pathlib import PurePosixPath
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator, model_validator

NonEmptyStr = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]

MAX_AFFECTED_FILES = 5


class IssueType(StrEnum):
    BUG = "bug"
    FEATURE = "feature"
    REFACTOR = "refactor"
    DOCS = "docs"
    QUESTION = "question"
    INVALID = "invalid"


class Priority(StrEnum):
    P0 = "P0"
    P1 = "P1"
    P2 = "P2"
    P3 = "P3"


class Route(StrEnum):
    ANSWER = "answer"
    FIX = "fix"
    IMPLEMENT = "implement"
    ASK_USER = "ask_user"
    REJECT = "reject"


_ROUTE_BY_TYPE = {
    IssueType.BUG: Route.FIX,
    IssueType.FEATURE: Route.IMPLEMENT,
    IssueType.REFACTOR: Route.IMPLEMENT,
    IssueType.DOCS: Route.IMPLEMENT,
    IssueType.QUESTION: Route.ANSWER,
    IssueType.INVALID: Route.REJECT,
}


def derive_route(issue_type: IssueType, missing_info: list[str]) -> Route:
    """Quyết định nhánh xử lý. Do code quyết định, không để LLM tự chọn.

    Thiếu thông tin thì luôn hỏi lại người dùng, bất kể loại issue.
    """
    if missing_info:
        return Route.ASK_USER
    return _ROUTE_BY_TYPE[issue_type]


class IssueInput(BaseModel):
    """Issue đầu vào. Nội dung do người dùng viết: KHÔNG TIN CẬY."""

    title: NonEmptyStr
    body: str = ""


class TicketFields(BaseModel):
    """Các trường chung của draft và ticket hoàn chỉnh, cùng các ràng buộc."""

    model_config = ConfigDict(extra="forbid")  # LLM bịa thêm trường -> lỗi, không âm thầm bỏ

    type: IssueType
    priority: Priority
    priority_reason: NonEmptyStr
    summary: str = ""  # một câu tóm tắt; bắt buộc khi type=invalid (làm lý do từ chối)
    affected_files: list[NonEmptyStr] = []
    reproduction_steps: list[NonEmptyStr] = []
    acceptance_criteria: list[NonEmptyStr]
    missing_info: list[NonEmptyStr] = []
    clarifying_questions: list[NonEmptyStr] = []

    @field_validator("summary")
    @classmethod
    def _strip_summary(cls, value: str) -> str:
        return value.strip()

    @field_validator("affected_files")
    @classmethod
    def _check_files(cls, files: list[str]) -> list[str]:
        if len(files) > MAX_AFFECTED_FILES:
            raise ValueError(f"tối đa {MAX_AFFECTED_FILES} file, nhận {len(files)}")
        if len(set(files)) != len(files):
            raise ValueError("affected_files có đường dẫn trùng")
        for f in files:
            p = PurePosixPath(f)
            if p.is_absolute() or ".." in p.parts:
                raise ValueError(f"'{f}' phải là đường dẫn tương đối, nằm trong repo")
        return files

    @field_validator("acceptance_criteria")
    @classmethod
    def _need_criteria(cls, items: list[str]) -> list[str]:
        if not items:
            raise ValueError("cần ít nhất 1 tiêu chí chấp nhận kiểm thử được")
        return items

    @model_validator(mode="after")
    def _check_fields_consistency(self) -> TicketFields:
        if self.missing_info and not self.clarifying_questions:
            raise ValueError("missing_info khác rỗng thì phải có clarifying_questions cụ thể")
        if self.type is IssueType.INVALID and not self.summary:
            raise ValueError("type='invalid' thì phải có summary giải thích vì sao từ chối")
        return self


class IssueTicket(TicketFields):
    route: Route
    # Hệ thống (không phải LLM) ghi vào: đường dẫn bị loại, nghi ngờ injection...
    warnings: list[str] = []

    @model_validator(mode="after")
    def _check_route(self) -> IssueTicket:
        expected = derive_route(self.type, self.missing_info)
        if self.route != expected:
            raise ValueError(
                f"route='{self.route}' không khớp: type='{self.type}', "
                f"missing_info {'có' if self.missing_info else 'rỗng'} -> phải là '{expected}'"
            )
        return self


class TicketDraft(TicketFields):
    """Phần LLM điền. `to_ticket` bổ sung route (do code tính) và warnings."""

    repair_requested: bool = Field(
        default=False, description="Whether the user explicitly asks to change code to fix a bug."
    )

    def to_ticket(
        self, *, affected_files: list[str] | None = None, warnings: Iterable[str] = ()
    ) -> IssueTicket:
        data = self.model_dump(exclude={"repair_requested"})
        if affected_files is not None:
            data["affected_files"] = affected_files
        return IssueTicket(
            **data,
            route=derive_route(self.type, self.missing_info),
            warnings=list(warnings),
        )

