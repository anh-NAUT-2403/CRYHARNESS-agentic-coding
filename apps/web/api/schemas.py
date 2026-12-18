"""Validated chat input and conversion into an untrusted UC1 issue."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from harness.safety import redact_secret_values
from harness.safety.unified_diff import parse_unified_diff
from harness.schemas import IssueInput
from harness.schemas.approval import ApprovalDecisionType
from harness.schemas.review import ReviewReport, ReviewUserDecision
from harness.tools.patch import ApplyPatchArgs


class CodeReviewResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    status: Literal["approved", "awaiting_review_decision", "in_review", "error"]
    escalated: bool = False
    message: str = ""
    report: ReviewReport | None = None


class BugfixRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    triage_run_id: str = Field(min_length=1, max_length=80, pattern=r"^[A-Za-z0-9-]+$")


class BugfixDecision(BugfixRequest):
    decision: Literal["approve", "reject"]


class ReviewDecisionRequest(BaseModel):
    """Câu trả lời của người dùng cho finding review mâu thuẫn với yêu cầu (UC6)."""

    model_config = ConfigDict(extra="forbid")
    choice: ReviewUserDecision
    note: str = Field(default="", max_length=500)


class BugfixReviewChoice(BaseModel):
    """Quyết định của người dùng khi UC3 dừng ở review sau 2 vòng sửa (UC6)."""

    model_config = ConfigDict(extra="forbid")
    choice: Literal["accept", "reject"]


class ReviewRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    request_id: str = Field(min_length=1, max_length=80)
    decision: ApprovalDecisionType
    edited_arguments: ApplyPatchArgs | None = None
    reason: str = Field(default="", max_length=2000)
    instruction: str = Field(default="", max_length=2000)

    @model_validator(mode="after")
    def valid_edit(self):
        if (self.decision == ApprovalDecisionType.EDIT_AND_APPROVE) != (
            self.edited_arguments is not None
        ):
            raise ValueError("Chỉ gửi diff đã sửa khi chọn Sửa rồi duyệt.")
        if self.edited_arguments:
            if len(self.edited_arguments.patch) > 250_000:
                raise ValueError("Diff vượt giới hạn 250.000 ký tự.")
            try:
                parse_unified_diff(self.edited_arguments.patch)
            except (ValueError, SyntaxError) as exc:
                raise ValueError("Diff đã sửa phải có định dạng unified diff hợp lệ.") from exc
        return self


class UnitTestsRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    project_path: str = Field(min_length=1, max_length=4096)
    module: str = Field(min_length=1, max_length=4096)
    expected_behavior: str = Field(default="", max_length=6000)


class LogTriageRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    project_path: str = Field(min_length=1, max_length=4096)
    log_text: str = Field(min_length=1, max_length=500_000)


class FolderRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    path: str | None = Field(default=None, min_length=1, max_length=4096)


class ContextUploadRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    filename: str = Field(min_length=1, max_length=512)
    content_base64: str = Field(min_length=1, max_length=3_000_000)


class ProjectContextFileRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    project_path: str = Field(min_length=1, max_length=4096)
    file_path: str = Field(min_length=1, max_length=4096)


class ContextFile(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1, max_length=512)
    markdown: str = Field(min_length=1, max_length=25_000)


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=20_000)

    @field_validator("content")
    @classmethod
    def non_blank_content(cls, value):
        if not value.strip():
            raise ValueError("Lịch sử chứa nội dung rỗng.")
        return value.strip()


# Nhãn app.js đặt trước câu hỏi bổ sung của UC1 trong lịch sử chat.
CLARIFICATION_MARKER = "Câu hỏi bổ sung:"


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    message: str = Field(min_length=1, max_length=20_000)
    project_path: str | None = Field(default=None, min_length=1, max_length=4096)
    history: list[ChatMessage] = Field(default_factory=list, max_length=20)
    context_files: list[ContextFile] = Field(default_factory=list, max_length=10)
    working_set_files: list[str] = Field(default_factory=list, max_length=8)

    @field_validator("message")
    @classmethod
    def non_blank(cls, value):
        if not value.strip():
            raise ValueError("Hãy nhập nội dung issue.")
        return value.strip()

    @model_validator(mode="after")
    def bounded_conversation(self):
        if len(self._chat_text()) > 20_000:
            raise ValueError("Cuộc trò chuyện vượt 20.000 ký tự. Hãy bắt đầu issue mới.")
        if sum(len(item.markdown) for item in self.context_files) > 36_000:
            raise ValueError("Tổng dung lượng tệp ngữ cảnh vượt 36.000 ký tự.")
        for index, item in enumerate(self.history):
            if item.role != ("user" if index % 2 == 0 else "assistant"):
                raise ValueError("Lịch sử hội thoại không hợp lệ.")
        if len(self.history) % 2:
            raise ValueError("Lịch sử hội thoại chưa hoàn chỉnh.")
        return self

    def _chat_text(self):
        context = "\n\n".join(
            f"{'Người dùng' if item.role == 'user' else 'Trợ lý'}: {item.content}"
            for item in self.history
        )
        return f"{context}\n\nTin nhắn mới nhất của người dùng: {self.message}" if context else self.message

    def clarification_answered(self) -> bool:
        """Lượt trợ lý gần nhất là câu hỏi lại (ask_user) và tin nhắn này là câu trả lời."""
        last = self.history[-1] if self.history else None
        return bool(
            last and last.role == "assistant" and CLARIFICATION_MARKER in last.content
        )

    def _attachments_block(self):
        if not self.context_files:
            return ""
        blocks = [
            f"--- Ngữ cảnh tệp đính kèm: {item.name} ---\n{item.markdown}"
            for item in self.context_files
        ]
        return "\n\n" + "\n\n".join(blocks)

    def context(self):
        return self._chat_text() + self._attachments_block()

    def issue(self):
        return self._issue(self.context())

    def action_issue(self):
        earlier = "\n\n".join(item.content for item in self.history if item.role == "user")
        attachments = self._attachments_block()
        if not earlier:
            return self._issue(self.message + attachments)
        return self._issue(
            f"Yêu cầu hiện tại:\n{self.message}{attachments}\n\n"
            f"Tin nhắn trước của người dùng, chỉ tham chiếu nếu cùng yêu cầu:\n{earlier}"
        )

    def _issue(self, body: str):
        # All conversation text remains untrusted issue data for the existing UC1 guardrails.
        return IssueInput(
            title=redact_secret_values(self.message.splitlines()[0][:300]),
            body=redact_secret_values(body),
        )
