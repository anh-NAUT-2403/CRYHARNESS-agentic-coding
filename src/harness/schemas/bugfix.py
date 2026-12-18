"""Structured submissions shared by UC-03 agents and its future workflow."""

from pathlib import PurePosixPath
from typing import Annotated, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, model_validator

from .issue import NonEmptyStr


def _relative_file(value: str) -> str:
    path = PurePosixPath(value)
    if (
        path.is_absolute()
        or ".." in path.parts
        or not path.parts
        or any(char in value for char in ("\\", ":", "\x00"))
        or value.startswith("~")
    ):
        raise ValueError("Dùng đường dẫn tệp tương đối trong repo.")
    return value


RepoFile = Annotated[NonEmptyStr, AfterValidator(_relative_file)]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ReproduceResult(_Strict):
    status: Literal["completed", "blocked"] = "completed"
    blocked_reason: NonEmptyStr | None = None
    failing_tests: list[NonEmptyStr]
    relevant_tests: list[NonEmptyStr]
    relevance_reason: NonEmptyStr | None
    summary: NonEmptyStr

    @model_validator(mode="after")
    def validate_status(self) -> "ReproduceResult":
        if (self.status == "blocked") != (self.blocked_reason is not None):
            raise ValueError("Chỉ điền blocked_reason khi status là blocked.")
        if self.status == "completed" and (not self.relevant_tests or not self.relevance_reason):
            raise ValueError("Trạng thái completed cần relevant_tests và relevance_reason.")
        if self.relevance_reason is not None and not self.relevant_tests:
            raise ValueError("Điền ít nhất một relevant_tests khi có relevance_reason.")
        return self


class CodeLocation(_Strict):
    file: RepoFile
    line: int = Field(ge=1, strict=True)
    reason: NonEmptyStr


class LocalizeResult(_Strict):
    locations: list[CodeLocation]
    summary: NonEmptyStr


class PlanResult(_Strict):
    hypothesis: NonEmptyStr
    steps: list[NonEmptyStr] = Field(min_length=1)


class PatchResult(_Strict):
    changed_files: list[RepoFile]
    summary: NonEmptyStr


class DiagnoseResult(PlanResult):
    locations: list[CodeLocation]
    summary: NonEmptyStr
