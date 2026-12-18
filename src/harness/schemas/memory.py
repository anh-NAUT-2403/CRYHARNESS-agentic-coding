"""Validated UC-04 summaries and repository conventions."""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from harness.safety.injection import scan
from harness.safety.redaction import redact_secret_values

from .issue import NonEmptyStr

_SENSITIVE = re.compile(
    r"\b(?:gh[pousr]_\w+|github_pat_\w+|(?:AKIA|ASIA)[A-Z0-9]{16}|"
    r"sk-[\w-]{8,}|Bearer\s+\S+|[\w.+-]+@[\w.-]+\.[a-z]{2,})|"
    r"-----BEGIN [A-Z ]*(?:PRIVATE KEY|CERTIFICATE)-----|"
    r"\b[\w.-]*(?:password|passwd|token|secret|credential|api[_-]?key)[\w.-]*"
    r"[\"']?\s*[:=]\s*\S+",
    re.IGNORECASE,
)


class ContextSummary(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    goal: NonEmptyStr
    constraints: list[NonEmptyStr]
    completed_steps: list[NonEmptyStr]
    current_state: NonEmptyStr
    open_risks: list[NonEmptyStr]
    next_step: NonEmptyStr

    @field_validator("goal", "current_state", "next_step")
    @classmethod
    def redact_text(cls, value: str) -> str:
        return redact_secret_values(value)

    @field_validator("constraints", "completed_steps", "open_risks")
    @classmethod
    def redact_items(cls, value: list[str]) -> list[str]:
        return [redact_secret_values(item) for item in value]


class MemoryEntry(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    key: str = Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,79}$")
    category: Literal["testing", "naming", "tooling", "architecture"]
    convention: NonEmptyStr = Field(max_length=2000)

    @field_validator("key", "convention")
    @classmethod
    def reject_sensitive(cls, value: str) -> str:
        if (
            redact_secret_values(value) != value
            or _SENSITIVE.search(value)
            or scan(value)
            or "[REDACTED" in value.upper()
        ):
            raise ValueError("Memory accepts non-sensitive repository conventions only")
        return value
