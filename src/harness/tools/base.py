"""Nền tảng cho tool: một tool = tên + mô tả + schema tham số + scope + hàm chạy.

Quy ước quan trọng: tool KHÔNG ném exception cho lỗi thường gặp (file không có, tham số sai,
đường dẫn bị chặn). Nó trả `ToolResult(ok=False, ...)` để LLM đọc được lỗi và tự điều chỉnh.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, ClassVar

from pydantic import BaseModel

from harness.schemas.tooling import ToolSpec, json_schema_for


class Scope(StrEnum):
    READ = "read"
    WRITE = "write"
    EXEC = "exec"


@dataclass(frozen=True)
class ToolResult:
    ok: bool
    content: str
    truncated: bool = False
    retryable: bool = True

    @classmethod
    def success(cls, content: str, truncated: bool = False) -> ToolResult:
        return cls(True, content, truncated)

    @classmethod
    def error(cls, message: str, *, retryable: bool = True) -> ToolResult:
        return cls(False, f"ERROR: {message}", retryable=retryable)


class Tool(ABC):
    name: ClassVar[str]
    description: ClassVar[str]
    scope: ClassVar[Scope]
    input_model: ClassVar[type[BaseModel]]

    @abstractmethod
    def run(self, args: Any) -> ToolResult: ...

    @classmethod
    def spec(cls) -> ToolSpec:
        return ToolSpec(cls.name, cls.description, json_schema_for(cls.input_model))
