"""ToolRegistry: nơi agent tra và gọi tool, đã lọc theo scope.

Tool nằm ngoài scope được cấp thì KHÔNG có trong registry: không xuất hiện trong danh sách gửi
cho LLM, và gọi thử cũng chỉ nhận lỗi "unknown tool", y như tool không tồn tại.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from pydantic import ValidationError

from harness.schemas.tooling import validation_message

from .base import Scope, Tool, ToolResult, ToolSpec


class ToolRegistry:
    def __init__(self, tools: Iterable[Tool], allowed_scopes: Iterable[Scope] = (Scope.READ,)):
        scopes = frozenset(allowed_scopes)
        self._tools: dict[str, Tool] = {}
        for tool in tools:
            if tool.scope not in scopes:
                continue
            if tool.name in self._tools:
                raise ValueError(f"tool trùng tên: {tool.name}")
            self._tools[tool.name] = tool

    @property
    def names(self) -> list[str]:
        return sorted(self._tools)

    def specs(self) -> list[ToolSpec]:
        return [self._tools[name].spec() for name in self.names]

    def execute(self, name: str, raw_args: Any) -> ToolResult:
        tool = self._tools.get(name)
        if tool is None:
            available = ", ".join(self.names)
            return ToolResult.error(f"tool không tồn tại '{name}'. Các tool được cấp: {available}")
        if not isinstance(raw_args, dict):
            return ToolResult.error("tham số tool phải là JSON object")
        try:
            args = tool.input_model.model_validate(raw_args)
        except ValidationError as exc:
            return ToolResult.error(f"tham số không hợp lệ cho '{name}': {_short_errors(exc)}")
        try:
            return tool.run(args)
        except Exception as exc:  # tool hỏng không được làm sập vòng lặp agent
            return ToolResult.error(f"tool '{name}' gặp lỗi: {type(exc).__name__}: {exc}")


def _short_errors(exc: ValidationError) -> str:
    return "; ".join(
        f"{'.'.join(str(p) for p in e['loc']) or 'arguments'}: {validation_message(e)}"
        for e in exc.errors()
    )

