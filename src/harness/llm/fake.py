"""FakeLLM: model giả chạy theo kịch bản, để test offline và tái hiện lỗi chính xác.

    llm = FakeLLM([
        reply_tools(tool_call("read_file", path="a.py")),
        reply_tools(tool_call("submit_ticket", type="bug", ...)),
    ])

Mỗi lần `complete` lấy phản hồi kế tiếp trong kịch bản. Hết kịch bản thì ném FakeLLMExhausted
(để test biết agent gọi model nhiều hơn dự kiến).
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

from harness.schemas.tooling import ToolSpec

from .base import LLMResponse, Message, Pricing, ToolCall, Usage

ScriptItem = LLMResponse | Callable[[list[Message]], LLMResponse]

_ids = itertools.count(1)
DEFAULT_USAGE = Usage(100, 20)


class FakeLLMExhausted(AssertionError):
    pass


@dataclass
class CallRecord:
    messages: list[Message]
    tools: list[ToolSpec] | None


class FakeLLM:
    def __init__(
        self,
        script: Iterable[ScriptItem],
        usage: Usage = DEFAULT_USAGE,
        pricing: Pricing | None = None,
    ) -> None:
        self._script = list(script)
        self._usage = usage
        self._pricing = pricing
        self.calls: list[CallRecord] = []

    def complete(
        self, messages: list[Message], tools: list[ToolSpec] | None = None
    ) -> LLMResponse:
        self.calls.append(CallRecord(list(messages), tools))
        if len(self.calls) > len(self._script):
            raise FakeLLMExhausted(f"kịch bản chỉ có {len(self._script)} phản hồi")
        item = self._script[len(self.calls) - 1]
        resp = item(messages) if callable(item) else item
        if self._pricing and resp.cost_usd is None:
            resp = LLMResponse(
                resp.message, resp.usage, resp.stop_reason, self._pricing.cost(resp.usage)
            )
        return resp

    @property
    def remaining(self) -> int:
        return len(self._script) - len(self.calls)


def tool_call(name: str, call_id: str | None = None, /, **arguments: Any) -> ToolCall:
    return ToolCall(call_id or f"call_{next(_ids)}", name, arguments)


def reply(text: str, usage: Usage = DEFAULT_USAGE) -> LLMResponse:
    return LLMResponse(Message("assistant", text), usage, "end_turn")


def reply_tools(
    *calls: ToolCall, text: str = "", usage: Usage = DEFAULT_USAGE
) -> LLMResponse:
    return LLMResponse(Message("assistant", text, list(calls)), usage, "tool_use")

