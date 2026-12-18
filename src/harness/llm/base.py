"""Giao diện chung với model: kiểu message, tool call, usage và `LLMClient` (Protocol).

Phần còn lại của hệ thống chỉ biết các kiểu này, không biết nhà cung cấp nào đứng sau.
Muốn đổi model/nhà cung cấp chỉ cần viết một lớp mới thoả `LLMClient`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

from harness.schemas.tooling import ToolSpec

Role = Literal["system", "user", "assistant", "tool"]


class LLMError(Exception):
    """Lỗi khi gọi model (mạng, xác thực, rate limit...). Message an toàn để hiển thị."""


class LLMConfigError(LLMError):
    """Thiếu cấu hình (ví dụ chưa đặt ANTHROPIC_API_KEY)."""


class LLMTimeoutError(LLMError):
    """The model request reached its deadline."""


class LLMEndpointUnavailableError(LLMError):
    """No endpoint can serve the request right now (HTTP 404 'No endpoints found' / 503).

    With strict provider routing this is usually transient, so gateways may retry it.
    """


class LLMRateLimitError(LLMError):
    """HTTP 429: nhà cung cấp tạm từ chối vì gọi dồn dập; thường hết sau vài giây nên thử lại."""


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class Message:
    role: Role
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)  # chỉ dùng cho role="assistant"
    tool_call_id: str | None = None  # chỉ dùng cho role="tool": trả lời tool call nào
    reasoning_details: Any = None  # chỉ dùng cho role="assistant" khi provider trả reasoning_details


@dataclass(frozen=True)
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cached_input_tokens: int = 0

    @property
    def total(self) -> int:
        return self.input_tokens + self.output_tokens

    def __add__(self, other: Usage) -> Usage:
        return Usage(
            self.input_tokens + other.input_tokens,
            self.output_tokens + other.output_tokens,
            self.cached_input_tokens + other.cached_input_tokens,
        )


class ToolArgumentsError(LLMError):
    """A billed response whose tool arguments could not be decoded safely."""

    def __init__(
        self, message: str, usage: Usage, cost_usd: float | None, *, tool_name: str | None = None
    ) -> None:
        super().__init__(message)
        self.usage = usage
        self.cost_usd = cost_usd
        self.tool_name = tool_name
        self.context_tokens: dict[str, int] | None = None
        self.context_contents: dict[str, Any] | None = None


class OutputLimitError(ToolArgumentsError):
    """A billed completion was truncated before it could be used."""


@dataclass(frozen=True)
class Pricing:
    """Giá theo USD cho 1 triệu token. Không đặt sẵn: giá do người dùng khai báo."""

    input_per_mtok: float
    output_per_mtok: float

    def cost(self, usage: Usage) -> float:
        return (
            usage.input_tokens * self.input_per_mtok + usage.output_tokens * self.output_per_mtok
        ) / 1_000_000


@dataclass(frozen=True)
class LLMResponse:
    message: Message
    usage: Usage = field(default_factory=Usage)
    stop_reason: str | None = None
    cost_usd: float | None = None
    context_tokens: dict[str, int] | None = None
    context_contents: dict[str, Any] | None = None


class LLMClient(Protocol):
    def complete(
        self, messages: list[Message], tools: list[ToolSpec] | None = None
    ) -> LLMResponse: ...
