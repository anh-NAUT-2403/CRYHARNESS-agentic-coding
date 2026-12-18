"""Adapter cho Anthropic Messages API: đổi qua lại giữa kiểu của ta và kiểu của SDK.
Hỗ trợ cả Anthropic trực tiếp và OpenRouter (Anthropic endpoint).
"""

from __future__ import annotations

import math
import os
from typing import Any

import anthropic

from harness.schemas.tooling import ToolSpec

from .base import (
    LLMConfigError,
    LLMError,
    LLMResponse,
    LLMTimeoutError,
    Message,
    Pricing,
    ToolCall,
    Usage,
)

MODEL_ENV = "ANTHROPIC_MODEL"


def to_anthropic_messages(messages: list[Message]) -> tuple[str, list[dict[str, Any]]]:
    """Trả về (system, messages) theo định dạng Anthropic.

    - system tách riêng, ghép từ các message role="system"
    - message role="tool" thành khối `tool_result` trong một message `user`;
      nhiều tool result liên tiếp được gộp chung một message
    """
    system_parts: list[str] = []
    out: list[dict[str, Any]] = []
    for msg in messages:
        if msg.role == "system":
            system_parts.append(msg.content)
        elif msg.role == "user":
            block = {"type": "text", "text": msg.content}
            if out and out[-1]["role"] == "user":
                out[-1]["content"].append(block)
            else:
                out.append({"role": "user", "content": [block]})
        elif msg.role == "assistant":
            blocks: list[dict[str, Any]] = []
            if msg.content:
                blocks.append({"type": "text", "text": msg.content})
            for call in msg.tool_calls:
                blocks.append(
                    {"type": "tool_use", "id": call.id, "name": call.name, "input": call.arguments}
                )
            blocks = blocks or [{"type": "text", "text": "(empty)"}]
            out.append({"role": "assistant", "content": blocks})
        elif msg.role == "tool":
            block = {
                "type": "tool_result",
                "tool_use_id": msg.tool_call_id,
                "content": msg.content or "(empty)",
            }
            if (
                out
                and out[-1]["role"] == "user"
                and all(b["type"] == "tool_result" for b in out[-1]["content"])
            ):
                out[-1]["content"].append(block)
            else:
                out.append({"role": "user", "content": [block]})
    return "\n\n".join(system_parts), out


def to_anthropic_tools(tools: list[ToolSpec] | None) -> list[dict[str, Any]]:
    return [
        {"name": t.name, "description": t.description, "input_schema": t.input_schema}
        for t in tools or []
    ]


def from_anthropic_response(resp: Any, pricing: Pricing | None = None) -> LLMResponse:
    text_parts: list[str] = []
    calls: list[ToolCall] = []
    for block in resp.content:
        if block.type == "text":
            text_parts.append(block.text)
        elif block.type == "tool_use":
            calls.append(ToolCall(block.id, block.name, dict(block.input)))
    cached = getattr(resp.usage, "cache_read_input_tokens", 0) or 0
    created = getattr(resp.usage, "cache_creation_input_tokens", 0) or 0
    usage = Usage(resp.usage.input_tokens + cached + created, resp.usage.output_tokens, cached)
    return LLMResponse(
        Message("assistant", "".join(text_parts), calls),
        usage,
        resp.stop_reason,
        pricing.cost(usage) if pricing else None,
    )


class AnthropicClient:
    def __init__(
        self,
        model: str | None = None,
        max_tokens: int = 4096,
        pricing: Pricing | None = None,
        api_key: str | None = None,
        timeout: float = 60.0,
        client: Any = None,
        base_url: str | None = None,
    ) -> None:
        key = api_key or os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("OPENROUTER_API_KEY")
        if client is None and not key:
            raise LLMConfigError(
                "chưa có API Key: hãy đặt biến ANTHROPIC_API_KEY / OPENROUTER_API_KEY "
                "hoặc truyền --api-key"
            )
        chosen = model or os.environ.get(MODEL_ENV) or os.environ.get("OPENROUTER_MODEL")
        if not chosen:
            raise LLMConfigError(
                f"chưa chọn model: truyền model=... hoặc đặt biến môi trường {MODEL_ENV}"
            )

        url = base_url or os.environ.get("ANTHROPIC_BASE_URL")
        is_openrouter = (
            (key is not None and key.startswith("sk-or-"))
            or (url is not None and "openrouter" in url)
            or bool(os.environ.get("OPENROUTER_API_KEY"))
        )

        if is_openrouter:
            if not url:
                url = "https://openrouter.ai/api"
            if "/" not in chosen:
                if "sonnet" in chosen.lower():
                    chosen = "anthropic/claude-3.5-sonnet"
                elif "haiku" in chosen.lower():
                    chosen = "anthropic/claude-3-haiku"
                elif "opus" in chosen.lower():
                    chosen = "anthropic/claude-3-opus"
                else:
                    chosen = f"anthropic/{chosen}"

        if client is None:
            if is_openrouter:
                # OpenRouter Anthropic Messages API yêu cầu Bearer auth_token
                self._client = anthropic.Anthropic(
                    base_url=url,
                    auth_token=key,
                    timeout=timeout,
                )
            else:
                kwargs: dict[str, Any] = {"api_key": key, "timeout": timeout}
                if url:
                    kwargs["base_url"] = url
                self._client = anthropic.Anthropic(**kwargs)
        else:
            self._client = client

        self.model = chosen
        self.max_tokens = max_tokens
        self.pricing = pricing

    def complete(self, messages: list[Message], tools: list[ToolSpec] | None = None) -> LLMResponse:
        return self._complete(messages, tools, self._client)

    def complete_with_timeout(
        self,
        messages: list[Message],
        tools: list[ToolSpec] | None = None,
        *,
        timeout_seconds: float,
    ) -> LLMResponse:
        """Apply the call's time limit and disable SDK retry/backoff."""
        if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive and finite")
        client = self._client.with_options(timeout=timeout_seconds, max_retries=0)
        return self._complete(messages, tools, client)

    def _complete(
        self, messages: list[Message], tools: list[ToolSpec] | None, client
    ) -> LLMResponse:
        system, converted = to_anthropic_messages(messages)
        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "messages": converted,
        }
        if system:
            fixed, marker, stage = system.partition("You are the UC-03 ")
            kwargs["system"] = [
                {"type": "text", "text": fixed, "cache_control": {"type": "ephemeral"}}
            ]
            if marker:
                kwargs["system"].append({"type": "text", "text": marker + stage})
        if tools:
            kwargs["tools"] = to_anthropic_tools(tools)
        try:
            resp = client.messages.create(**kwargs)
        except anthropic.APITimeoutError:
            raise LLMTimeoutError("Anthropic hết thời gian chờ phản hồi.") from None
        except anthropic.APIError as exc:
            raise LLMError(f"gọi Anthropic thất bại: {type(exc).__name__}: {exc}") from exc
        return from_anthropic_response(resp, self.pricing)
