"""OpenAI Chat Completions adapter for the harness's existing message/tool loop."""

from __future__ import annotations

import asyncio
import json
import os
import re
from contextlib import contextmanager
from threading import Event
from typing import Any

import openai

from harness.cancellation import OperationStopped, wait_for_result
from harness.schemas.tooling import ToolSpec

from .base import (
    LLMConfigError,
    LLMEndpointUnavailableError,
    LLMError,
    LLMRateLimitError,
    LLMResponse,
    LLMTimeoutError,
    Message,
    OutputLimitError,
    Pricing,
    ToolArgumentsError,
    ToolCall,
    Usage,
)

_CHAT_TOOL_MODELS_WITHOUT_REASONING = re.compile(r"gpt-6-(?:sol|luna)(?:-\d{4}-\d{2}-\d{2})?")
VALID_REASONING_EFFORTS = frozenset({"none", "low", "medium", "high", "xhigh", "max"})


def _bad_request_message(
    error: openai.BadRequestError, provider_name: str = "OpenAI", model_env: str = "OPENAI_MODEL"
) -> str:
    # Only fixed hints are exposed: provider messages can quote prompts or credentials.
    hints = {
        "model": f"Kiểm tra {model_env}: API ID phải chính xác và hỗ trợ Chat Completions/tools.",
        "reasoning_effort": "Model từ chối reasoning_effort; GPT-6 Luna/Sol gọi tools cần none.",
        "max_completion_tokens": "Model từ chối giới hạn max_completion_tokens đã gửi.",
        "parallel_tool_calls": "Model không hỗ trợ cấu hình parallel_tool_calls đã gửi.",
        "tool_choice": "Model không hỗ trợ cấu hình tool_choice đã gửi.",
        "store": "Model từ chối cấu hình store đã gửi.",
    }
    param = error.param
    hint = hints.get(param) if isinstance(param, str) else None
    if error.code == "context_length_exceeded":
        hint = "Nội dung gửi vượt giới hạn ngữ cảnh của model. Hãy bắt đầu issue mới hoặc rút gọn."
    elif error.code in ("invalid_function_parameters", "invalid_json_schema"):
        hint = (
            "Nhà cung cấp từ chối schema tools của ứng dụng. Cần kiểm tra schema function calling."
        )
    elif hint is None and isinstance(param, str):
        if param == "tools" or param.startswith("tools["):
            hint = "Model hoặc schema tools không tương thích với Chat Completions."
        elif param == "messages" or param.startswith("messages["):
            hint = "Nhà cung cấp từ chối cấu trúc messages hoặc kết quả tool của cuộc trò chuyện."
    return f"{provider_name} trả HTTP 400: " + (
        hint or "Request không hợp lệ. Kiểm tra API ID model và khả năng gọi tools."
    )


def _extract_reasoning_details(message: Any) -> Any:
    details = getattr(message, "reasoning_details", None)
    if details is None:
        extra = getattr(message, "model_extra", None)
        if isinstance(extra, dict):
            details = extra.get("reasoning_details")
    if details is None:
        return None
    if hasattr(details, "model_dump"):
        return details.model_dump(mode="json")
    try:
        return json.loads(json.dumps(details, ensure_ascii=False))
    except (TypeError, ValueError):
        return None


def to_openai_messages(
    messages: list[Message], *, include_reasoning_details: bool = False
) -> list[dict[str, Any]]:
    converted = []
    for message in messages:
        item: dict[str, Any] = {"role": message.role, "content": message.content}
        if message.role == "assistant" and message.tool_calls:
            item["content"] = message.content or None
            item["tool_calls"] = [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {
                        "name": call.name,
                        "arguments": json.dumps(call.arguments, ensure_ascii=False),
                    },
                }
                for call in message.tool_calls
            ]
        elif message.role == "tool":
            if not message.tool_call_id:
                raise LLMError("Kết quả tool thiếu tool_call_id cho OpenAI.")
            item["tool_call_id"] = message.tool_call_id
        if (
            include_reasoning_details
            and message.role == "assistant"
            and message.reasoning_details is not None
        ):
            item["reasoning_details"] = message.reasoning_details
        converted.append(item)
    return converted


def to_openai_tools(tools: list[ToolSpec] | None) -> list[dict[str, Any]]:
    # Harness schemas contain optional fields/defaults; Pydantic and the repair loop
    # validate submissions, rather than changing their contract to strict API schemas.
    return [
        {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.input_schema,
                "strict": False,
            },
        }
        for tool in tools or []
    ]


def to_openai_responses_input(
    messages: list[Message],
) -> tuple[str | None, list[dict[str, Any]]]:
    """Convert harness messages to OpenAI Responses API `(instructions, input)`."""
    system_parts: list[str] = []
    items: list[dict[str, Any]] = []
    for message in messages:
        if message.role == "system":
            if message.content:
                system_parts.append(message.content)
            continue
        if message.role == "user":
            items.append({"type": "message", "role": "user", "content": message.content})
        elif message.role == "assistant":
            if message.content:
                items.append({"type": "message", "role": "assistant", "content": message.content})
            for call in message.tool_calls:
                items.append(
                    {
                        "type": "function_call",
                        "call_id": call.id,
                        "name": call.name,
                        "arguments": json.dumps(call.arguments, ensure_ascii=False),
                    }
                )
        elif message.role == "tool":
            if not message.tool_call_id:
                raise LLMError("Kết quả tool thiếu tool_call_id cho OpenAI.")
            items.append(
                {
                    "type": "function_call_output",
                    "call_id": message.tool_call_id,
                    "output": message.content,
                }
            )
    return ("\n\n".join(system_parts) or None), items


def to_openai_responses_tools(tools: list[ToolSpec] | None) -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "name": tool.name,
            "description": tool.description,
            "parameters": tool.input_schema,
            "strict": False,
        }
        for tool in tools or []
    ]


def from_openai_responses_response(
    response: Any, pricing: Pricing | None = None, *, provider_name: str = "OpenAI"
) -> LLMResponse:
    raw_usage = getattr(response, "usage", None)
    if raw_usage is None:
        raise LLMError(f"{provider_name} không cung cấp số token sử dụng cho phản hồi.")
    details = getattr(raw_usage, "input_tokens_details", None)
    usage = Usage(
        raw_usage.input_tokens,
        raw_usage.output_tokens,
        getattr(details, "cached_tokens", 0) or 0,
    )
    cost = pricing.cost(usage) if pricing else None
    status = getattr(response, "status", "completed")
    if status == "failed":
        raise LLMError(f"{provider_name} không thể hoàn tất phản hồi.")
    output = list(getattr(response, "output", None) or [])
    if status == "incomplete":
        reason = getattr(getattr(response, "incomplete_details", None), "reason", None)
        if reason == "content_filter":
            raise LLMError(f"{provider_name} từ chối xử lý yêu cầu này.")
        if reason == "max_output_tokens":
            fn_calls = [item for item in output if getattr(item, "type", None) == "function_call"]
            name = getattr(fn_calls[0], "name", None) if len(fn_calls) == 1 else None
            raise OutputLimitError(
                f"{provider_name} hết token đầu ra trước khi hoàn tất phản hồi.",
                usage,
                cost,
                tool_name=name,
            )
    texts: list[str] = []
    calls: list[ToolCall] = []
    for item in output:
        item_type = getattr(item, "type", None)
        if item_type == "message":
            for part in getattr(item, "content", None) or []:
                part_type = getattr(part, "type", None)
                if part_type == "refusal":
                    raise LLMError(f"{provider_name} từ chối xử lý yêu cầu này.")
                if part_type == "output_text" and getattr(part, "text", None):
                    texts.append(part.text)
        elif item_type == "function_call":
            raw_args = getattr(item, "arguments", "")
            fn_name = getattr(item, "name", "")
            try:
                arguments = json.loads(raw_args)
            except json.JSONDecodeError as exc:
                raise ToolArgumentsError(
                    f"{provider_name} trả về tham số tool không phải JSON hợp lệ "
                    f"({exc.msg} ở dòng {exc.lineno}, cột {exc.colno}).",
                    usage,
                    cost,
                    tool_name=fn_name,
                ) from None
            except TypeError:
                raise ToolArgumentsError(
                    f"{provider_name} trả về tham số tool không phải JSON hợp lệ.",
                    usage,
                    cost,
                    tool_name=fn_name,
                ) from None
            if not isinstance(arguments, dict):
                raise ToolArgumentsError(
                    f"Tham số tool {provider_name} phải là JSON object.",
                    usage,
                    cost,
                    tool_name=fn_name,
                )
            calls.append(ToolCall(getattr(item, "call_id", ""), fn_name, arguments))
    return LLMResponse(
        Message("assistant", "\n".join(texts), calls),
        usage,
        "tool_calls" if calls else "stop",
        cost,
    )


def from_openai_response(
    response: Any, pricing: Pricing | None = None, *, provider_name: str = "OpenAI"
) -> LLMResponse:
    if not response.choices:
        raise LLMError(f"{provider_name} trả về phản hồi không có lựa chọn.")
    choice = response.choices[0]
    raw_calls = choice.message.tool_calls or []
    if choice.finish_reason == "content_filter" or choice.message.refusal:
        raise LLMError(f"{provider_name} từ chối xử lý yêu cầu này.")
    if response.usage is None:
        raise LLMError(f"{provider_name} không cung cấp số token sử dụng cho phản hồi.")
    details = getattr(response.usage, "prompt_tokens_details", None)
    usage = Usage(
        response.usage.prompt_tokens,
        response.usage.completion_tokens,
        getattr(details, "cached_tokens", 0) or 0,
    )
    cost = pricing.cost(usage) if pricing else None
    if choice.finish_reason == "length":
        name = (
            raw_calls[0].function.name
            if len(raw_calls) == 1 and raw_calls[0].type == "function"
            else None
        )
        raise OutputLimitError(
            f"{provider_name} hết token đầu ra trước khi hoàn tất phản hồi.",
            usage,
            cost,
            tool_name=name,
        )
    calls = []
    for call in raw_calls:
        if call.type != "function":
            raise LLMError(f"{provider_name} trả về loại tool không được harness hỗ trợ.")
        try:
            arguments = json.loads(call.function.arguments)
        except json.JSONDecodeError as exc:
            raise ToolArgumentsError(
                f"{provider_name} trả về tham số tool không phải JSON hợp lệ "
                f"({exc.msg} ở dòng {exc.lineno}, cột {exc.colno}).",
                usage,
                cost,
                tool_name=call.function.name,
            ) from None
        except TypeError:
            raise ToolArgumentsError(
                f"{provider_name} trả về tham số tool không phải JSON hợp lệ.",
                usage,
                cost,
                tool_name=call.function.name,
            ) from None
        if not isinstance(arguments, dict):
            raise ToolArgumentsError(
                f"Tham số tool {provider_name} phải là JSON object.",
                usage,
                cost,
                tool_name=call.function.name,
            )
        calls.append(ToolCall(call.id, call.function.name, arguments))
    return LLMResponse(
        Message(
            "assistant",
            choice.message.content or "",
            calls,
            reasoning_details=_extract_reasoning_details(choice.message),
        ),
        usage,
        choice.finish_reason,
        cost,
    )


DEFAULT_MAX_OUTPUT_TOKENS = 4_096


class OpenAIClient:
    """OpenAI wire-format adapter; endpoint subclasses only customize provider policy."""

    provider_name = "OpenAI"
    api_key_env = "OPENAI_API_KEY"
    model_env = "OPENAI_MODEL"
    base_url = "https://api.openai.com/v1"

    def __init__(
        self,
        model: str | None = None,
        max_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
        pricing: Pricing | None = None,
        api_key: str | None = None,
        timeout: float = 60.0,
        client: Any = None,
        reasoning_effort: str | None = None,
        base_url: str | None = None,
    ) -> None:
        key = api_key if api_key is not None else os.environ.get(self.api_key_env)
        if client is None and not key:
            raise LLMConfigError(f"Chưa có {self.api_key_env} trong môi trường máy chủ.")
        chosen = model if model is not None else os.environ.get(self.model_env)
        if not chosen:
            raise LLMConfigError(f"Chưa chọn model: đặt {self.model_env} hoặc truyền model=….")
        effort = reasoning_effort.strip().lower() if isinstance(reasoning_effort, str) else None
        if effort == "":
            effort = None
        if effort is not None and effort not in VALID_REASONING_EFFORTS:
            raise LLMConfigError(
                "OPENAI_REASONING_EFFORT phải thuộc: none, low, medium, high, xhigh, max."
            )
        resolved_base_url = (
            base_url.strip()
            if isinstance(base_url, str) and base_url.strip()
            else self.base_url
        )
        self.base_url = resolved_base_url
        self._client = (
            client
            if client is not None
            else openai.OpenAI(
                api_key=key,
                base_url=resolved_base_url,
                organization="",
                project="",
                timeout=timeout,
                max_retries=1,
            )
        )
        self.model = chosen
        self.max_tokens = max_tokens
        self.pricing = pricing
        self.reasoning_effort = effort
        self._async_options = None if client is not None else {
            "api_key": key, "base_url": resolved_base_url, "organization": "",
            "project": "", "timeout": timeout, "max_retries": 1,
        }

    @property
    def _uses_responses_api(self) -> bool:
        # GPT-6 Luna/Sol require Responses API to combine active reasoning with tool calls.
        return type(self) is OpenAIClient and self.reasoning_effort not in (None, "none")

    def _responses_request_parameters(
        self, messages: list[Message], tools: list[ToolSpec] | None
    ) -> dict[str, Any]:
        instructions, items = to_openai_responses_input(messages)
        kwargs: dict[str, Any] = {
            "model": self.model,
            "input": items,
            "max_output_tokens": self.max_tokens,
            "store": False,
            "reasoning": {"effort": self.reasoning_effort},
        }
        if instructions:
            kwargs["instructions"] = instructions
        if tools:
            kwargs["tools"] = to_openai_responses_tools(tools)
            if len(tools) == 1:
                kwargs["tool_choice"] = "required"
            kwargs["parallel_tool_calls"] = False
        return kwargs

    def _request_parameters(
        self, messages: list[Message], tools: list[ToolSpec] | None
    ) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": to_openai_messages(messages),
            "max_completion_tokens": self.max_tokens,
            "store": False,
        }
        if tools:
            kwargs["tools"] = to_openai_tools(tools)
            # When only one tool is offered (e.g. a submit_* tool), require calling it.
            if len(tools) == 1:
                kwargs["tool_choice"] = "required"
            # The loop executes a tool before asking the model for the next action.
            kwargs["parallel_tool_calls"] = False
            # GPT-6 Sol/Luna support tools in Chat Completions only without reasoning.
            # https://developers.openai.com/api/docs/guides/latest-model
            if _CHAT_TOOL_MODELS_WITHOUT_REASONING.fullmatch(self.model):
                kwargs["reasoning_effort"] = "none"
        return kwargs

    def _parse_response(self, response: Any) -> LLMResponse:
        if self._uses_responses_api:
            return from_openai_responses_response(
                response, self.pricing, provider_name=self.provider_name
            )
        return from_openai_response(response, self.pricing, provider_name=self.provider_name)

    def complete(self, messages: list[Message], tools: list[ToolSpec] | None = None) -> LLMResponse:
        return self._complete(messages, tools, self._client)

    def complete_with_timeout(
        self,
        messages: list[Message],
        tools: list[ToolSpec] | None = None,
        *,
        timeout_seconds: float,
    ) -> LLMResponse:
        client = self._client.with_options(timeout=timeout_seconds, max_retries=0)
        return self._complete(messages, tools, client)

    def _complete(
        self, messages: list[Message], tools: list[ToolSpec] | None, client: Any,
    ) -> LLMResponse:
        with self._provider_errors():
            if self._uses_responses_api:
                response = client.responses.create(
                    **self._responses_request_parameters(messages, tools)
                )
            else:
                response = client.chat.completions.create(
                    **self._request_parameters(messages, tools)
                )
        return self._parse_response(response)

    def complete_cancellable(self, messages, tools, *, stop: Event, timeout_seconds=None) -> LLMResponse:
        if self._async_options is None:
            return wait_for_result(lambda: self.complete(messages, tools), stop)

        async def request():
            options = dict(self._async_options)
            if timeout_seconds is not None:
                options.update(timeout=timeout_seconds, max_retries=0)
            async with openai.AsyncOpenAI(**options) as client:
                with self._provider_errors():
                    coro = (
                        client.responses.create(
                            **self._responses_request_parameters(messages, tools)
                        )
                        if self._uses_responses_api
                        else client.chat.completions.create(
                            **self._request_parameters(messages, tools)
                        )
                    )
                    call = asyncio.create_task(coro)
                    try:
                        while not stop.is_set():
                            done, _ = await asyncio.wait((call,), timeout=0.05)
                            if done:
                                return call.result()
                        raise OperationStopped()
                    finally:
                        if not call.done():
                            call.cancel()
                            await asyncio.gather(call, return_exceptions=True)

        return self._parse_response(asyncio.run(request()))

    @contextmanager
    def _provider_errors(self):
        try:
            yield
        except openai.APITimeoutError:
            raise LLMTimeoutError(f"{self.provider_name} hết thời gian chờ phản hồi.") from None
        except openai.AuthenticationError:
            raise LLMError(
                f"{self.provider_name} trả HTTP 401 khi gọi model. Kiểm tra {self.api_key_env} "
                f"trong .env và quyền của key trên {self.provider_name}."
            ) from None
        except openai.RateLimitError:
            raise LLMRateLimitError(
                f"{self.provider_name} vượt hạn mức hoặc tốc độ gọi. "
                "Kiểm tra quota/billing rồi thử lại."
            ) from None
        except openai.PermissionDeniedError:
            raise LLMError(
                f"{self.provider_name} trả HTTP 403: key hoặc tài khoản chưa có quyền gọi model. "
                f"Kiểm tra quyền API key và {self.model_env}."
            ) from None
        except openai.NotFoundError:
            raise LLMEndpointUnavailableError(
                f"{self.provider_name} trả HTTP 404: không có model hoặc endpoint hỗ trợ tools. "
                f"Kiểm tra {self.model_env} và quyền truy cập model."
            ) from None
        except openai.BadRequestError as exc:
            raise LLMError(_bad_request_message(exc, self.provider_name, self.model_env)) from None
        except openai.APIError as exc:
            if isinstance(exc, openai.APIStatusError) and exc.status_code == 503:
                raise LLMEndpointUnavailableError(
                    f"{self.provider_name} trả HTTP 503: tạm thời không có endpoint phục vụ "
                    "được yêu cầu. Thử lại sau."
                ) from None
            if isinstance(exc, openai.APIStatusError) and exc.status_code == 402:
                raise LLMError(
                    f"{self.provider_name} trả HTTP 402: tài khoản hoặc key không đủ số dư. "
                    "Kiểm tra credits và giới hạn chi tiêu rồi thử lại."
                ) from None
            # Provider error bodies/headers may contain credentials; expose the class only.
            raise LLMError(
                f"Gọi {self.provider_name} thất bại ({type(exc).__name__}). "
                "Kiểm tra model và kết nối."
            ) from None
