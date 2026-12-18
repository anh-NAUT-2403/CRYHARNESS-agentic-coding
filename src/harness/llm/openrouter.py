"""OpenRouter Chat Completions using the same OpenAI SDK and tool protocol."""

import time
from threading import Event
from typing import Any

from harness.cancellation import OperationStopped
from harness.schemas.tooling import ToolSpec

from .base import (
    LLMEndpointUnavailableError,
    LLMError,
    LLMRateLimitError,
    LLMResponse,
    Message,
)
from .budgets import GLM_FLASH_MODEL
from .openai import (
    _CHAT_TOOL_MODELS_WITHOUT_REASONING,
    DEFAULT_MAX_OUTPUT_TOKENS,
    OpenAIClient,
    to_openai_messages,
)

# Seconds to wait before each retry of a 404/503 "no endpoint" response.
ENDPOINT_RETRY_DELAYS: tuple[float, ...] = (2.0, 5.0)
# HTTP 429 (gọi dồn dập) thường hết sau vài giây: chờ lâu hơn rồi thử lại, tổng tối đa ~50 giây.
RATE_LIMIT_RETRY_DELAYS: tuple[float, ...] = (5.0, 15.0, 30.0)
_RETRYABLE = (LLMEndpointUnavailableError, LLMRateLimitError)


def _retry_delay(exc: LLMError, attempt: int) -> float | None:
    """Thời gian chờ trước lần thử lại thứ attempt; None nghĩa là hết lượt thử."""
    limited = isinstance(exc, LLMRateLimitError)
    delays = RATE_LIMIT_RETRY_DELAYS if limited else ENDPOINT_RETRY_DELAYS
    return delays[attempt] if attempt < len(delays) else None
DEEPSEEK_FLASH_CONTEXT_TOKENS = 700_000
DEEPSEEK_FLASH_FEATURE_OUTPUT_TOKENS = 16_384
DEEPSEEK_FLASH_1214_MODEL = "deepseek/deepseek-v4.1-flash-1214"
DEEPSEEK_FLASH_1214_CONTEXT_TOKENS = 700_000
_UC3_BUGFIX_TOOLS = frozenset({
    "review_baseline",
    "submit_diagnose",
    "submit_reproduce",
    "submit_localize",
    "submit_plan",
    "submit_patch",
})
_UC4_FEATURE_TOOLS = frozenset({
    "submit_feature_plan",
    "submit_feature_step",
    "submit_context_summary",
})


class OpenRouterClient(OpenAIClient):
    provider_name = "OpenRouter"
    api_key_env = "OPENROUTER_API_KEY"
    model_env = "OPENROUTER_MODEL"
    base_url = "https://openrouter.ai/api/v1"

    def __init__(
        self,
        model: str | None = None,
        max_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
        pricing=None,
        api_key: str | None = None,
        timeout: float = 60.0,
        client: Any = None,
        reasoning_effort: str | None = None,
        provider_only: list[str] | str | None = None,
    ) -> None:
        super().__init__(
            model=model,
            max_tokens=max_tokens,
            pricing=pricing,
            api_key=api_key,
            timeout=timeout,
            client=client,
            reasoning_effort=reasoning_effort,
        )
        if isinstance(provider_only, str):
            items = [p.strip() for p in provider_only.split(",") if p.strip()]
            self.provider_only: list[str] | None = items or None
        elif provider_only:
            items = [p.strip() for p in provider_only if p and p.strip()]
            self.provider_only = items or None
        else:
            self.provider_only = None

    @property
    def is_deepseek_flash_1214(self) -> bool:
        return self.model.split(":", 1)[0] == DEEPSEEK_FLASH_1214_MODEL

    @property
    def is_glm_flash(self) -> bool:
        return self.model.split(":", 1)[0].casefold() == GLM_FLASH_MODEL

    @property
    def feature_max_output_tokens(self) -> int:
        if self.is_deepseek_flash_1214 and self.max_tokens == DEFAULT_MAX_OUTPUT_TOKENS:
            return DEEPSEEK_FLASH_FEATURE_OUTPUT_TOKENS
        return self.max_tokens

    def _request_parameters(
        self, messages: list[Message], tools: list[ToolSpec] | None
    ) -> dict[str, Any]:
        kwargs = super()._request_parameters(messages, tools)
        kwargs["messages"] = to_openai_messages(messages, include_reasoning_details=True)
        # OpenRouter maps its normalized token limit to each upstream provider.
        kwargs["max_tokens"] = kwargs.pop("max_completion_tokens")
        kwargs.pop("store")
        kwargs.pop("reasoning_effort", None)
        if tools:
            # Endpoint support for parallel_tool_calls varies. With strict provider
            # routing, that optional flag can filter every tool-capable endpoint.
            # AgentLoop executes returned calls sequentially, so omit it here.
            kwargs.pop("parallel_tool_calls", None)
            provider_cfg: dict[str, Any] = {"require_parameters": True}
            if self.provider_only:
                provider_cfg["only"] = list(self.provider_only)
                provider_cfg["allow_fallbacks"] = False
            extra: dict[str, Any] = {"provider": provider_cfg}
            model = self.model.removeprefix("openai/").split(":", 1)[0]
            feature = self.is_deepseek_flash_1214 and any(
                tool.name in _UC4_FEATURE_TOOLS for tool in tools
            )
            # DeepSeek V4.1 Flash 1214: low reasoning across all UCs by default.
            if _CHAT_TOOL_MODELS_WITHOUT_REASONING.fullmatch(model):
                extra["reasoning"] = {"effort": "none"}
            elif self.reasoning_effort is not None:
                extra["reasoning"] = {"effort": self.reasoning_effort}
            elif self.is_deepseek_flash_1214 or self.is_glm_flash:
                extra["reasoning"] = {"effort": "low"}
            if feature:
                kwargs["max_tokens"] = self.feature_max_output_tokens
            kwargs["extra_body"] = extra
        else:
            extra_no_tools: dict[str, Any] = {}
            if self.provider_only:
                extra_no_tools["provider"] = {
                    "only": list(self.provider_only),
                    "allow_fallbacks": False,
                }
            if self.reasoning_effort is not None:
                extra_no_tools["reasoning"] = {"effort": self.reasoning_effort}
            elif self.is_deepseek_flash_1214 or self.is_glm_flash:
                extra_no_tools["reasoning"] = {"effort": "low"}
            if extra_no_tools:
                kwargs["extra_body"] = extra_no_tools
        return kwargs

    def _parse_response(self, response: Any) -> LLMResponse:
        # Some gateway failures arrive as HTTP 200 with an error object, not choices.
        error = getattr(response, "error", None)
        if error:
            code = error.get("code") if isinstance(error, dict) else None
            hints = {
                401: "Kiểm tra OPENROUTER_API_KEY.",
                402: "Tài khoản hoặc key không đủ số dư; kiểm tra credits và giới hạn chi tiêu.",
                403: "Key, chính sách hoặc tài khoản không cho phép yêu cầu này.",
                404: "Kiểm tra OPENROUTER_MODEL và endpoint hỗ trợ tools.",
                429: "Vượt hạn mức hoặc tốc độ gọi; thử lại sau.",
                502: "Model upstream gặp lỗi; thử lại sau.",
                503: "Không có endpoint đáp ứng các tham số tools của yêu cầu.",
            }
            hint = hints.get(code) if isinstance(code, int) else None
            message = "OpenRouter báo lỗi: " + (hint or "Không nhận được kết quả từ model.")
            if code in (404, 502, 503):
                raise LLMEndpointUnavailableError(message)
            if code == 429:
                raise LLMRateLimitError(message)
            raise LLMError(message)
        return super()._parse_response(response)

    # With provider "only" + allow_fallbacks=False + require_parameters=True, a brief outage of
    # the pinned provider surfaces as HTTP 404 "No endpoints found" or 503. Retry those a few
    # times with backoff instead of failing the whole workflow on the first blip.
    # HTTP 429 cũng là lỗi tạm thời nên được thử lại, với thời gian chờ dài hơn.
    def _complete(
        self, messages: list[Message], tools: list[ToolSpec] | None, client: Any,
    ) -> LLMResponse:
        attempt = 0
        while True:
            try:
                return super()._complete(messages, tools, client)
            except _RETRYABLE as exc:
                delay = _retry_delay(exc, attempt)
                if delay is None:
                    raise
                attempt += 1
                time.sleep(delay)

    def complete_cancellable(
        self, messages, tools, *, stop: Event, timeout_seconds=None
    ) -> LLMResponse:
        if self._async_options is None:
            # The parent falls back to self.complete(), which already retries in _complete.
            return super().complete_cancellable(
                messages, tools, stop=stop, timeout_seconds=timeout_seconds
            )
        attempt = 0
        while True:
            try:
                return super().complete_cancellable(
                    messages, tools, stop=stop, timeout_seconds=timeout_seconds
                )
            except _RETRYABLE as exc:
                delay = _retry_delay(exc, attempt)
                if delay is None:
                    raise
                attempt += 1
                if stop.wait(delay):
                    raise OperationStopped() from None
