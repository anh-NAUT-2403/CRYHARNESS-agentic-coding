"""Token defaults for the coding workflows."""

from copy import copy
from types import SimpleNamespace

from harness.cancellation import stoppable_client

from .base import OutputLimitError

TRIAGE_OUTPUT_TOKENS = 8_192
QA_OUTPUT_TOKENS = 8_192
DIAGNOSE_OUTPUT_TOKENS = 8_192
CODE_OUTPUT_TOKENS = 16_384
FEATURE_OUTPUT_TOKENS = 20_000
CODE_OUTPUT_RETRY_TOKENS = 32_000

GLM_FLASH_MODEL = "z-ai/glm-5.3-flash"
DEFAULT_CONTEXT_WINDOW_TOKENS = 1_000_000
JEV_CONTEXT_WINDOW_TOKENS = 262_000


def model_context_window(model: str | None) -> int:
    if "jev" in (model or "").casefold():
        return JEV_CONTEXT_WINDOW_TOKENS
    return DEFAULT_CONTEXT_WINDOW_TOKENS


def model_compact_limit(model: str | None) -> int:
    return model_context_window(model) * 3 // 5


def model_loop_budget(model: str | None) -> int:
    return model_context_window(model) * 2


def model_input_limit(model: str | None, output_reserve: int) -> int:
    window = model_context_window(model)
    # Leave 1% of the context window as headroom for token estimation error.
    return window - output_reserve - window // 100


def with_output_budget(client, *, initial, retry, tracer, stop=None):
    if not hasattr(client, "max_tokens"):
        return stoppable_client(client, stop)

    scoped = copy(client)
    scoped.max_tokens = initial
    complete_request = stoppable_client(scoped, stop).complete

    def complete(messages, tools=None):
        try:
            return complete_request(messages, tools)
        except OutputLimitError:
            if scoped.max_tokens < retry:
                tracer.event(
                    "llm.output_budget_retry", previous_limit=scoped.max_tokens, next_limit=retry,
                )
                scoped.max_tokens = retry
            raise

    return SimpleNamespace(complete=complete)
