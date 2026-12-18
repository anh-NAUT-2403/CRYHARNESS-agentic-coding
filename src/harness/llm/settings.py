"""OpenAI/OpenRouter configuration shared by harness workflows and web app."""

import os
from pathlib import Path
from typing import Any

from .base import LLMConfigError
from .openai import VALID_REASONING_EFFORTS, OpenAIClient
from .openrouter import OpenRouterClient

DEFAULT_EMBEDDING_MODEL = "text-embedding-3-small"
DEFAULT_OPENROUTER_EMBEDDING_MODEL = "openai/text-embedding-3-small"
DEFAULT_DECISIONS_MODEL = "gpt-6-luna"
DEFAULT_TYPESAFE_JEV_MODEL = "jev-1.14"
TYPESAFE_SYSTEMONE_URL = "https://api.typesafe.ai/v1/systemone"
OPENROUTER_SYSTEMONE_URL = "https://openrouter.ai/api/v1/systemone"

_ALL_KEYS = (
    "LLM_PROVIDER",
    "LLM_BASE_URL",
    "OPENAI_API_KEY",
    "OPENAI_MODEL",
    "OPENAI_REASONING_EFFORT",
    "OPENAI_EMBEDDING_MODEL",
    "OPENAI_DECISIONS_MODEL",
    "OPENROUTER_API_KEY",
    "OPENROUTER_MODEL",
    "OPENROUTER_PROVIDER",
    "OPENROUTER_REASONING_EFFORT",
    "OPENROUTER_EMBEDDING_MODEL",
    "TYPESAFE_API_KEY",
    "JEV_API_KEY",
    "TYPESAFE_JEV_MODEL",
)


def _raw_values(env_file: Path | None) -> dict[str, str | None]:
    values = {name: os.environ.get(name) for name in _ALL_KEYS}
    values["LLM_PROVIDER"] = os.environ.get("LLM_PROVIDER", "openai")
    if env_file is not None and env_file.is_file():
        # Web configuration is explicit: a stale shell value must not shadow .env.
        # Disable interpolation so values cannot expand from unrelated shell variables.
        from dotenv import dotenv_values

        try:
            file_values = dotenv_values(env_file, encoding="utf-8-sig", interpolate=False)
        except OSError:
            raise LLMConfigError("Không đọc được file cấu hình LLM.") from None
        values.update({name: file_values[name] for name in _ALL_KEYS if name in file_values})
    return values


def _values(
    env_file: Path | None,
) -> tuple[str, str | None, str | None, str | None, str | None]:
    values = _raw_values(env_file)
    provider = (values["LLM_PROVIDER"] or "").strip().lower()
    if provider not in ("openai", "openrouter"):
        raise LLMConfigError("LLM_PROVIDER phải là openai hoặc openrouter.")
    key, model = values[f"{provider.upper()}_API_KEY"], values[f"{provider.upper()}_MODEL"]
    effort_key = (
        "OPENROUTER_REASONING_EFFORT" if provider == "openrouter" else "OPENAI_REASONING_EFFORT"
    )
    raw_effort = values.get(effort_key)
    effort = raw_effort.strip().lower() if raw_effort and raw_effort.strip() else None
    if effort is not None and effort not in VALID_REASONING_EFFORTS:
        raise LLMConfigError(
            f"{effort_key} phải thuộc: none, low, medium, high, xhigh, max."
        )
    raw_provider = values.get("OPENROUTER_PROVIDER") if provider == "openrouter" else None
    provider_only = raw_provider.strip() if raw_provider and raw_provider.strip() else None
    return (
        provider,
        key.strip() if key else None,
        model.strip() if model else None,
        effort,
        provider_only,
    )


def llm_configuration(*, env_file: Path | None = None) -> dict[str, Any]:
    try:
        provider, key, model, _, _ = _values(env_file)
    except LLMConfigError:
        return {"provider": "invalid", "model": None, "ready": False}
    return {"provider": provider, "model": model, "ready": bool(key and model)}


def rag_settings(*, env_file: Path | None = None) -> dict[str, str | None]:
    """Read embedding (OpenRouter/OpenAI) and System-1 reranker (TypeSafe Jev/OpenAI) settings."""
    values = _raw_values(env_file)
    llm_provider = (values.get("LLM_PROVIDER") or "openai").strip().lower()
    openrouter_key = (values.get("OPENROUTER_API_KEY") or "").strip() or None
    openai_key = (values.get("OPENAI_API_KEY") or "").strip() or None
    typesafe_key = (
        (values.get("TYPESAFE_API_KEY") or values.get("JEV_API_KEY") or "").strip() or None
    )

    if llm_provider == "openrouter" and openrouter_key:
        emb_provider = "openrouter"
        emb_key = openrouter_key
        emb_base_url = "https://openrouter.ai/api/v1"
        emb_model = (
            (values.get("OPENROUTER_EMBEDDING_MODEL") or "").strip()
            or DEFAULT_OPENROUTER_EMBEDDING_MODEL
        )
    elif openai_key:
        emb_provider = "openai"
        emb_key = openai_key
        emb_base_url = "https://api.openai.com/v1"
        emb_model = (
            (values.get("OPENAI_EMBEDDING_MODEL") or "").strip() or DEFAULT_EMBEDDING_MODEL
        )
    else:
        emb_provider = "local"
        emb_key = None
        emb_base_url = None
        emb_model = "local-hash-256"

    if typesafe_key:
        rerank_provider = "typesafe"
        rerank_key = typesafe_key
        rerank_url: str | None = TYPESAFE_SYSTEMONE_URL
        rerank_model = (
            (values.get("TYPESAFE_JEV_MODEL") or "").strip() or DEFAULT_TYPESAFE_JEV_MODEL
        )
    elif llm_provider == "openrouter" and openrouter_key:
        rerank_provider = "typesafe"
        rerank_key = openrouter_key
        rerank_url = OPENROUTER_SYSTEMONE_URL
        raw_jev = (values.get("TYPESAFE_JEV_MODEL") or "").strip() or DEFAULT_TYPESAFE_JEV_MODEL
        if raw_jev in ("jev-latest", "typesafe/jev-latest"):
            raw_jev = DEFAULT_TYPESAFE_JEV_MODEL
        rerank_model = raw_jev if raw_jev.startswith("typesafe/") else f"typesafe/{raw_jev}"
    elif openai_key:
        rerank_provider = "openai"
        rerank_key = openai_key
        rerank_url = None
        rerank_model = (
            (values.get("OPENAI_DECISIONS_MODEL") or "").strip() or DEFAULT_DECISIONS_MODEL
        )
    else:
        rerank_provider = "noop"
        rerank_key = None
        rerank_url = None
        rerank_model = "noop"

    return {
        "embedding_provider": emb_provider,
        "embedding_api_key": emb_key,
        "embedding_base_url": emb_base_url,
        "embedding_model": emb_model,
        "reranker_provider": rerank_provider,
        "reranker_api_key": rerank_key,
        "reranker_base_url": rerank_url,
        "reranker_model": rerank_model,
    }


def openai_rag_settings(*, env_file: Path | None = None) -> dict[str, str | None]:
    """Read OpenAI settings for UC-02 embeddings and Decisions API reranking."""
    values = _raw_values(env_file)
    api_key = (values.get("OPENAI_API_KEY") or "").strip() or None
    embedding_model = (
        (values.get("OPENAI_EMBEDDING_MODEL") or "").strip() or DEFAULT_EMBEDDING_MODEL
    )
    decisions_model = (
        (values.get("OPENAI_DECISIONS_MODEL") or "").strip() or DEFAULT_DECISIONS_MODEL
    )
    return {
        "api_key": api_key,
        "embedding_model": embedding_model,
        "decisions_model": decisions_model,
    }


def create_llm_client(*, timeout: float = 60.0, env_file: Path | None = None) -> OpenAIClient:
    raw = _raw_values(env_file)
    provider, key, model, effort, provider_only = _values(env_file)
    # Empty file values must fail validation instead of falling back to stale shell values.
    kwargs: dict[str, Any] = {"api_key": key or "", "model": model or "", "timeout": timeout}
    if effort is not None:
        kwargs["reasoning_effort"] = effort
    if provider == "openrouter":
        if provider_only is not None:
            kwargs["provider_only"] = provider_only
        return OpenRouterClient(**kwargs)
    custom_base_url = (raw.get("LLM_BASE_URL") or "").strip() or None
    if custom_base_url is not None:
        kwargs["base_url"] = custom_base_url
    return OpenAIClient(**kwargs)

