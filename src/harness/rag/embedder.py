"""Embedding adapters for UC-02: OpenAI Embeddings API + offline local hashing fallback."""

from __future__ import annotations

import hashlib
import math
import os
import re
from collections.abc import Sequence
from typing import Any, Protocol

import openai

from harness.llm.base import LLMConfigError

DEFAULT_OPENAI_EMBEDDING_MODEL = "text-embedding-3-small"
_EMBEDDING_BATCH_SIZE = 64
_WORD_RE = re.compile(r"[A-Za-z0-9_\u00C0-\u024F\u1E00-\u1EFF]+")
_CAMEL_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z]|\b)|[A-Z]?[a-z]+|[0-9]+")


class EmbedderError(RuntimeError):
    """Raised when an embedding request fails without exposing credentials."""


class Embedder(Protocol):
    name: str

    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


def _l2_normalize(vec: Sequence[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vec))
    if norm <= 0.0:
        return [0.0 for _ in vec]
    inv = 1.0 / norm
    return [float(v) * inv for v in vec]


def _tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    for raw in _WORD_RE.findall(text):
        low = raw.lower()
        tokens.append(low)
        for part in raw.split("_"):
            if not part:
                continue
            p_low = part.lower()
            if p_low != low:
                tokens.append(p_low)
            for piece in _CAMEL_RE.findall(part):
                c_low = piece.lower()
                if c_low != p_low:
                    tokens.append(c_low)
        if len(low) >= 4:
            # Character 3-grams capture Vietnamese diacritics and partial symbol stems offline.
            for idx in range(len(low) - 2):
                tokens.append(f"#{low[idx : idx + 3]}")
    return tokens


class LocalHashEmbedder:
    """Zero-dependency deterministic embedder for unit tests and offline evaluation."""

    def __init__(self, dim: int = 256) -> None:
        if dim < 16:
            raise ValueError("dim must be at least 16")
        self.dim = dim
        self.name = f"local-hash-{dim}"

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            vec = [0.0] * self.dim
            for tok in _tokenize(text):
                digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
                idx = int.from_bytes(digest[:4], "little") % self.dim
                sign = 1.0 if (digest[4] & 1) == 0 else -1.0
                weight = 0.5 if tok.startswith("#") else 1.5
                vec[idx] += sign * weight
            vectors.append(_l2_normalize(vec))
        return vectors


class OpenAIEmbedder:
    """OpenAI-compatible Embeddings adapter (works with OpenRouter and OpenAI)."""

    base_url = "https://api.openai.com/v1"

    def __init__(
        self,
        model: str = DEFAULT_OPENAI_EMBEDDING_MODEL,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float = 30.0,
        client: Any = None,
    ) -> None:
        key = api_key if api_key is not None else os.environ.get("OPENAI_API_KEY")
        if client is None and not key:
            raise LLMConfigError("Chưa có API key cho Embeddings.")
        endpoint = (base_url or self.base_url).rstrip("/")
        self.model = model.strip() or DEFAULT_OPENAI_EMBEDDING_MODEL
        provider_tag = "openrouter" if "openrouter.ai" in endpoint else "openai"
        self.name = f"{provider_tag}:{self.model}"
        self._client = (
            client
            if client is not None
            else openai.OpenAI(
                api_key=key,
                base_url=endpoint,
                organization="",
                project="",
                timeout=timeout,
                max_retries=1,
            )
        )

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        items = [text if text.strip() else " " for text in texts]
        if not items:
            return []
        vectors: list[list[float]] = []
        for start in range(0, len(items), _EMBEDDING_BATCH_SIZE):
            batch = items[start : start + _EMBEDDING_BATCH_SIZE]
            try:
                response = self._client.embeddings.create(model=self.model, input=batch)
            except openai.AuthenticationError:
                raise EmbedderError(
                    "OpenAI Embeddings trả HTTP 401. Kiểm tra OPENAI_API_KEY trong .env."
                ) from None
            except openai.RateLimitError:
                raise EmbedderError("OpenAI Embeddings vượt hạn mức gọi. Thử lại sau.") from None
            except openai.APIError as exc:
                raise EmbedderError(
                    f"Gọi OpenAI Embeddings thất bại ({type(exc).__name__})."
                ) from None
            ordered = sorted(response.data, key=lambda item: item.index)
            for entry in ordered:
                vectors.append(_l2_normalize(entry.embedding))
        return vectors
