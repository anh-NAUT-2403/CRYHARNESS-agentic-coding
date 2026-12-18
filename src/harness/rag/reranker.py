"""Stage-2 rerankers for UC-02: OpenAI Decisions API (gpt-6-luna System-1) + Noop fallback."""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any, Protocol

import httpx
import openai

from harness.llm.base import LLMConfigError

from .store import StoredChunk

DEFAULT_DECISIONS_MODEL = "gpt-6-luna"
DEFAULT_TYPESAFE_JEV_MODEL = "jev-1.14"
TYPESAFE_SYSTEMONE_URL = "https://api.typesafe.ai/v1/systemone"
DEFAULT_MIN_PROBABILITY = 0.20


@dataclass(frozen=True)
class RankedCandidate:
    chunk: StoredChunk
    rrf_score: float
    rerank_score: float | None = None
    final_score: float = 0.0


class Reranker(Protocol):
    name: str

    def rerank(
        self, query: str, candidates: Sequence[RankedCandidate], *, top_k: int
    ) -> tuple[list[RankedCandidate], dict[str, Any]]: ...


class NoopReranker:
    """Pass-through reranker used offline or when Decisions API is disabled."""

    name = "noop"

    def rerank(
        self, query: str, candidates: Sequence[RankedCandidate], *, top_k: int
    ) -> tuple[list[RankedCandidate], dict[str, Any]]:
        return list(candidates[:top_k]), {"used_decisions": False}


class OpenAIDecisionsReranker:
    """Fast System-1 batch reranker powered by OpenAI Decisions API (`gpt-6-luna`).

    Scores all candidate chunks in a single `/v1/decisions` request using calibrated
    predicate probabilities (0.0-1.0), pruning irrelevant noise below `min_probability`.
    """

    base_url = "https://api.openai.com/v1"

    def __init__(
        self,
        model: str = DEFAULT_DECISIONS_MODEL,
        *,
        api_key: str | None = None,
        min_probability: float = DEFAULT_MIN_PROBABILITY,
        timeout: float = 20.0,
        client: Any = None,
    ) -> None:
        key = api_key if api_key is not None else os.environ.get("OPENAI_API_KEY")
        if client is None and not key:
            raise LLMConfigError("Chưa có OPENAI_API_KEY cho OpenAI Decisions API.")
        self.model = model.strip() or DEFAULT_DECISIONS_MODEL
        self.min_probability = min_probability
        self.name = f"openai-decisions:{self.model}"
        self._client = (
            client
            if client is not None
            else openai.OpenAI(
                api_key=key,
                base_url=self.base_url,
                organization="",
                project="",
                timeout=timeout,
                max_retries=1,
            )
        )

    def _build_request(
        self, query: str, candidates: Sequence[RankedCandidate]
    ) -> tuple[str, list[dict[str, str]]]:
        blocks = [f"User codebase question:\n{query}\n\nCandidate codebase chunks:"]
        questions: list[dict[str, str]] = []
        for idx, item in enumerate(candidates):
            c = item.chunk
            blocks.append(
                f"[{idx}] {c.file_path}:L{c.start_line}-L{c.end_line} "
                f"({c.kind} {c.symbol})\n{c.content.strip()}"
            )
            questions.append(
                {
                    "type": "predicate",
                    "name": f"c_{idx}",
                    "instructions": (
                        f"Is candidate [{idx}] ({c.file_path} {c.symbol}) directly relevant "
                        "to locating or answering the user's codebase question?"
                    ),
                }
            )
        return "\n\n".join(blocks), questions

    def rerank(
        self, query: str, candidates: Sequence[RankedCandidate], *, top_k: int
    ) -> tuple[list[RankedCandidate], dict[str, Any]]:
        if not candidates:
            return [], {"used_decisions": False}
        decision_input, questions = self._build_request(query, candidates)
        try:
            decision = self._client.decisions.create(
                model=self.model,
                input=decision_input,
                questions=questions,
            )
        except Exception as exc:
            # Never break Q&A if Decisions API has a transient failure; fall back to RRF.
            return list(candidates[:top_k]), {
                "used_decisions": False,
                "fallback_reason": type(exc).__name__,
            }

        probs: dict[str, float] = {}
        for answer in getattr(decision, "answers", None) or []:
            if getattr(answer, "type", None) == "predicate" and getattr(answer, "name", None):
                probs[str(answer.name)] = float(getattr(answer, "probability", 0.0))

        scored: list[RankedCandidate] = []
        for idx, item in enumerate(candidates):
            prob = probs.get(f"c_{idx}", 0.0)
            if prob < self.min_probability:
                continue
            scored.append(replace(item, rerank_score=prob, final_score=prob))
        scored.sort(key=lambda item: (item.final_score, item.rrf_score), reverse=True)

        usage = getattr(decision, "usage", None)
        telemetry: dict[str, Any] = {
            "used_decisions": True,
            "model": getattr(decision, "model", self.model),
            "candidates_in": len(candidates),
            "candidates_kept": len(scored),
            "input_tokens": int(getattr(usage, "input_tokens", 0) or 0),
        }
        return scored[:top_k], telemetry


class TypeSafeJevReranker:
    """Fast System-1 batch reranker powered by TypeSafe AI Jev (`POST /v1/systemone`).

    Evaluates all candidate chunks in a single request using calibrated `noul` probabilities
    (0.0-1.0), pruning irrelevant noise below `min_probability` and falling back to RRF on error.
    """

    endpoint_url = TYPESAFE_SYSTEMONE_URL

    def __init__(
        self,
        model: str = DEFAULT_TYPESAFE_JEV_MODEL,
        *,
        api_key: str | None = None,
        url: str = TYPESAFE_SYSTEMONE_URL,
        min_probability: float = DEFAULT_MIN_PROBABILITY,
        timeout: float = 20.0,
        http_client: httpx.Client | None = None,
    ) -> None:
        key = (
            api_key
            if api_key is not None
            else (os.environ.get("TYPESAFE_API_KEY") or os.environ.get("JEV_API_KEY"))
        )
        if http_client is None and not key:
            raise LLMConfigError("Chưa có TYPESAFE_API_KEY cho TypeSafe Jev Reranker.")
        self.model = model.strip() or DEFAULT_TYPESAFE_JEV_MODEL
        self.endpoint_url = (url or TYPESAFE_SYSTEMONE_URL).strip()
        self.min_probability = min_probability
        self.timeout = timeout
        self._api_key = key or ""
        self._http_client = http_client
        self.name = f"typesafe:{self.model}"

    def _build_payload(
        self, query: str, candidates: Sequence[RankedCandidate]
    ) -> dict[str, Any]:
        blocks = [f"User codebase question:\n{query}\n\nCandidate codebase chunks:"]
        questions: dict[str, dict[str, Any]] = {}
        for idx, item in enumerate(candidates):
            c = item.chunk
            blocks.append(
                f"[{idx}] {c.file_path}:L{c.start_line}-L{c.end_line} "
                f"({c.kind} {c.symbol})\n{c.content.strip()}"
            )
            questions[f"c_{idx}"] = {
                "type": "noul",
                "instructions": (
                    f"Is candidate [{idx}] ({c.file_path} {c.symbol}) directly relevant "
                    "to locating or answering the user's codebase question?"
                ),
                "criteria": {
                    "true": (
                        "Directly implements, defines, raises, handles, or documents "
                        "the queried behavior or call chain."
                    ),
                    "false": (
                        "Unrelated code, boilerplate, or only a test/example reference "
                        "rather than the implementation."
                    ),
                },
            }
        return {
            "model": self.model,
            "state": "\n\n".join(blocks),
            "questions": questions,
        }

    def rerank(
        self, query: str, candidates: Sequence[RankedCandidate], *, top_k: int
    ) -> tuple[list[RankedCandidate], dict[str, Any]]:
        if not candidates:
            return [], {"used_jev": False}
        payload = self._build_payload(query, candidates)
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        try:
            if self._http_client is not None:
                resp = self._http_client.post(
                    self.endpoint_url, json=payload, headers=headers, timeout=self.timeout
                )
            else:
                with httpx.Client(timeout=self.timeout) as client:
                    resp = client.post(self.endpoint_url, json=payload, headers=headers)
            resp.raise_for_status()
            data = resp.json()
        except httpx.HTTPStatusError as exc:
            detail = (exc.response.text or "").strip().replace("\n", " ")[:200]
            reason = f"HTTPStatusError({exc.response.status_code})"
            if detail:
                reason = f"{reason}: {detail}"
            return list(candidates[:top_k]), {
                "used_jev": False,
                "fallback_reason": reason,
            }
        except Exception as exc:
            return list(candidates[:top_k]), {
                "used_jev": False,
                "fallback_reason": type(exc).__name__,
            }

        answers = data.get("answers") if isinstance(data, dict) else {}
        scored: list[RankedCandidate] = []
        for idx, item in enumerate(candidates):
            entry = answers.get(f"c_{idx}") if isinstance(answers, dict) else None
            if not isinstance(entry, dict):
                continue
            if "noul" in entry:
                raw_prob = entry.get("noul")
            elif "probability" in entry:
                raw_prob = entry.get("probability")
            else:
                probs_map = entry.get("probabilities")
                raw_prob = probs_map.get("true", 0.0) if isinstance(probs_map, dict) else 0.0
            prob = float(raw_prob or 0.0)
            if prob < self.min_probability:
                continue
            scored.append(replace(item, rerank_score=prob, final_score=prob))
        scored.sort(key=lambda item: (item.final_score, item.rrf_score), reverse=True)

        usage = data.get("usage") if isinstance(data, dict) else {}
        telemetry: dict[str, Any] = {
            "used_jev": True,
            "model": self.model,
            "candidates_in": len(candidates),
            "candidates_kept": len(scored),
            "input_tokens": int((usage or {}).get("input_tokens", 0) or 0),
        }
        return scored[:top_k], telemetry
