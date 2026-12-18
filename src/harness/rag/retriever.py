"""Two-stage CodebaseRetriever: incremental SQLite Hybrid RRF + optional Decisions reranker."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
import re
import sqlite3
from typing import Any

from harness.safety.path_jail import PathJail

from .embedder import Embedder, LocalHashEmbedder
from .reranker import NoopReranker, RankedCandidate, Reranker
from .store import RagStore, SyncStats

RRF_K = 60
DEFAULT_INDEX_RELPATH = ".harness/rag_index.sqlite3"
ORIGINAL_QUERY_WEIGHT = 0.25
TEST_OR_EXAMPLE_WEIGHT = 0.6
HINT_FILE_BOOST = 0.012
HINT_LOCATION_BOOST = 0.015
_TEST_QUERY_RE = re.compile(r"\b(tests?|pytest|unittest|fixtures?|examples?)\b", re.I)


def _is_test_or_example_path(file_path: str) -> bool:
    parts = file_path.lower().replace("\\", "/").split("/")
    return (
        any(p in ("tests", "test", "examples", "example") for p in parts[:-1])
        or parts[-1].startswith("test_")
    )


@dataclass(frozen=True)
class RetrievalResult:
    query: str
    hits: list[RankedCandidate]
    sync_stats: SyncStats | None = None
    embedder_name: str = ""
    reranker_name: str = ""
    telemetry: dict[str, Any] = field(default_factory=dict)

    def format_hints(self, *, max_items: int = 5) -> str:
        """Compact candidate locator hints for the Q&A agent (saves prompt tokens)."""
        if not self.hits:
            return "(Không có ứng viên RAG phù hợp trong chỉ mục.)"
        lines: list[str] = []
        for idx, item in enumerate(self.hits[:max_items], start=1):
            c = item.chunk
            score_tag = (
                f"prob={item.rerank_score:.2f}"
                if item.rerank_score is not None
                else f"rrf={item.rrf_score:.4f}"
            )
            lines.append(
                f"{idx}. {c.file_path}:L{c.start_line}-L{c.end_line} | "
                f"{c.kind} `{c.symbol}` ({score_tag}) — {c.signature}"
            )
        return "\n".join(lines)


class CodebaseRetriever:
    """Hybrid (Dense Vector + FTS5 BM25 via RRF) locator with optional System-1 reranking."""

    def __init__(
        self,
        jail: PathJail,
        *,
        embedder: Embedder | None = None,
        reranker: Reranker | None = None,
        db_path: str | Path | None = None,
        seed_db_path: str | Path | None = None,
    ) -> None:
        self.jail = jail
        self.embedder: Embedder = embedder or LocalHashEmbedder()
        self.reranker: Reranker = reranker or NoopReranker()
        resolved_db = db_path if db_path is not None else (jail.root / DEFAULT_INDEX_RELPATH)
        if (
            seed_db_path is not None
            and str(resolved_db) != ":memory:"
            and not Path(resolved_db).exists()
            and Path(seed_db_path).is_file()
        ):
            target = Path(resolved_db)
            target.parent.mkdir(parents=True, exist_ok=True)
            with sqlite3.connect(seed_db_path) as src, sqlite3.connect(target) as dst:
                src.backup(dst)
        self.store = RagStore(resolved_db)

    def close(self) -> None:
        self.store.close()

    def sync(self) -> SyncStats:
        return self.store.sync(self.jail, self.embedder)

    def retrieve(
        self,
        query: str,
        *,
        extra_queries: Sequence[str] = (),
        hint_files: Sequence[str] = (),
        hint_locations: Sequence[tuple[str, int]] = (),
        top_k: int = 5,
        candidate_k: int = 36,
        auto_sync: bool = True,
    ) -> RetrievalResult:
        sync_stats = self.sync() if auto_sync else None
        q_clean = query.strip()
        if not q_clean:
            return RetrievalResult(
                query=query,
                hits=[],
                sync_stats=sync_stats,
                embedder_name=self.embedder.name,
                reranker_name=self.reranker.name,
            )

        extras: list[str] = []
        for extra in extra_queries:
            cleaned = extra.strip()
            if cleaned and cleaned != q_clean and cleaned not in extras:
                extras.append(cleaned)

        # When an LLM-rewritten query exists, give it primary weight and keep the original
        # query at lower weight so Vietnamese docs still match without drowning code RRF.
        weighted_queries: list[tuple[str, float]] = (
            [(q_clean, ORIGINAL_QUERY_WEIGHT)] + [(q, 1.0) for q in extras]
            if extras
            else [(q_clean, 1.0)]
        )
        queries = [q for q, _ in weighted_queries]
        search_limit = max(candidate_k, 40)

        vectors = self.embedder.embed(queries)
        rrf_scores: dict[int, float] = {}
        for (q_text, weight), q_vec in zip(weighted_queries, vectors, strict=True):
            for rank, (cid, _score) in enumerate(
                self.store.search_fts(q_text, limit=search_limit), start=1
            ):
                rrf_scores[cid] = rrf_scores.get(cid, 0.0) + weight / (RRF_K + rank)
            for rank, (cid, score) in enumerate(
                self.store.search_vector(q_vec, limit=search_limit), start=1
            ):
                if score > 0.0:
                    rrf_scores[cid] = rrf_scores.get(cid, 0.0) + weight / (RRF_K + rank)

        if hint_locations:
            for cid in self.store.find_chunks_at(hint_locations, limit=8):
                rrf_scores[cid] = rrf_scores.get(cid, 0.0) + HINT_LOCATION_BOOST

        pool_limit = max(candidate_k * 2, 60)
        ordered_ids = sorted(rrf_scores, key=lambda cid: rrf_scores[cid], reverse=True)[
            :pool_limit
        ]
        chunks = self.store.fetch_chunks(ordered_ids)
        q_low = " ".join(queries).casefold()
        penalize_tests = not bool(_TEST_QUERY_RE.search(q_low))
        hint_file_set = {
            f.strip().replace("\\", "/").casefold() for f in hint_files if f and f.strip()
        }
        candidates: list[RankedCandidate] = []
        for chunk in chunks:
            base = rrf_scores[chunk.id]
            if penalize_tests and _is_test_or_example_path(chunk.file_path):
                base *= TEST_OR_EXAMPLE_WEIGHT
            if hint_file_set and chunk.file_path.casefold() in hint_file_set:
                base += HINT_FILE_BOOST
            # Boost exact symbol/filename mentions when the user names them directly.
            symbol_leaf = chunk.symbol.split(".")[-1].casefold()
            if len(symbol_leaf) >= 3 and symbol_leaf in q_low:
                base += 0.02
            if chunk.file_path.casefold() in q_low:
                base += 0.015
            candidates.append(RankedCandidate(chunk=chunk, rrf_score=base, final_score=base))
        candidates.sort(key=lambda item: item.final_score, reverse=True)
        candidates = candidates[:candidate_k]

        ranked, telemetry = self.reranker.rerank(q_clean, candidates, top_k=top_k)
        return RetrievalResult(
            query=q_clean,
            hits=ranked,
            sync_stats=sync_stats,
            embedder_name=self.embedder.name,
            reranker_name=self.reranker.name,
            telemetry=telemetry,
        )
