"""UC-02 Codebase RAG package: AST/MD chunking, SQLite hybrid store, and Decisions reranker."""

from .chunker import CodeChunk, chunk_file, chunk_markdown, chunk_python, iter_indexable_files
from .embedder import (
    DEFAULT_OPENAI_EMBEDDING_MODEL,
    Embedder,
    EmbedderError,
    LocalHashEmbedder,
    OpenAIEmbedder,
)
from .reranker import (
    DEFAULT_DECISIONS_MODEL,
    DEFAULT_MIN_PROBABILITY,
    DEFAULT_TYPESAFE_JEV_MODEL,
    TYPESAFE_SYSTEMONE_URL,
    NoopReranker,
    OpenAIDecisionsReranker,
    RankedCandidate,
    Reranker,
    TypeSafeJevReranker,
)
from .retriever import DEFAULT_INDEX_RELPATH, CodebaseRetriever, RetrievalResult
from .store import RagStore, StoredChunk, SyncStats

__all__ = [
    "CodeChunk",
    "CodebaseRetriever",
    "DEFAULT_DECISIONS_MODEL",
    "DEFAULT_INDEX_RELPATH",
    "DEFAULT_MIN_PROBABILITY",
    "DEFAULT_OPENAI_EMBEDDING_MODEL",
    "DEFAULT_TYPESAFE_JEV_MODEL",
    "Embedder",
    "EmbedderError",
    "LocalHashEmbedder",
    "NoopReranker",
    "OpenAIDecisionsReranker",
    "OpenAIEmbedder",
    "RagStore",
    "RankedCandidate",
    "Reranker",
    "RetrievalResult",
    "StoredChunk",
    "SyncStats",
    "TYPESAFE_SYSTEMONE_URL",
    "TypeSafeJevReranker",
    "chunk_file",
    "chunk_markdown",
    "chunk_python",
    "iter_indexable_files",
]
