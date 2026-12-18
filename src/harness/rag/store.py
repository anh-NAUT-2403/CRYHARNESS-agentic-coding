"""Single-file SQLite store with incremental SHA-256 sync, FTS5 BM25, and vector search."""

from __future__ import annotations

import array
import hashlib
import re
import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from harness.safety.path_jail import PathJail

from .chunker import CodeChunk, chunk_file, iter_indexable_files
from .embedder import Embedder

SCHEMA_VERSION = "1"
_TOKEN_RE = re.compile(r"[A-Za-z0-9_\u00C0-\u024F\u1E00-\u1EFF]+")
_CAMEL_SPLIT_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z]|\b)|[A-Z]?[a-z]+|[0-9]+")


@dataclass(frozen=True)
class StoredChunk:
    id: int
    file_path: str
    symbol: str
    kind: str
    file_type: str
    start_line: int
    end_line: int
    signature: str
    content: str


@dataclass(frozen=True)
class SyncStats:
    added: int = 0
    updated: int = 0
    removed: int = 0
    unchanged: int = 0
    total_chunks: int = 0
    rebuilt: bool = False


def _pack_vector(vec: Sequence[float]) -> bytes:
    arr = array.array("f", vec)
    return arr.tobytes()


def _dot_product(blob: bytes, query_vec: array.array) -> float:
    vec = array.array("f")
    vec.frombytes(blob)
    if len(vec) != len(query_vec):
        return 0.0
    return sum(a * b for a, b in zip(vec, query_vec, strict=False))


def _expanded_symbol_terms(text: str) -> str:
    """Append snake_case and camelCase parts so both exact and sub-token FTS5 lookups match."""
    extras: list[str] = []
    for tok in _TOKEN_RE.findall(text):
        for part in tok.split("_"):
            if part and part != tok:
                extras.append(part)
            for piece in _CAMEL_SPLIT_RE.findall(part):
                if piece and piece.lower() != part.lower():
                    extras.append(piece)
    return f"{text} {' '.join(extras)}" if extras else text


_QUOTED_PHRASE_RE = re.compile(r'"([^"\n]{2,60})"|\'([^\'\n]{2,60})\'')


def _build_fts_query(query: str) -> str:
    terms: list[str] = []
    for match in _QUOTED_PHRASE_RE.finditer(query):
        phrase_tokens = [
            tok.lower()
            for tok in _TOKEN_RE.findall(match.group(1) or match.group(2) or "")
            if len(tok) >= 2
        ]
        if 2 <= len(phrase_tokens) <= 5:
            phrase = " ".join(phrase_tokens)
            if phrase not in terms:
                terms.append(phrase)
    for raw in _TOKEN_RE.findall(query):
        low = raw.lower()
        if len(low) >= 2 and low not in terms:
            terms.append(low)
        for part in raw.split("_"):
            p = part.lower()
            if len(p) >= 2 and p not in terms:
                terms.append(p)
        if len(terms) >= 64:
            break
    if not terms:
        return ""
    return " OR ".join(f'"{tok}"' for tok in terms[:64])


class RagStore:
    """SQLite-backed hybrid index (FTS5 + dense vectors) with incremental SHA-256 updates."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def close(self) -> None:
        self._conn.close()

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS indexed_files (
                file_path TEXT PRIMARY KEY,
                sha256 TEXT NOT NULL,
                chunk_count INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                file_path TEXT NOT NULL,
                symbol TEXT NOT NULL,
                kind TEXT NOT NULL,
                file_type TEXT NOT NULL,
                start_line INTEGER NOT NULL,
                end_line INTEGER NOT NULL,
                signature TEXT NOT NULL,
                content TEXT NOT NULL,
                embedding BLOB NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_chunks_file ON chunks(file_path);
            CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                file_path,
                symbol,
                content,
                tokenize='unicode61 tokenchars _'
            );
            """
        )
        self._conn.commit()

    def _meta(self, key: str) -> str | None:
        row = self._conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return row["value"] if row else None

    def _set_meta(self, key: str, value: str) -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)", (key, value)
        )

    def _reset_index(self, embedder_name: str) -> None:
        self._conn.executescript(
            """
            DELETE FROM chunks_fts;
            DELETE FROM chunks;
            DELETE FROM indexed_files;
            """
        )
        self._set_meta("schema_version", SCHEMA_VERSION)
        self._set_meta("embedder_name", embedder_name)
        self._conn.commit()

    def _delete_file_chunks(self, file_path: str) -> None:
        rows = self._conn.execute(
            "SELECT id FROM chunks WHERE file_path = ?", (file_path,)
        ).fetchall()
        for row in rows:
            self._conn.execute("DELETE FROM chunks_fts WHERE rowid = ?", (row["id"],))
        self._conn.execute("DELETE FROM chunks WHERE file_path = ?", (file_path,))
        self._conn.execute("DELETE FROM indexed_files WHERE file_path = ?", (file_path,))

    def _insert_file_chunks(
        self, file_path: str, sha256: str, chunks: list[CodeChunk], vectors: list[list[float]]
    ) -> None:
        for chunk, vec in zip(chunks, vectors, strict=True):
            cur = self._conn.execute(
                """
                INSERT INTO chunks(
                    file_path, symbol, kind, file_type, start_line, end_line,
                    signature, content, embedding
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    chunk.file_path,
                    chunk.symbol,
                    chunk.kind,
                    chunk.file_type,
                    chunk.start_line,
                    chunk.end_line,
                    chunk.signature,
                    chunk.content,
                    _pack_vector(vec),
                ),
            )
            chunk_id = cur.lastrowid
            self._conn.execute(
                "INSERT INTO chunks_fts(rowid, file_path, symbol, content) VALUES (?, ?, ?, ?)",
                (
                    chunk_id,
                    _expanded_symbol_terms(chunk.file_path),
                    _expanded_symbol_terms(chunk.symbol),
                    _expanded_symbol_terms(chunk.content),
                ),
            )
        self._conn.execute(
            "INSERT OR REPLACE INTO indexed_files(file_path, sha256, chunk_count) VALUES (?, ?, ?)",
            (file_path, sha256, len(chunks)),
        )

    def sync(self, jail: PathJail, embedder: Embedder) -> SyncStats:
        """Incrementally index only new/changed files and prune removed files."""
        rebuilt = False
        if (
            self._meta("embedder_name") != embedder.name
            or self._meta("schema_version") != SCHEMA_VERSION
        ):
            self._reset_index(embedder.name)
            rebuilt = True

        existing = {
            row["file_path"]: row["sha256"]
            for row in self._conn.execute("SELECT file_path, sha256 FROM indexed_files").fetchall()
        }
        current_files = iter_indexable_files(jail)
        seen_paths: set[str] = set()
        to_index: list[tuple[str, str, list[CodeChunk], bool]] = []
        unchanged = 0

        for rel, abs_path in current_files:
            seen_paths.add(rel)
            try:
                raw = abs_path.read_bytes()
                text = raw.decode("utf-8")
            except (OSError, UnicodeDecodeError):
                continue
            digest = hashlib.sha256(raw).hexdigest()
            if existing.get(rel) == digest:
                unchanged += 1
                continue
            chunks = chunk_file(rel, text)
            to_index.append((rel, digest, chunks, rel in existing))

        removed_paths = sorted(set(existing) - seen_paths)
        for rel in removed_paths:
            self._delete_file_chunks(rel)

        # Embed all new/updated chunks in one batched call to minimize API round-trips.
        all_texts = [
            f"{chunk.file_path} | {chunk.symbol} ({chunk.kind})\n{chunk.content}"
            for _, _, chunks, _ in to_index
            for chunk in chunks
        ]
        all_vectors = embedder.embed(all_texts) if all_texts else []

        offset = 0
        added = 0
        updated = 0
        for rel, digest, chunks, existed in to_index:
            vecs = all_vectors[offset : offset + len(chunks)]
            offset += len(chunks)
            if existed:
                self._delete_file_chunks(rel)
                updated += 1
            else:
                added += 1
            self._insert_file_chunks(rel, digest, chunks, vecs)

        self._conn.commit()
        total = self._conn.execute("SELECT COUNT(*) AS n FROM chunks").fetchone()["n"]
        return SyncStats(
            added=added,
            updated=updated,
            removed=len(removed_paths),
            unchanged=unchanged,
            total_chunks=int(total),
            rebuilt=rebuilt,
        )

    def search_fts(self, query: str, *, limit: int = 20) -> list[tuple[int, float]]:
        fts_query = _build_fts_query(query)
        if not fts_query:
            return []
        try:
            rows = self._conn.execute(
                """
                SELECT rowid AS id, bm25(chunks_fts, 2.0, 4.0, 1.0) AS score
                FROM chunks_fts
                WHERE chunks_fts MATCH ?
                ORDER BY score ASC
                LIMIT ?
                """,
                (fts_query, limit),
            ).fetchall()
        except sqlite3.OperationalError:
            return []
        return [(int(row["id"]), float(-row["score"])) for row in rows]

    def search_vector(
        self, query_vector: Sequence[float], *, limit: int = 20
    ) -> list[tuple[int, float]]:
        q_arr = array.array("f", query_vector)
        if not q_arr:
            return []
        # shortcut: linear scan is <5ms for <=10k LOC repos; upgrade to sqlite-vec if >50k chunks
        rows = self._conn.execute("SELECT id, embedding FROM chunks").fetchall()
        scored = [(int(row["id"]), _dot_product(row["embedding"], q_arr)) for row in rows]
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:limit]

    def find_chunks_at(
        self, locations: Sequence[tuple[str, int]], *, limit: int = 8
    ) -> list[int]:
        """Find the tightest indexed chunk containing each `(file_path, line)` hint."""
        found: list[int] = []
        for raw_path, line in locations:
            if len(found) >= limit or line < 1:
                break
            rel = raw_path.strip().replace("\\", "/")
            if not rel:
                continue
            row = self._conn.execute(
                """
                SELECT id FROM chunks
                WHERE file_path = ? AND start_line <= ? AND end_line >= ?
                ORDER BY (end_line - start_line) ASC
                LIMIT 1
                """,
                (rel, int(line), int(line)),
            ).fetchone()
            if row is not None:
                cid = int(row["id"])
                if cid not in found:
                    found.append(cid)
        return found

    def fetch_chunks(self, chunk_ids: Sequence[int]) -> list[StoredChunk]:
        if not chunk_ids:
            return []
        placeholders = ",".join("?" for _ in chunk_ids)
        rows = self._conn.execute(
            f"""
            SELECT id, file_path, symbol, kind, file_type, start_line, end_line, signature, content
            FROM chunks
            WHERE id IN ({placeholders})
            """,
            list(chunk_ids),
        ).fetchall()
        by_id = {
            int(row["id"]): StoredChunk(
                id=int(row["id"]),
                file_path=row["file_path"],
                symbol=row["symbol"],
                kind=row["kind"],
                file_type=row["file_type"],
                start_line=int(row["start_line"]),
                end_line=int(row["end_line"]),
                signature=row["signature"],
                content=row["content"],
            )
            for row in rows
        }
        return [by_id[cid] for cid in chunk_ids if cid in by_id]
