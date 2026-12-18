"""AST and Markdown chunking plus PathJail-safe repository scanning for UC-02 RAG."""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass, replace
from pathlib import Path

from harness.safety.path_jail import PathJail

MAX_INDEXABLE_BYTES = 256_000
MAX_CHUNK_CHARS = 8_000  # ~2-3k token, an toàn dưới giới hạn 8192 token của API embedding
_SKIP_DIRS = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".venv",
        "venv",
        "node_modules",
        ".tox",
        "dist",
        "build",
    }
)
_MD_HEADING_RE = re.compile(r"^(#{1,3})\s+(.+?)\s*$")
_ROOT_DOC_NAMES = frozenset(
    {
        "readme.md",
        "readme.rst",
        "readme.txt",
        "contributing.md",
        "agents.md",
        "changelog.md",
        "pyproject.toml",
    }
)
_DOC_SUFFIXES = frozenset({".md", ".rst", ".txt"})


@dataclass(frozen=True)
class CodeChunk:
    file_path: str
    symbol: str
    kind: str  # "function" | "method" | "class" | "module" | "doc"
    file_type: str  # "python" | "docs"
    start_line: int
    end_line: int
    signature: str
    content: str


def _slice_lines(lines: list[str], start: int, end: int) -> str:
    lo = max(1, start)
    hi = min(len(lines), max(lo, end))
    return "\n".join(lines[lo - 1 : hi])


def _compact_signature(text: str, *, max_lines: int = 3, max_chars: int = 240) -> str:
    kept = [line.strip() for line in text.splitlines() if line.strip()][:max_lines]
    joined = " | ".join(kept)
    if len(joined) > max_chars:
        return joined[: max_chars - 1] + "…"
    return joined


def _node_start_line(node: ast.AST) -> int:
    decorators = getattr(node, "decorator_list", None) or []
    if decorators:
        return min(getattr(d, "lineno", node.lineno) for d in decorators)
    return getattr(node, "lineno", 1)


def _node_signature(node: ast.AST, lines: list[str]) -> str:
    start = getattr(node, "lineno", 1)
    header = lines[start - 1].strip() if 1 <= start <= len(lines) else ""
    doc = ast.get_docstring(node) or ""
    first_doc = next((line.strip() for line in doc.splitlines() if line.strip()), "")
    if first_doc:
        return _compact_signature(f"{header}\n{first_doc}", max_lines=2)
    return _compact_signature(header, max_lines=1)


def chunk_python(file_path: str, source: str) -> list[CodeChunk]:
    """Split a Python file into AST-aligned function, class, method, and module chunks."""
    lines = source.splitlines()
    if not lines:
        return []
    stem = Path(file_path).stem
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return [
            CodeChunk(
                file_path=file_path,
                symbol=f"module:{stem}",
                kind="module",
                file_type="python",
                start_line=1,
                end_line=len(lines),
                signature=_compact_signature(source),
                content=source,
            )
        ]

    chunks: list[CodeChunk] = []
    preamble_end = 0
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            start = _node_start_line(node)
            end = getattr(node, "end_lineno", start) or start
            chunks.append(
                CodeChunk(
                    file_path=file_path,
                    symbol=node.name,
                    kind="function",
                    file_type="python",
                    start_line=start,
                    end_line=end,
                    signature=_node_signature(node, lines),
                    content=_slice_lines(lines, start, end),
                )
            )
        elif isinstance(node, ast.ClassDef):
            c_start = _node_start_line(node)
            c_end = getattr(node, "end_lineno", c_start) or c_start
            methods = [
                item
                for item in node.body
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
            ]
            if not methods:
                chunks.append(
                    CodeChunk(
                        file_path=file_path,
                        symbol=node.name,
                        kind="class",
                        file_type="python",
                        start_line=c_start,
                        end_line=c_end,
                        signature=_node_signature(node, lines),
                        content=_slice_lines(lines, c_start, c_end),
                    )
                )
            else:
                first_method_start = _node_start_line(methods[0])
                header_end = max(c_start, first_method_start - 1)
                chunks.append(
                    CodeChunk(
                        file_path=file_path,
                        symbol=node.name,
                        kind="class",
                        file_type="python",
                        start_line=c_start,
                        end_line=header_end,
                        signature=_node_signature(node, lines),
                        content=_slice_lines(lines, c_start, header_end),
                    )
                )
                for method in methods:
                    m_start = _node_start_line(method)
                    m_end = getattr(method, "end_lineno", m_start) or m_start
                    chunks.append(
                        CodeChunk(
                            file_path=file_path,
                            symbol=f"{node.name}.{method.name}",
                            kind="method",
                            file_type="python",
                            start_line=m_start,
                            end_line=m_end,
                            signature=_node_signature(method, lines),
                            content=_slice_lines(lines, m_start, m_end),
                        )
                    )
        else:
            # Track top-level imports, module docstrings, and constants for dependency questions.
            if not chunks:
                node_end = getattr(node, "end_lineno", node.lineno) or node.lineno
                preamble_end = max(preamble_end, node_end)

    if preamble_end > 0:
        preamble_content = _slice_lines(lines, 1, preamble_end)
        if preamble_content.strip():
            chunks.insert(
                0,
                CodeChunk(
                    file_path=file_path,
                    symbol=f"module:{stem}",
                    kind="module",
                    file_type="python",
                    start_line=1,
                    end_line=preamble_end,
                    signature=_compact_signature(preamble_content),
                    content=preamble_content,
                ),
            )
    elif not chunks:
        chunks.append(
            CodeChunk(
                file_path=file_path,
                symbol=f"module:{stem}",
                kind="module",
                file_type="python",
                start_line=1,
                end_line=len(lines),
                signature=_compact_signature(source),
                content=source,
            )
        )
    return chunks


def chunk_markdown(file_path: str, source: str) -> list[CodeChunk]:
    """Split documentation files by Markdown headings (# / ## / ###) with exact line spans."""
    lines = source.splitlines()
    if not lines:
        return []
    headings: list[tuple[int, str]] = []
    in_fence = False
    for idx, line in enumerate(lines, start=1):
        stripped = line.lstrip()
        if stripped.startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        match = _MD_HEADING_RE.match(line)
        if match:
            headings.append((idx, match.group(2).strip()))

    if not headings:
        return [
            CodeChunk(
                file_path=file_path,
                symbol=Path(file_path).name,
                kind="doc",
                file_type="docs",
                start_line=1,
                end_line=len(lines),
                signature=_compact_signature(source),
                content=source,
            )
        ]

    chunks: list[CodeChunk] = []
    stem = Path(file_path).name
    if headings[0][0] > 1:
        intro = _slice_lines(lines, 1, headings[0][0] - 1)
        if intro.strip():
            chunks.append(
                CodeChunk(
                    file_path=file_path,
                    symbol=stem,
                    kind="doc",
                    file_type="docs",
                    start_line=1,
                    end_line=headings[0][0] - 1,
                    signature=_compact_signature(intro),
                    content=intro,
                )
            )
    for idx, (start_line, title) in enumerate(headings):
        end_line = headings[idx + 1][0] - 1 if idx + 1 < len(headings) else len(lines)
        content = _slice_lines(lines, start_line, end_line)
        if not content.strip():
            continue
        chunks.append(
            CodeChunk(
                file_path=file_path,
                symbol=f"{stem}#{title}",
                kind="doc",
                file_type="docs",
                start_line=start_line,
                end_line=end_line,
                signature=_compact_signature(content, max_lines=2),
                content=content,
            )
        )
    return chunks


def _split_long(chunk: CodeChunk, max_chars: int) -> list[CodeChunk]:
    """Cắt đoạn quá dài thành nhiều phần theo dòng, giữ đúng số dòng để trích dẫn."""
    if len(chunk.content) <= max_chars:
        return [chunk]
    parts: list[CodeChunk] = []
    buf: list[str] = []
    size = 0
    start = chunk.start_line

    def flush(end: int) -> None:
        text = "\n".join(buf)
        parts.append(
            replace(
                chunk,
                symbol=f"{chunk.symbol} (phần {len(parts) + 1})",
                start_line=start,
                end_line=end,
                signature=_compact_signature(text, max_lines=2),
                content=text,
            )
        )

    for offset, line in enumerate(chunk.content.splitlines()):
        line = line[:max_chars]  # một dòng dài bất thường cũng không vượt giới hạn
        if buf and size + len(line) + 1 > max_chars:
            flush(chunk.start_line + offset - 1)
            buf, size, start = [], 0, chunk.start_line + offset
        buf.append(line)
        size += len(line) + 1
    if buf:
        flush(chunk.end_line)
    return parts


def chunk_file(file_path: str, source: str) -> list[CodeChunk]:
    chunks = (
        chunk_python(file_path, source)
        if file_path.endswith(".py")
        else chunk_markdown(file_path, source)
    )
    # API embedding giới hạn 8192 token/đoạn; tài liệu .rst không có heading Markdown
    # (vd docs/tutorial.rst của Bottle ~43k ký tự) sẽ thành một đoạn quá dài và làm hỏng cả lô.
    return [part for chunk in chunks for part in _split_long(chunk, MAX_CHUNK_CHARS)]


def _is_indexable(rel_posix: str) -> bool:
    low = rel_posix.lower()
    if low.endswith(".py"):
        return True
    parts = low.split("/")
    if len(parts) == 1 and parts[0] in _ROOT_DOC_NAMES:
        return True
    if parts[0] == "docs" and Path(low).suffix in _DOC_SUFFIXES:
        return True
    if parts[-1] in ("readme.md", "agents.md", "contributing.md"):
        return True
    return False


def iter_indexable_files(
    jail: PathJail, *, max_file_bytes: int = MAX_INDEXABLE_BYTES
) -> list[tuple[str, Path]]:
    """Return `(rel_posix, abs_path)` for all safe Python and docs files inside PathJail."""
    results: list[tuple[str, Path]] = []

    def walk(directory: Path) -> None:
        try:
            children = sorted(directory.iterdir(), key=lambda p: p.name.casefold())
        except OSError:
            return
        for child in children:
            if child.is_symlink() or jail.is_denied(child):
                continue
            if child.is_dir():
                if child.name in _SKIP_DIRS or child.name.startswith("."):
                    continue
                walk(child)
                continue
            if not child.is_file():
                continue
            try:
                if child.stat().st_size > max_file_bytes:
                    continue
                rel = jail.relative(child)
            except OSError:
                continue
            if _is_indexable(rel):
                results.append((rel, child))

    walk(jail.root)
    return results
