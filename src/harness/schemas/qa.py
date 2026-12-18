"""Schemas and deterministic citation validator for UC-02 (Codebase Q&A)."""

from __future__ import annotations

import ast
import re
from pathlib import PurePosixPath

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from harness.safety.path_jail import PathJail, PathViolation
from harness.schemas.issue import NonEmptyStr

NOT_FOUND_PHRASE = "không tìm thấy trong repo"
_INLINE_CITATION_RE = re.compile(
    r"(?<![A-Za-z0-9_./-])([A-Za-z0-9_./-]+\.[A-Za-z0-9_]+):L(\d+)(?:-L?(\d+))?"
)
_WORD_RE = re.compile(r"[A-Za-z0-9_]{2,}")


def _normalize_rel_path(raw: str) -> str:
    cleaned = raw.strip().replace("\\", "/")
    if cleaned.startswith("./"):
        cleaned = cleaned[2:]
    if not cleaned or cleaned.startswith("/") or ".." in PurePosixPath(cleaned).parts:
        raise ValueError(f"Đường dẫn trích dẫn không hợp lệ: {raw!r}")
    return str(PurePosixPath(cleaned))


class Citation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: NonEmptyStr = Field(description="Đường dẫn tương đối POSIX trong repo.")
    start_line: int = Field(ge=1, description="Dòng bắt đầu (1-based).")
    end_line: int = Field(ge=1, description="Dòng kết thúc (1-based, >= start_line).")
    symbol: str = Field(default="", description="Tên hàm/lớp/mục tài liệu liên quan (nếu có).")
    reason: str = Field(default="", description="Lý do trích dẫn đoạn này.")

    @field_validator("path")
    @classmethod
    def _clean_path(cls, value: str) -> str:
        return _normalize_rel_path(value)

    @model_validator(mode="after")
    def _check_range(self) -> Citation:
        if self.end_line < self.start_line:
            raise ValueError(
                f"end_line ({self.end_line}) phải lớn hơn hoặc bằng start_line ({self.start_line})."
            )
        return self

    @property
    def ref(self) -> str:
        return f"{self.path}:L{self.start_line}-L{self.end_line}"


class CodebaseAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    found: bool = Field(
        description="True nếu tìm thấy bằng chứng trong repo; False nếu chức năng không tồn tại."
    )
    answer: NonEmptyStr = Field(
        description=(
            "Câu trả lời tiếng Việt dựa trên code đã đọc, kèm trích dẫn dạng "
            "`path/to/file.py:L12-L40`. Nếu không tìm thấy, ghi rõ 'không tìm thấy trong repo'."
        )
    )
    citations: list[Citation] = Field(
        default_factory=list,
        max_length=12,
        description="Danh sách trích dẫn đã được kiểm chứng bằng read_file.",
    )

    @model_validator(mode="after")
    def _check_found_contract(self) -> CodebaseAnswer:
        if self.found and not self.citations:
            raise ValueError(
                "Khi found=True bắt buộc có ít nhất 1 trích dẫn (citations) hợp lệ."
            )
        return self

    def format_markdown(self) -> str:
        text = self.answer.strip()
        if not self.found and NOT_FOUND_PHRASE not in text.casefold():
            text = f"Không tìm thấy trong repo. {text}"
        if not self.citations:
            return text
        missing_refs = [c for c in self.citations if c.ref not in text]
        if not missing_refs:
            return text
        refs_block = "\n".join(
            f"- `{c.ref}`"
            + (f" (`{c.symbol}`)" if c.symbol else "")
            + (f" — {c.reason}" if c.reason else "")
            for c in self.citations
        )
        return f"{text}\n\nNguồn trích dẫn:\n{refs_block}"


def extract_inline_citations(text: str) -> list[tuple[str, int, int]]:
    """Extract `path/to/file.py:L12-L40` (or `:L12`) references from prose."""
    found: list[tuple[str, int, int]] = []
    for match in _INLINE_CITATION_RE.finditer(text):
        path = match.group(1)
        start = int(match.group(2))
        end = int(match.group(3)) if match.group(3) else start
        found.append((path, start, end))
    return found


def _symbol_matches_snippet(symbol: str, snippet: str) -> bool:
    clean = symbol.strip()
    if not clean or clean.startswith("module:"):
        return True
    # Strip class prefix (`Cart.add_item` -> `add_item`) or doc prefix (`README#Run` -> `Run`).
    leaf = clean.split("#")[-1].split(".")[-1].strip()
    if not leaf:
        return True
    if leaf.casefold() in snippet.casefold():
        return True
    words = [w.casefold() for w in _WORD_RE.findall(leaf)]
    if words and any(word in snippet.casefold() for word in words):
        return True
    return False


def _symbol_spans_range_in_ast(tree: ast.AST, symbol: str, start: int, end: int) -> bool:
    clean = symbol.strip().split("#")[-1].strip()
    if not clean:
        return False
    qualified = "." in clean

    def visit(node: ast.AST, scope: list[str]) -> bool:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                qualname = ".".join([*scope, child.name])
                matched = (
                    (qualname == clean or qualname.endswith("." + clean))
                    if qualified
                    else child.name == clean
                )
                if matched:
                    node_start = min([child.lineno, *(d.lineno for d in child.decorator_list)])
                    node_end = child.end_lineno or child.lineno
                    if node_start <= start and end <= node_end:
                        return True
                if visit(child, [*scope, child.name]):
                    return True
            elif visit(child, scope):
                return True
        return False

    return visit(tree, [])


def validate_citations(
    answer: CodebaseAnswer,
    jail: PathJail,
    *,
    inspected_files: set[str] | None = None,
) -> list[str]:
    """Deterministically verify every structured and inline citation against real files."""
    errors: list[str] = []
    cache: dict[str, list[str]] = {}
    ast_cache: dict[str, ast.AST | None] = {}

    def load_ast(rel_path: str, lines: list[str]) -> ast.AST | None:
        if rel_path not in ast_cache:
            try:
                ast_cache[rel_path] = ast.parse("\n".join(lines))
            except (SyntaxError, ValueError):
                ast_cache[rel_path] = None
        return ast_cache[rel_path]

    def load_lines(rel_path: str) -> list[str] | None:
        if rel_path in cache:
            return cache[rel_path]
        try:
            target = jail.resolve(rel_path)
        except PathViolation as exc:
            errors.append(f"Trích dẫn ngoài phạm vi hoặc bị cấm ({rel_path}): {exc}")
            return None
        if not target.is_file():
            errors.append(f"File trích dẫn không tồn tại: {rel_path}")
            return None
        try:
            lines = target.read_text(encoding="utf-8").splitlines()
        except (OSError, UnicodeDecodeError):
            errors.append(f"Không đọc được file trích dẫn: {rel_path}")
            return None
        cache[rel_path] = lines
        return lines

    def check_span(rel_path: str, start: int, end: int, symbol: str = "") -> None:
        if end < start or start < 1:
            errors.append(f"Khoảng dòng không hợp lệ cho {rel_path}:L{start}-L{end}")
            return
        lines = load_lines(rel_path)
        if lines is None:
            return
        total = len(lines)
        if total == 0 or start > total or end > total:
            errors.append(
                f"Dòng trích dẫn vượt phạm vi {rel_path}:L{start}-L{end} (file có {total} dòng)."
            )
            return
        snippet = "\n".join(lines[start - 1 : end])
        if not snippet.strip():
            errors.append(f"Đoạn trích dẫn {rel_path}:L{start}-L{end} chỉ chứa dòng trống.")
            return
        if symbol and not _symbol_matches_snippet(symbol, snippet):
            tree = load_ast(rel_path, lines) if rel_path.endswith(".py") else None
            if tree is None or not _symbol_spans_range_in_ast(tree, symbol, start, end):
                errors.append(
                    f"Đoạn {rel_path}:L{start}-L{end} không chứa symbol/nội dung '{symbol}'."
                )
        if inspected_files is not None and rel_path not in inspected_files:
            errors.append(
                f"File '{rel_path}' chưa được kiểm chứng bằng read_file trước khi trích dẫn."
            )

    for citation in answer.citations:
        check_span(citation.path, citation.start_line, citation.end_line, citation.symbol)

    for raw_path, start, end in extract_inline_citations(answer.answer):
        try:
            norm = _normalize_rel_path(raw_path)
        except ValueError as exc:
            errors.append(str(exc))
            continue
        check_span(norm, start, end)

    return errors
