"""Tool đọc hệ thống file: list_dir, read_file. Mọi đường dẫn đi qua PathJail."""

from __future__ import annotations

import ast
import hashlib
from typing import ClassVar

from pydantic import BaseModel, ConfigDict, Field

from harness.prompts import load_messages
from harness.safety.path_jail import PathJail, PathViolation

from .base import Scope, Tool, ToolResult

# Thư mục nhiễu: không giúp phân loại issue và làm tốn context
SKIP_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        "__pycache__",
        "node_modules",
        ".venv",
        "venv",
        ".tox",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        ".idea",
        ".vscode",
        "dist",
        "build",
    }
)

MAX_LIST_ENTRIES = 200
MAX_READ_LINES = 400
MAX_READ_BYTES = 64 * 1024
MAX_FILE_BYTES = 2 * 1024 * 1024
MAX_LINE_CHARS = 500
READ_CACHE_PREFIX = "[Đã đọc]"
_PROMPTS = load_messages("tools.yaml")


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ListDirArgs(_Strict):
    path: str = Field(default=".", description=_PROMPTS["list_path"])


class ListDir(Tool):
    name: ClassVar[str] = "list_dir"
    description: ClassVar[str] = _PROMPTS["list_dir"]
    scope: ClassVar[Scope] = Scope.READ
    input_model = ListDirArgs

    def __init__(self, jail: PathJail) -> None:
        self.jail = jail

    def run(self, args: ListDirArgs) -> ToolResult:
        try:
            target = self.jail.resolve(args.path)
        except PathViolation as exc:
            return ToolResult.error(str(exc))
        if not target.exists():
            return ToolResult.error(f"'{args.path}' không tồn tại")
        if not target.is_dir():
            return ToolResult.error(f"'{args.path}' là file, không phải thư mục; dùng read_file")
        names = []
        for child in sorted(target.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower())):
            if child.name in SKIP_DIRS or self.jail.is_denied(child):
                continue
            names.append(child.name + ("/" if child.is_dir() else ""))
        truncated = len(names) > MAX_LIST_ENTRIES
        shown = names[:MAX_LIST_ENTRIES]
        header = f"{self.jail.relative(target)}/ ({len(names)} mục)"
        body = "\n".join(shown) if shown else "(rỗng)"
        if truncated:
            body += f"\n... đã cắt bớt: hiển thị {MAX_LIST_ENTRIES}/{len(names)} mục"
        return ToolResult.success(f"{header}\n{body}", truncated)


class ReadFileArgs(_Strict):
    refresh: bool = Field(default=False, description=_PROMPTS["read_refresh"])
    path: str = Field(description=_PROMPTS["read_path"])
    start_line: int = Field(default=1, ge=1, description=_PROMPTS["read_start"])
    end_line: int | None = Field(
        default=None,
        ge=1,
        description=_PROMPTS["read_end"].format(max_lines=MAX_READ_LINES),
    )


def _enclosing_function(tree: ast.AST | None, lineno: int) -> tuple[str, int] | None:
    """Trả về (tên hàm, end_lineno) của hàm/method trong cùng còn kéo dài quá `lineno`."""
    if tree is None:
        return None
    best: tuple[int, str, int] | None = None
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            end_lineno = node.end_lineno or node.lineno
            if node.lineno <= lineno < end_lineno:
                span = end_lineno - node.lineno
                if best is None or span < best[0]:
                    best = (span, node.name, end_lineno)
    return (best[1], best[2]) if best is not None else None


class ReadFile(Tool):
    name: ClassVar[str] = "read_file"
    description: ClassVar[str] = _PROMPTS["read_file"]
    scope: ClassVar[Scope] = Scope.READ
    input_model = ReadFileArgs

    def __init__(self, jail: PathJail) -> None:
        self.jail = jail
        self.cache: dict[tuple[str, str], list[tuple[int, int, int, int]]] = {}
        self.step = 0
        self.cache_enabled = True

    def run(self, args: ReadFileArgs) -> ToolResult:
        try:
            target = self.jail.resolve(args.path)
        except PathViolation as exc:
            return ToolResult.error(str(exc))
        if not target.exists():
            return ToolResult.error(f"'{args.path}' không tồn tại")
        if target.is_dir():
            return ToolResult.error(f"'{args.path}' là thư mục; dùng list_dir")
        size = target.stat().st_size
        if size > MAX_FILE_BYTES:
            return ToolResult.error(f"file quá lớn ({size} byte); hãy dùng search_code")
        with target.open("rb") as fh:
            if b"\x00" in fh.read(8192):
                return ToolResult.error("file nhị phân; không thể hiển thị")
        end_limit = args.start_line + MAX_READ_LINES - 1
        end = min(args.end_line, end_limit) if args.end_line else end_limit
        if end < args.start_line:
            return ToolResult.error("end_line phải >= start_line")

        rel = self.jail.relative(target)
        raw = target.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        text_lines = raw.decode("utf-8", errors="replace").splitlines()
        total = len(text_lines)
        if total == 0:
            return ToolResult.success(f"{rel} (file rỗng)")
        if args.start_line > total:
            return ToolResult.error(f"start_line {args.start_line} vượt cuối file ({total} dòng)")

        start_line = args.start_line
        wanted_end = min(args.end_line, total) if args.end_line else total

        tree: ast.AST | None = None
        if target.suffix.lower() == ".py":
            try:
                tree = ast.parse("\n".join(text_lines))
            except (SyntaxError, ValueError):
                tree = None

        actual_end = min(end, total)
        if args.end_line is not None:
            cut = _enclosing_function(tree, actual_end)
            if cut is not None:
                extended = min(cut[1], end_limit, total)
                if extended > actual_end:
                    actual_end = extended
                    end = max(end, extended)
                wanted_end = max(wanted_end, min(cut[1], total))

        cache_key = (rel, digest)
        if self.cache_enabled and not args.refresh:
            for prev_start, prev_end, prev_req_end, prev_step in self.cache.get(cache_key, ()):
                if (prev_start <= start_line and actual_end <= prev_end) or (
                    prev_start == start_line and prev_req_end == end
                ):
                    return ToolResult.success(
                        f"{READ_CACHE_PREFIX} "
                        + _PROMPTS["read_unchanged"].format(
                            path=args.path,
                            start=start_line,
                            end=min(actual_end, prev_end),
                            step=prev_step,
                        )
                    )

        out: list[str] = []
        used = 0
        for lineno in range(start_line, actual_end + 1):
            text = text_lines[lineno - 1]
            if len(text) > MAX_LINE_CHARS:
                text = text[:MAX_LINE_CHARS] + " ...[dòng đã cắt bớt]"
            rendered = f"{lineno:>5}\t{text}"
            if used + len(rendered) > MAX_READ_BYTES:
                break
            used += len(rendered) + 1
            out.append(rendered)
        last_shown = start_line + len(out) - 1
        truncated = last_shown < wanted_end
        header = f"{rel} (dòng {start_line}-{last_shown}/{total})"
        body = "\n".join(out)
        cut_after = _enclosing_function(tree, last_shown)
        if cut_after is not None:
            body += (
                f"\n... hàm `{cut_after[0]}` còn tiếp tới L{cut_after[1]}; "
                f"gọi lại với start_line={last_shown + 1}"
            )
            truncated = True
        elif truncated:
            body += f"\n... đã giới hạn đầu ra; gọi lại với start_line={last_shown + 1}"
        content = f"{header}\n{body}"
        self.cache.setdefault(cache_key, []).append((start_line, last_shown, end, self.step))
        return ToolResult.success(content, truncated)
