"""search_code: tìm theo regex/chuỗi trong repo. Dùng ripgrep nếu có, không thì fallback Python.

Cả hai đường đều: chạy trong gốc workspace, bỏ qua file bí mật (denylist), giới hạn số kết quả
và độ dài dòng, trả cùng một định dạng `path:line: text`.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from collections.abc import Iterator
from pathlib import Path
from typing import ClassVar

from pydantic import BaseModel, ConfigDict, Field

from harness.prompts import load_messages
from harness.safety.path_jail import PathJail, PathViolation

from .base import Scope, Tool, ToolResult
from .fs import MAX_FILE_BYTES, MAX_LINE_CHARS, SKIP_DIRS

MAX_RESULTS = 50
RG_TIMEOUT_SECONDS = 15
_PROMPTS = load_messages("tools.yaml")


class SearchArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    pattern: str = Field(min_length=1, description=_PROMPTS["search_pattern"])
    path: str = Field(default=".", description=_PROMPTS["search_path"])
    glob: str | None = Field(default=None, description=_PROMPTS["search_glob"])
    literal: bool = Field(default=False, description=_PROMPTS["search_literal"])
    ignore_case: bool = Field(default=False)
    max_results: int = Field(default=30, ge=1, le=MAX_RESULTS)


class SearchCode(Tool):
    name: ClassVar[str] = "search_code"
    description: ClassVar[str] = _PROMPTS["search_code"].format(max_results=MAX_RESULTS)
    scope: ClassVar[Scope] = Scope.READ
    input_model = SearchArgs

    def __init__(self, jail: PathJail, use_ripgrep: bool = True) -> None:
        self.jail = jail
        self._rg = shutil.which("rg") if use_ripgrep else None

    def run(self, args: SearchArgs) -> ToolResult:
        search_path = args.path if args.path and args.path.strip() else "."
        try:
            target = self.jail.resolve(search_path)
        except PathViolation as exc:
            return ToolResult.error(str(exc))
        if not target.exists():
            return ToolResult.error(f"'{args.path}' không tồn tại")
        if not self._rg and not args.literal:
            try:
                re.compile(args.pattern)
            except re.error as exc:
                return ToolResult.error(f"biểu thức chính quy không hợp lệ: {exc}")

        # Lấy dư 1 kết quả để biết có bị cắt hay không
        want = args.max_results + 1
        try:
            matches = list(self._matches(target, args, want))
        except subprocess.TimeoutExpired:
            return ToolResult.error("tìm kiếm quá thời gian; dùng mẫu hoặc đường dẫn cụ thể hơn")
        except _RgError as exc:
            return ToolResult.error(f"tìm kiếm thất bại: {exc}")

        if not matches:
            return ToolResult.success(f"Không tìm thấy kết quả cho {args.pattern!r}")
        truncated = len(matches) > args.max_results
        lines = [f"{p}:{n}: {t}" for p, n, t in matches[: args.max_results]]
        if truncated:
            lines.append(
                f"... đã cắt bớt: hơn {args.max_results} kết quả; thu hẹp phạm vi tìm kiếm"
            )
        return ToolResult.success("\n".join(lines), truncated)

    # -- ripgrep -----------------------------------------------------------------------------

    def _matches(self, target: Path, args: SearchArgs, want: int) -> Iterator[tuple[str, int, str]]:
        if self._rg:
            yield from self._rg_matches(target, args, want)
        else:
            yield from self._py_matches(target, args, want)

    def _rg_matches(
        self, target: Path, args: SearchArgs, want: int
    ) -> Iterator[tuple[str, int, str]]:
        cmd = [
            self._rg,
            "--line-number",
            "--no-heading",
            "--color",
            "never",
            "--with-filename",
            "--max-columns",
            str(MAX_LINE_CHARS),
            "--max-columns-preview",
            "--max-filesize",
            str(MAX_FILE_BYTES),
            "--no-messages",
            "--no-ignore",
            "--sort",
            "path",
        ]
        if args.literal:
            cmd.append("--fixed-strings")
        if args.ignore_case:
            cmd.append("--ignore-case")
        if args.glob:
            cmd += ["--glob", args.glob]
        for d in SKIP_DIRS:
            cmd += ["--glob", f"!{d}/"]
        scope = "." if target == self.jail.root else self.jail.relative(target)
        cmd += ["-e", args.pattern, "--", scope]
        proc = subprocess.run(  # noqa: S603 - lệnh cố định, không qua shell
            cmd,
            cwd=self.jail.root,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=RG_TIMEOUT_SECONDS,
            check=False,
        )
        if proc.returncode not in (0, 1):
            raise _RgError(proc.stderr.strip() or f"rg exited with {proc.returncode}")
        count = 0
        for raw in proc.stdout.splitlines():
            parsed = _parse_rg_line(raw)
            if parsed is None:
                continue
            rel, lineno, text = parsed
            rel = Path(rel).as_posix()
            if self.jail.is_denied(self.jail.root / rel):
                continue
            yield rel, lineno, text.strip()
            count += 1
            if count >= want:
                return

    # -- fallback Python ---------------------------------------------------------------------

    def _py_matches(
        self, target: Path, args: SearchArgs, want: int
    ) -> Iterator[tuple[str, int, str]]:
        pattern = re.escape(args.pattern) if args.literal else args.pattern
        rx = re.compile(pattern, re.IGNORECASE if args.ignore_case else 0)
        count = 0
        for path in self._walk(target, args.glob):
            try:
                if path.stat().st_size > MAX_FILE_BYTES:
                    continue
                with path.open("rb") as fh:
                    if b"\x00" in fh.read(8192):
                        continue
                text = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            for lineno, line in enumerate(text.splitlines(), start=1):
                if rx.search(line):
                    snippet = line.strip()
                    if len(snippet) > MAX_LINE_CHARS:
                        snippet = snippet[:MAX_LINE_CHARS] + " [...]"
                    yield self.jail.relative(path), lineno, snippet
                    count += 1
                    if count >= want:
                        return

    def _walk(self, target: Path, glob: str | None) -> Iterator[Path]:
        if target.is_file():
            if not self.jail.is_denied(target) and (not glob or target.match(glob)):
                yield target
            return
        try:
            children = sorted(target.iterdir(), key=lambda p: p.name)
        except OSError:
            return
        for child in children:
            if child.name in SKIP_DIRS or child.name.startswith("."):
                continue  # giống ripgrep: bỏ file/thư mục ẩn
            if child.is_symlink() or self.jail.is_denied(child):
                continue
            if child.is_dir():
                yield from self._walk(child, glob)
            elif not glob or child.match(glob):
                yield child


class _RgError(Exception):
    pass


_RG_LINE = re.compile(r"^(?P<path>.+?):(?P<line>\d+):(?P<text>.*)$")


def _parse_rg_line(raw: str) -> tuple[str, int, str] | None:
    m = _RG_LINE.match(raw)
    if not m:
        return None
    return m["path"], int(m["line"]), m["text"]
