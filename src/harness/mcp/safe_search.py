"""`search_code` của MCP, chống ReDoS.

Regex trong Python không có timeout, và một mẫu như `( +)+x` có thể chạy hàng giờ trên một dòng
toàn dấu cách. Vì vậy việc so khớp chạy trong tiến trình con (`search_worker.py`) có timeout;
quá giờ thì tiến trình con bị giết, server chính không bị treo.
"""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

from harness.safety.path_jail import PathJail
from harness.tools.base import ToolResult
from harness.tools.fs import MAX_FILE_BYTES, MAX_LINE_CHARS
from harness.tools.search import SearchArgs

from .guards import is_hidden

WORKER = Path(__file__).with_name("search_worker.py")


def _candidate_files(jail: PathJail, target: Path, glob: str | None) -> Iterator[Path]:
    """Giống SearchCode: bỏ file ẩn, file bí mật, link, hard link và file quá lớn."""
    if target.is_file():
        if not is_hidden(jail, target) and (not glob or target.match(glob)):
            yield target
        return
    try:
        children = sorted(target.iterdir(), key=lambda p: p.name)
    except OSError:
        return
    for child in children:
        if child.name.startswith(".") or is_hidden(jail, child):
            continue
        if child.is_dir():
            yield from _candidate_files(jail, child, glob)
        elif (not glob or child.match(glob)) and child.stat().st_size <= MAX_FILE_BYTES:
            yield child


def safe_search(jail: PathJail, args: SearchArgs, *, timeout: float) -> ToolResult:
    target = jail.resolve(args.path.strip() or ".")  # đường dẫn đã được service kiểm tra
    if not target.exists():
        return ToolResult.error(f"'{args.path}' không tồn tại")
    files = [[jail.relative(p), str(p)] for p in _candidate_files(jail, target, args.glob)]
    request = {
        "pattern": args.pattern,
        "literal": args.literal,
        "ignore_case": args.ignore_case,
        "want": args.max_results + 1,  # lấy dư 1 để biết có bị cắt không
        "max_line": MAX_LINE_CHARS,
        "files": files,
    }
    try:
        proc = subprocess.run(  # noqa: S603 - lệnh cố định, không qua shell
            [sys.executable, "-I", str(WORKER)],
            input=json.dumps(request).encode("utf-8"),
            capture_output=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return ToolResult.error(
            f"tìm kiếm quá {timeout:g} giây nên đã bị dừng (mẫu regex có thể gây ReDoS); "
            "hãy dùng literal=true hoặc mẫu đơn giản hơn",
            retryable=False,
        )
    if proc.returncode != 0:
        detail = proc.stderr.decode("utf-8", "replace").strip()[-300:] or "lỗi không rõ"
        return ToolResult.error(detail)
    matches = json.loads(proc.stdout.decode("utf-8"))
    if not matches:
        return ToolResult.success(f"Không tìm thấy kết quả cho {args.pattern!r}")
    truncated = len(matches) > args.max_results
    lines = [f"{rel}:{lineno}: {text}" for rel, lineno, text in matches[: args.max_results]]
    if truncated:
        lines.append(f"... đã cắt bớt: hơn {args.max_results} kết quả; thu hẹp phạm vi tìm kiếm")
    return ToolResult.success("\n".join(lines), truncated)
