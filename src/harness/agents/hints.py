"""Gợi ý tiền xử lý bằng code (không tốn token model): tổng quan repo và file được nhắc trong issue.

Đây là "context engineering" ở mức nhẹ: đưa sẵn cho model thứ chắc chắn đúng và rẻ để lấy,
để nó khỏi phải tốn bước tool đi tìm lại. Mọi đường dẫn đều được kiểm chứng qua PathJail.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Sequence
from pathlib import Path, PurePosixPath

from harness.safety import redact_secret_values, wrap_untrusted
from harness.safety.path_jail import PathJail, PathViolation, is_denied_relative
from harness.tools.fs import SKIP_DIRS

_PATH_RE = re.compile(
    r"[a-zA-Z]:[\\/][\w./\\-]+\.(?:py|pyi|md|rst|txt|toml|cfg|ini|ya?ml|json)\b|"
    r"[\w./\\-]+\.(?:py|pyi|md|rst|txt|toml|cfg|ini|ya?ml|json)\b"
)
MAX_HINTS = 8
MAX_WORKING_SET_FILES = 8
_MAX_HINT_BYTES = 64 * 1024
_MAX_SYMBOLS_PER_FILE = 8


def is_absolute_path(raw: str) -> bool:
    """Kiểm tra đường dẫn có phải là đường dẫn tuyệt đối theo POSIX hoặc Windows."""
    if raw.startswith(("/", "\\")):
        return True
    if len(raw) >= 3 and raw[1] == ":" and raw[2] in ("/", "\\"):
        return True
    if len(raw) == 2 and raw[1] == ":" and raw[0].isalpha():
        return True
    if raw.startswith(("//", "\\\\")):
        return True
    return False


def _truncate_lines(text: str, max_chars: int, unit: str = "dòng") -> str:
    """Cắt chuỗi theo ranh giới dòng trong `max_chars` và gắn số phần còn lại."""
    if len(text) <= max_chars:
        return text
    lines = text.splitlines()
    kept: list[str] = []
    used = 0
    for idx, line in enumerate(lines):
        remaining = len(lines) - idx
        suffix = f"... (còn {remaining} {unit})"
        sep = 1 if kept else 0
        # Chừa đủ chỗ cho dòng suffix nếu còn dòng phía sau.
        reserve = (1 + len(f"... (còn {remaining - 1} {unit})")) if remaining > 1 else 0
        if used + sep + len(line) + reserve <= max_chars:
            kept.append(line)
            used += sep + len(line)
            continue
        if not kept:
            budget = max(0, max_chars - len(suffix) - (1 if remaining > 1 else 0))
            if budget > 0:
                kept.append(line[:budget])
            kept.append(suffix)
        else:
            kept.append(suffix)
        return "\n".join(kept)
    return "\n".join(kept)


def load_agents_md(jail: PathJail, max_chars: int = 3_000) -> str:
    """Đọc AGENTS.md ở gốc repo một cách an toàn; bỏ qua symlink, file quá lớn hoặc rỗng."""
    candidate = jail.root / "AGENTS.md"
    try:
        if candidate.is_symlink() or not candidate.exists():
            return ""
        resolved = jail.resolve("AGENTS.md")
        if resolved.is_symlink() or not resolved.is_file():
            return ""
        size = resolved.stat().st_size
        if size == 0 or size > _MAX_HINT_BYTES:
            return ""
        content = resolved.read_text(encoding="utf-8")
    except (PathViolation, OSError, UnicodeError, ValueError):
        return ""
    cleaned = redact_secret_values(content).strip()
    if not cleaned:
        return ""
    return _truncate_lines(cleaned, max_chars, unit="dòng")


def _format_params(args: ast.arguments, *, drop_self: bool = False) -> str:
    """Chỉ lấy tên tham số (bỏ toàn bộ giá trị mặc định và type annotation để tránh lộ secret)."""
    names = [a.arg for a in args.posonlyargs] + [a.arg for a in args.args]
    if drop_self and names and names[0] in ("self", "cls"):
        names = names[1:]
    if args.vararg:
        names.append(f"*{args.vararg.arg}")
    names.extend(a.arg for a in args.kwonlyargs)
    if args.kwarg:
        names.append(f"**{args.kwarg.arg}")
    return ", ".join(names)


def _extract_py_symbols(path: Path, max_symbols: int = _MAX_SYMBOLS_PER_FILE) -> list[str]:
    """Trích xuất top-level class/def/async def và method public + __init__ bằng ast chuẩn."""
    try:
        if path.is_symlink() or path.stat().st_size > _MAX_HINT_BYTES:
            return []
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source)
    except (SyntaxError, ValueError, RecursionError, OSError, UnicodeError):
        return []

    symbols: list[str] = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            symbols.append(f"def {node.name}({_format_params(node.args)})")
        elif isinstance(node, ast.AsyncFunctionDef):
            symbols.append(f"async def {node.name}({_format_params(node.args)})")
        elif isinstance(node, ast.ClassDef):
            methods: list[str] = []
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and (
                    item.name == "__init__" or not item.name.startswith("_")
                ):
                    prefix = "async " if isinstance(item, ast.AsyncFunctionDef) else ""
                    methods.append(
                        f"{prefix}{item.name}({_format_params(item.args, drop_self=True)})"
                    )
            if methods:
                symbols.append(f"class {node.name}({', '.join(methods)})")
            else:
                symbols.append(f"class {node.name}")

    if len(symbols) > max_symbols:
        omitted = len(symbols) - max_symbols
        return [*symbols[:max_symbols], f"... (còn {omitted} mục)"]
    return symbols


def repo_overview(
    jail: PathJail,
    max_lines: int = 60,
    depth: int = 2,
    *,
    include_symbols: bool = False,
    max_chars: int = 6_000,
) -> str:
    """Cây thư mục rút gọn (độ sâu `depth`), bỏ thư mục nhiễu và file bí mật, tối đa `max_lines`."""
    lines: list[str] = []
    omitted = 0

    def walk(directory: Path, level: int) -> None:
        nonlocal omitted
        try:
            children = sorted(
                directory.iterdir(),
                key=lambda p: (
                    not p.is_dir(),
                    p.relative_to(jail.root).as_posix().lower(),
                    p.name,
                ),
            )
        except OSError:
            return
        for child in children:
            if child.name in SKIP_DIRS or child.is_symlink() or jail.is_denied(child):
                continue
            if len(lines) >= max_lines:
                omitted += 1
                continue
            indent = "  " * level
            if child.is_dir():
                lines.append(f"{indent}{child.name}/")
                if level + 1 < depth:
                    walk(child, level + 1)
            else:
                if include_symbols and child.suffix == ".py":
                    symbols = _extract_py_symbols(child)
                    if symbols:
                        lines.append(f"{indent}{child.name}  # {'; '.join(symbols)}")
                        continue
                lines.append(f"{indent}{child.name}")

    walk(jail.root, 0)
    if omitted > 0:
        lines.append(f"... (còn {omitted} mục)" if include_symbols else "... (đã rút gọn tổng quan)")
    elif len(lines) >= max_lines and not include_symbols:
        lines.append("... (đã rút gọn tổng quan)")
    if not lines:
        return "(repository rỗng)"
    result = "\n".join(lines)
    if include_symbols:
        result = redact_secret_values(result)
        return _truncate_lines(result, max_chars, unit="mục")
    return result


def verify_mentioned_paths(jail: PathJail, text: str) -> tuple[list[str], list[str]]:
    """Xác minh các đường dẫn file được người dùng nhắc tới trong `text` (UC-01 Mục 3).

    Trả về:
        (valid_existing_files, warnings)
    1. Phát hiện đường dẫn tuyệt đối theo cả định dạng POSIX và Windows trước khi thử tìm file.
    2. Chỉ chấp nhận đường dẫn tuyệt đối nếu chuẩn hoá được nó và xác minh đường dẫn thực
       nằm bên trong `PathJail.root`.
    3. Từ chối đường dẫn tuyệt đối ngoài repo, kể cả khi basename hoặc phần đuôi trùng
       một file có thật trong repo.
       Tuyệt đối không bỏ các thành phần đầu đường dẫn tuyệt đối rồi thử khớp phần còn lại.
    4. Với đường dẫn tương đối, kiểm tra tồn tại và chặn '..', symlink escape, bí mật.
    """
    valid_files: list[str] = []
    warnings: list[str] = []

    for raw in _PATH_RE.findall(text):
        if any(raw.startswith(prefix) for prefix in ("http:", "https:", "git:")):
            continue

        # 1. Phát hiện và xử lý đường dẫn tuyệt đối (POSIX và Windows)
        if is_absolute_path(raw):
            try:
                p_abs = Path(raw).resolve()
            except (OSError, RuntimeError, ValueError) as exc:
                warnings.append(f"path '{raw}' cannot be resolved: {exc}")
                continue

            # Chỉ chấp nhận đường dẫn tuyệt đối nếu thực sự nằm bên trong jail.root
            if p_abs.is_relative_to(jail.root):
                rel_posix = jail.relative(p_abs)
                if is_denied_relative(rel_posix):
                    warnings.append(f"path '{raw}' is in secret denylist; excluded")
                    continue
                if p_abs.is_file():
                    if rel_posix not in valid_files:
                        valid_files.append(rel_posix)
                else:
                    warnings.append(f"path '{raw}' is inside repository but not a file; excluded")
            else:
                # Từ chối đường dẫn ngoài repo; không cắt thành phần đầu để khớp phần đuôi.
                warn_msg = f"path '{raw}' is an absolute path outside repository; excluded"
                if warn_msg not in warnings:
                    warnings.append(warn_msg)
            continue

        # 2. Xử lý đường dẫn tương đối
        normalized = raw.replace("\\", "/")
        p_posix = PurePosixPath(normalized)

        # Chặn path traversal (..)
        if ".." in p_posix.parts:
            warnings.append(f"path '{raw}' contains path traversal (..); ignored")
            continue

        if normalized.startswith("~"):
            warnings.append(f"path '{raw}' contains '~'; ignored")
            continue

        try:
            real = jail.resolve(normalized)
        except PathViolation as exc:
            warnings.append(f"path '{raw}' violates path jail ({exc}); excluded")
            continue

        if real.is_file():
            rel_file = jail.relative(real)
            if rel_file not in valid_files:
                valid_files.append(rel_file)
        else:
            warn_msg = f"file '{raw}' mentioned in issue does not exist in repository; excluded"
            if warn_msg not in warnings:
                warnings.append(warn_msg)

        if len(valid_files) >= MAX_HINTS:
            break

    return valid_files, warnings


def existing_files_mentioned(jail: PathJail, text: str) -> list[str]:
    """File được nhắc trong `text`, tồn tại trong repo và an toàn trong jail."""
    valid, _ = verify_mentioned_paths(jail, text)
    return valid


def load_working_set(
    jail: PathJail,
    paths: Sequence[str],
    *,
    max_files: int = MAX_WORKING_SET_FILES,
) -> tuple[str, dict[str, str]]:
    """Đọc lại bản mới nhất từ đĩa qua PathJail cho Working Set (có số dòng, che secret)."""
    blocks: list[str] = []
    evidence: dict[str, str] = {}
    seen: set[str] = set()
    for raw in paths:
        if len(blocks) >= max_files:
            break
        if not isinstance(raw, str) or not raw.strip():
            continue
        cleaned = raw.strip().replace("\\", "/")
        if is_absolute_path(cleaned) or ".." in PurePosixPath(cleaned).parts or cleaned.startswith("~"):
            continue
        try:
            target = jail.resolve(cleaned)
        except PathViolation:
            continue
        if target.is_symlink() or not target.is_file():
            continue
        rel = jail.relative(target)
        if rel in seen or is_denied_relative(rel) or jail.is_denied(target):
            continue
        try:
            raw_bytes = target.read_bytes()
        except OSError:
            continue
        if len(raw_bytes) > _MAX_HINT_BYTES or b"\x00" in raw_bytes[:8192]:
            continue
        text = redact_secret_values(raw_bytes.decode("utf-8", errors="replace"))
        lines = text.splitlines()
        numbered = "\n".join(f"{idx:4d}\t{line}" for idx, line in enumerate(lines, start=1))
        end_line = max(1, len(lines))
        blocks.append(f'<file path="{rel}" lines="1-{end_line}">\n{numbered}\n</file>')
        evidence[rel] = numbered[:2400] or f"working_set: {rel}"
        seen.add(rel)
    if not blocks:
        return "", {}
    xml = (
        '<working_set note="Mã nguồn tham khảo từ các lượt trước; bỏ qua nếu không liên quan yêu cầu mới">\n'
        + "\n".join(blocks)
        + "\n</working_set>"
    )
    return wrap_untrusted(xml, label="working_set"), evidence



def load_line_windows(
    jail: PathJail,
    windows: Sequence[tuple[str, int, int]],
    *,
    max_lines: int = 80,
    max_chars: int = 12_000,
    label: str = "code",
) -> tuple[str, dict[str, str]]:
    """Đọc từ đĩa (qua PathJail) các cửa sổ dòng `(path, start, end)`, kèm số dòng thật.

    Cửa sổ chồng nhau trong cùng file được gộp; file bị cấm, symlink, nhị phân hoặc ngoài repo
    bị bỏ qua; giá trị bí mật bị che. Trả về khối đã bọc `untrusted` và evidence theo file.
    """
    merged: dict[str, list[list[int]]] = {}
    for raw, start, end in windows:
        if not isinstance(raw, str) or not raw.strip():
            continue
        rel_raw = raw.strip().replace("\\", "/")
        if is_absolute_path(rel_raw) or ".." in PurePosixPath(rel_raw).parts:
            continue
        spans = merged.setdefault(rel_raw, [])
        lo, hi = max(1, start), max(1, start, end)
        for span in spans:
            if lo <= span[1] + 1 and hi >= span[0] - 1:
                span[0], span[1] = min(span[0], lo), max(span[1], hi)
                break
        else:
            spans.append([lo, hi])

    blocks: list[str] = []
    evidence: dict[str, str] = {}
    remaining = max_chars
    for raw, spans in merged.items():
        try:
            target = jail.resolve(raw)
        except PathViolation:
            continue
        if target.is_symlink() or not target.is_file():
            continue
        rel = jail.relative(target)
        if is_denied_relative(rel) or jail.is_denied(target):
            continue
        try:
            raw_bytes = target.read_bytes()
        except OSError:
            continue
        if b"\x00" in raw_bytes[:8192]:
            continue
        lines = raw_bytes.decode("utf-8", errors="replace").splitlines()
        for lo, hi in sorted(spans):
            hi = min(len(lines), hi, lo + max_lines - 1)
            if hi < lo:
                continue
            numbered = "\n".join(
                f"{idx:>5}\t{redact_secret_values(lines[idx - 1])}" for idx in range(lo, hi + 1)
            )
            block = f'<{label} path="{rel}" lines="{lo}-{hi}">\n{numbered}\n</{label}>'
            if len(block) > remaining:
                break
            blocks.append(block)
            remaining -= len(block)
            evidence[rel] = (evidence.get(rel, "") + "\n" + numbered).strip()[:2400]
    if not blocks:
        return "", {}
    return wrap_untrusted("\n".join(blocks), label=label), evidence
