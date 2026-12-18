"""Các lớp bảo vệ bổ sung riêng cho MCP server (không đụng tới code UC-01..UC-08).

- `is_hidden`: file/thư mục client không được thấy (bí mật, symlink/junction, hard link).
- `scrub_secrets`: che thêm các loại token phổ biến mà bộ che chung chưa có.
- `normalize_for_scan`: bỏ ký tự vô hình, chuẩn hoá Unicode trước khi quét prompt injection.
- `snapshot_repo`: chép repo sang thư mục tạm (bỏ bí mật) để chạy test, repo thật không bị đụng.
"""

from __future__ import annotations

import os
import re
import shutil
import unicodedata
from pathlib import Path
from typing import Any

from harness.safety.path_jail import PathJail
from harness.safety.redaction import redact_secret_values
from harness.tools.fs import SKIP_DIRS

# ------------------------------------------------------------------ file bị ẩn


def is_link(path: Path) -> bool:
    """Symlink hoặc junction (Windows); cả hai đều có thể trỏ ra ngoài repo."""
    try:
        return path.is_symlink() or (hasattr(path, "is_junction") and path.is_junction())
    except OSError:
        return True


def is_hard_linked(path: Path) -> bool:
    """File có nhiều tên (hard link) có thể là bản sao của một file nằm ngoài repo."""
    try:
        return path.is_file() and path.stat().st_nlink > 1
    except OSError:
        return True


def is_hidden(jail: PathJail, path: Path) -> bool:
    if path.name in SKIP_DIRS or is_link(path) or is_hard_linked(path):
        return True
    return jail.is_denied(path)


# ------------------------------------------------------------------ che bí mật

_REDACTED = "[REDACTED]"
_EXTRA_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    # GitHub: token cá nhân, OAuth, app, refresh và fine-grained token
    (re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}"), "[REDACTED_GITHUB_TOKEN]"),
    (re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}"), "[REDACTED_GITHUB_TOKEN]"),
    # AWS access key id
    (re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"), "[REDACTED_AWS_KEY_ID]"),
    # Slack token và webhook
    (re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}"), "[REDACTED_SLACK_TOKEN]"),
    (re.compile(r"https://hooks\.slack\.com/services/[A-Za-z0-9/_-]+"), "[REDACTED_WEBHOOK]"),
    # Google API key
    (re.compile(r"\bAIza[0-9A-Za-z_-]{35}"), "[REDACTED_GOOGLE_KEY]"),
    # Hằng / biến môi trường VIẾT HOA có tên chứa từ nhạy cảm: GITHUB_TOKEN=..., MY_SECRET: ...
    # (chỉ chữ hoa để không che nhầm code thường như `token = get_token()`)
    (
        re.compile(
            r"(\b[A-Z0-9_]*(?:TOKEN|SECRET|PASSWORD|PASSWD|API_KEY|ACCESS_KEY|PRIVATE_KEY)"
            r"[\"']?\s*[:=]\s*[\"']?)(?!\[REDACTED)([^\s\"',;]{6,})"
        ),
        r"\1" + _REDACTED,
    ),
)


def scrub_secrets(text: str) -> str:
    """Bộ che chung của harness + các mẫu token bổ sung cho MCP."""
    if not text:
        return text
    text = redact_secret_values(text)
    for pattern, replacement in _EXTRA_SECRET_PATTERNS:
        text = pattern.sub(replacement, text)
    return text


def scrub_data(value: Any) -> Any:
    """Như `scrub_secrets` nhưng cho dict/list (dùng cho tham số ghi vào log)."""
    if isinstance(value, str):
        return scrub_secrets(value)
    if isinstance(value, dict):
        return {k: scrub_data(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [scrub_data(v) for v in value]
    return value


# ------------------------------------------------------------------ chuẩn hoá trước khi quét

_INVISIBLE = re.compile("[​-‏⁠-⁤﻿­͏᠎]")


def normalize_for_scan(text: str) -> str:
    """`Ign​ore` -> `Ignore`, chữ full-width -> chữ thường, để luật injection không bị né."""
    return unicodedata.normalize("NFKC", _INVISIBLE.sub("", text))


# ------------------------------------------------------------------ bản sao repo để chạy test


class SnapshotTooLarge(RuntimeError):
    pass


def snapshot_repo(jail: PathJail, dest: Path, *, max_bytes: int) -> int:
    """Chép repo sang `dest`, bỏ file bí mật / link / thư mục nhiễu. Trả về số byte đã chép."""
    total = 0
    for current, dirs, files in os.walk(jail.root):
        here = Path(current)
        dirs[:] = [d for d in dirs if not is_hidden(jail, here / d)]
        target_dir = dest / here.relative_to(jail.root)
        target_dir.mkdir(parents=True, exist_ok=True)
        for name in files:
            source = here / name
            if is_hidden(jail, source):
                continue
            total += source.stat().st_size
            if total > max_bytes:
                raise SnapshotTooLarge(f"repo lớn hơn {max_bytes // (1024 * 1024)} MB")
            shutil.copy2(source, target_dir / name)
    return total
