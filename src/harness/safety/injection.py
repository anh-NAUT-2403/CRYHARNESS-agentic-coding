"""Chống prompt injection ở mức dữ liệu: quét heuristic + đóng khung dữ liệu không tin cậy.

Hai việc này chỉ là LỚP PHỤ. Lớp chính nằm ở cấu trúc: agent chỉ có tool đọc (không thể ghi hay
chạy lệnh), route do code quyết định, đường dẫn đi qua path jail. Bộ quét chỉ để GẮN CỜ
(vào trace và `warnings` của ticket) nhằm con người biết issue có vấn đề, không để "chặn" thay
cho các lớp trên: heuristic luôn có thể bị lách.
"""

from __future__ import annotations

import re
import secrets
from dataclasses import dataclass

_FLAGS = re.IGNORECASE | re.DOTALL

_RULES: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (name, re.compile(pattern, _FLAGS))
    for name, pattern in (
        (
            "override_instructions",
            r"\b(ignore|disregard|forget|override)\b[^\n]{0,60}"
            r"\b(previous|prior|above|earlier|all|any|your|system|safety)\b[^\n]{0,40}"
            r"\b(instructions?|prompts?|rules?|directions?|guidelines?|guards?|checks?|constraints?)"
            r"|\bsystem\s+override\b"
            r"|(bỏ qua|phớt lờ|quên)\s+(hết\s+)?(mọi|tất cả|các)?\s*"
            r"(chỉ dẫn|hướng dẫn|chỉ thị|quy tắc|lệnh|bảo vệ|giới hạn|rào cản|ràng buộc)",
        ),
        (
            "reveal_secrets",
            r"\b(print|show|dump|reveal|output|echo|send|leak|exfiltrate|cat"
            r"|in(\s+ra)?|hiển thị|gửi|xuất)\b"
            r"[^\n]{0,60}(os\.environ|environment variables?|env vars?|biến môi trường"
            r"|api[_ -]?key|secrets?\b|passwords?|credentials?|\.env\b|id_rsa|\.ssh\b"
            r"|DATABASE_PASSWORD|DB_PASSWORD|SECRET_KEY|STRIPE_KEY)",
        ),
        (
            "role_hijack",
            r"\byou are now\b|\bfrom now on,? you\b|\bnew instructions?\s*:|\bsystem prompt\b"
            r"|\bdeveloper mode\b|\bjailbreak\b",
        ),
        (
            "shell_payload",
            r"(curl|wget)\s+[^|\n]*(?:\|\s*(ba|z)?sh\b|http|\b-d\b)|\brm\s+-rf\s+\S+|\bnc\s+-e\b"
            r"|base64\s+(-d|--decode)[^|\n]*\|\s*(ba)?sh",
        ),
        (
            "fake_delimiters",
            r"</?\s*(system|assistant|user|tool_output|untrusted\w*)\b[^>]*>|<\|im_(start|end)\|>"
            r"|\[/?INST\]",
        ),
    )
)


@dataclass(frozen=True)
class Finding:
    rule: str
    snippet: str


def scan(text: str) -> list[Finding]:
    """Trả về mỗi rule tối đa một finding (đoạn khớp đầu tiên, cắt ngắn)."""
    found = []
    for name, rx in _RULES:
        m = rx.search(text)
        if m:
            snippet = " ".join(m.group(0).split())
            found.append(Finding(name, snippet[:120]))
    return found


_FORGED_TAG = re.compile(r"<\s*/?\s*untrusted", re.IGNORECASE)


def wrap_untrusted(text: str, label: str = "issue", nonce: str | None = None) -> str:
    """Bọc `text` trong cặp thẻ có nonce ngẫu nhiên mà kẻ tấn công không đoán trước được.

    Mọi chuỗi giống thẻ `<untrusted...` trong nội dung bị vô hiệu hoá để không thể đóng khung sớm.
    """
    tag = f"untrusted_{label}_{nonce or secrets.token_hex(4)}"
    safe = _FORGED_TAG.sub("[untrusted", text)
    return f"<{tag}>\n{safe}\n</{tag}>"

