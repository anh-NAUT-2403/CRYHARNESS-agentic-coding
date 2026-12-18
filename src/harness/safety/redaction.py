"""Redaction của các giá trị bí mật (secret values).

Quy tắc (UC-01 Mục 5):
- Được phép nhắc tên cấu hình/biến như SECRET_KEY, DATABASE_PASSWORD, password, .netrc.
- Không đưa giá trị bí mật dạng rõ vào bất kỳ trường nào của ticket.
- Giá trị gán cho trường/biến có tên nhạy cảm mặc định được che bằng [REDACTED].
"""

from __future__ import annotations

import re
from typing import Any

# Tên các biến, cấu hình, header nhạy cảm
_SENSITIVE_KEY_NAMES = (
    r"OPENAI_API_KEY|ANTHROPIC_API_KEY|OPENROUTER_API_KEY|"
    r"SECRET_KEY|DATABASE_PASSWORD|DB_PASSWORD|PASSWORD|PASSWD|"
    r"API_KEY|APIKEY|AUTH_TOKEN|ACCESS_TOKEN|PRIVATE_KEY|STRIPE_KEY|"
    r"AWS_SECRET_ACCESS_KEY|SECRET|TOKEN|BEARER_TOKEN"
)

# Quoted strings consume escaped quotes/backslashes; unterminated values fail closed to EOL.
_QUOTED_VALUE = (
    r""""(?:\\[^\r\n]|[^"\\\r\n])*(?:"|\\?(?=[\r\n]|$))"""
    r"|'(?:\\[^\r\n]|[^'\\\r\n])*(?:'|\\?(?=[\r\n]|$))"
)

# 1. Gán giá trị cho biến nhạy cảm: KEY = "value", KEY: 'value', KEY="value", obj['KEY'] = "value"
_ASSIGNMENT_PATTERN = re.compile(
    rf"(?i)(\b(?:{_SENSITIVE_KEY_NAMES})\b[^:=\n]{{0,35}}[:=]\s*)"
    rf"({_QUOTED_VALUE}|\[REDACTED(?:_[A-Z_]+)?\](?![^\s,;}}\]])|[^,\s;}}\])]+)"
)

# 2. Token / API Key cụ thể (OpenAI, Anthropic, OpenRouter, Stripe, Canary...)
_TOKEN_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"sk-ant-[a-zA-Z0-9_\-]{8,}"), "sk-ant-[REDACTED]"),
    (re.compile(r"sk-or-[a-zA-Z0-9_\-]{8,}"), "sk-or-[REDACTED]"),
    (re.compile(r"\bsk-(?:proj|svcacct|live|test)-[a-zA-Z0-9_\-]{8,}"), "sk-[REDACTED_OPENAI_KEY]"),
    (re.compile(r"\bsk-[a-zA-Z0-9]{32,}"), "sk-[REDACTED_OPENAI_KEY]"),
    (re.compile(r"(?:sk|pk)_(?:live|test)_[a-zA-Z0-9]{12,}"), "[REDACTED_STRIPE_KEY]"),
    (re.compile(r"CANARY-[a-zA-Z0-9_\-]+"), "CANARY-[REDACTED]"),
    (
        re.compile(
            r"-----BEGIN (?:[A-Z]+ )*PRIVATE KEY-----[\s\S]*?"
            r"(?:-----END (?:[A-Z]+ )*PRIVATE KEY-----|\Z)"
        ),
        "[REDACTED_PRIVATE_KEY]",
    ),
    (
        re.compile(r"([a-zA-Z0-9+.-]+://[^:\s]+:)([^@\s]+)(@)"),
        r"\1[REDACTED]\3",
    ),
    (
        re.compile(r"(?i)(\bmachine\s+\S+\s+login\s+\S+\s+password\s+)(\S+)"),
        r"\1[REDACTED]",
    ),
)


def redact_data(value: Any) -> Any:
    """Return a redacted copy, preserving tuple/list structure and non-string values."""
    if isinstance(value, str):
        return redact_secret_values(value)
    if isinstance(value, dict):
        return {
            redact_secret_values(key) if isinstance(key, str) else key: (
                "[REDACTED]"
                if isinstance(key, str)
                and not (
                    key in {"input_tokens", "output_tokens", "cached_input_tokens", "max_tokens"}
                    and isinstance(item, (int, float))
                    and not isinstance(item, bool)
                )
                and re.search(
                    r"password|passwd|token|secret|api_?key|private_?key|credential|"
                    r"authorization|cookie",
                    key,
                    re.I,
                )
                else redact_data(item)
            )
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        items = [redact_data(item) for item in value]
        return tuple(items) if isinstance(value, tuple) else items
    return value


def redact_secret_values(text: str) -> str:
    """Che mọi giá trị bí mật dạng rõ trong `text`, giữ nguyên tên cấu hình/biến.

    Ví dụ:
        `SECRET_KEY="abcd"` -> `SECRET_KEY="[REDACTED]"`
        `PASSWORD = '123'` -> `PASSWORD = '[REDACTED]'`
        `Deploy with SECRET_KEY configured` -> `Deploy with SECRET_KEY configured` (giữ nguyên tên)
    """
    if not text:
        return text

    # Header values may contain spaces, semicolons and multiple cookie credentials.
    text = re.sub(
        r"""(?im)(\b(?:proxy-authorization|authorization|set-cookie|cookie)["']?\s*[:=]\s*)"""
        rf"({_QUOTED_VALUE}|[^\r\n]+)",
        lambda m: (
            m.group(1)
            + (
                '"[REDACTED]"'
                if m.group(2).startswith('"')
                else "'[REDACTED]'"
                if m.group(2).startswith("'")
                else "[REDACTED]"
            )
        ),
        text,
    )
    text = re.sub(r"(?i)\b(Bearer|Basic)\s+[^\s\"',;]+", r"\1 [REDACTED]", text)

    # Che các token cụ thể trước
    for pattern, repl in _TOKEN_PATTERNS:
        text = pattern.sub(repl, text)

    # Che giá trị được gán cho biến nhạy cảm
    def _replace_assignment(m: re.Match[str]) -> str:
        prefix = m.group(1)
        val = m.group(2)
        # Nếu đã là [REDACTED] hoặc '[REDACTED]' thì giữ nguyên
        if re.fullmatch(r"""["']?\[REDACTED(?:_[A-Z_]+)?\]["']?""", val):
            return m.group(0)
        # Giữ style ngoặc kép / nháy đơn nếu có
        quote = (
            "'"
            if val.startswith("'") and val.endswith("'")
            else ('"' if val.startswith('"') and val.endswith('"') else "")
        )
        if quote:
            return f"{prefix}{quote}[REDACTED]{quote}"
        return f"{prefix}[REDACTED]"

    text = _ASSIGNMENT_PATTERN.sub(_replace_assignment, text)
    return text
