"""Deterministic CI/pytest log compressor and error signature extractor for UC-08 (K4)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_HEX_ADDR_RE = re.compile(r"0x[0-9a-fA-F]+")
_LINE_NUM_RE = re.compile(r":\d+")
_TIMESTAMP_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?Z?\b")
_FILE_REF_RE = re.compile(r"(?:File \"([^\"]+\.py)\"|([\w./\\-]+\.py):\d+)")
_EXC_LINE_RE = re.compile(
    r"^(?:E\s+)?([A-Za-z_]\w*(?:Error|Exception|Warning|Failure))(?::\s*(.*))?$"
)
_FAILED_NODE_RE = re.compile(r"^(?:FAILED|ERROR)\s+([^\s]+)")
_SECTION_RE = re.compile(r"^=+\s*(FAILURES|ERRORS|short test summary info)\s*=+$", re.I)
_SUBHEADER_RE = re.compile(r"^_{3,}\s+(.+?)\s+_{3,}$")
_NOISE_RE = re.compile(
    r"^(?:collecting\s|\s*\d+%\s*$|\.{5,}|platform\s|cachedir:|rootdir:|plugins:|"
    r"collected\s+\d+\s+items|.*::.*\s+PASSED(?:\s+\[\s*\d+%\])?$)",
    re.I,
)
_STOPWORDS = frozenset(
    {
        "error", "failed", "assert", "assertion", "line", "file", "test", "tests",
        "true", "false", "none", "return", "value", "from", "import", "module",
        "traceback", "most", "recent", "call", "last", "during", "handling",
    }
)


@dataclass(frozen=True)
class CompressedLog:
    text: str
    original_lines: int
    kept_lines: int
    original_chars: int
    kept_chars: int
    was_truncated: bool
    error_signature: str
    extracted_files: list[str] = field(default_factory=list)
    extracted_keywords: list[str] = field(default_factory=list)


_TRACEBACK_RE = re.compile(r"^Traceback \(most recent call last\):")
_FRAME_RE = re.compile(r'^\s*File "[^"]+", line \d+')
_PYTEST_E_RE = re.compile(r"^E\s+\S")


def looks_like_error_log(text: str, *, min_signals: int = 2) -> bool:
    """Nhận ra tin nhắn có dán log lỗi pytest/CI bằng quy tắc cố định, không gọi LLM.

    Cần ít nhất ``min_signals`` dòng mang dấu hiệu log: tiêu đề Traceback, dòng
    ``File "...", line N``, dòng ``E ...`` của pytest, ``FAILED``/``ERROR``, tiêu đề
    mục của pytest hoặc dòng bắt đầu bằng tên ngoại lệ. Một câu văn nhắc tới lỗi không đủ.
    """
    signals = 0
    for raw in _ANSI_RE.sub("", text).splitlines():
        line = raw.rstrip()
        stripped = line.strip()
        if (
            _TRACEBACK_RE.match(stripped)
            or _FRAME_RE.match(line)
            or _PYTEST_E_RE.match(line)
            or _FAILED_NODE_RE.match(stripped)
            or _SECTION_RE.match(stripped)
            or _EXC_LINE_RE.match(stripped)
        ):
            signals += 1
            if signals >= min_signals:
                return True
    return False


def _normalize_signature_text(text: str) -> str:
    cleaned = _HEX_ADDR_RE.sub("0xADDR", text)
    cleaned = _TIMESTAMP_RE.sub("TIMESTAMP", cleaned)
    cleaned = _LINE_NUM_RE.sub(":N", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned[:160]


def _extract_signals(lines: list[str]) -> tuple[str, list[str], list[str]]:
    exc_sig = ""
    failed_nodes: list[str] = []
    files: list[str] = []
    keywords: list[str] = []

    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        if m := _FAILED_NODE_RE.match(stripped):
            node = m.group(1)
            if node not in failed_nodes:
                failed_nodes.append(node)
        if m := _EXC_LINE_RE.match(stripped):
            exc_name, exc_msg = m.group(1), (m.group(2) or "").strip()
            if exc_name not in keywords:
                keywords.append(exc_name)
            if not exc_sig or exc_name != "AssertionError":
                exc_sig = f"{exc_name}: {_normalize_signature_text(exc_msg)}" if exc_msg else exc_name
        for m in _FILE_REF_RE.finditer(stripped):
            path = (m.group(1) or m.group(2) or "").replace("\\", "/")
            if path and not path.startswith(("/", "<")) and "site-packages" not in path:
                if path not in files:
                    files.append(path)

    primary_target = failed_nodes[0] if failed_nodes else (files[0] if files else "ci_log")
    if exc_sig:
        signature = f"{exc_sig} @ {primary_target}"
    elif failed_nodes:
        signature = f"FAILURE @ {primary_target}"
    else:
        tail = next((ln.strip() for ln in reversed(lines) if ln.strip()), "unknown_error")
        signature = _normalize_signature_text(tail)

    # Extract informative identifier keywords for memory lookup & RAG query
    token_source = " ".join([signature, *failed_nodes[:5], *files[:5]])
    for token in re.findall(r"[A-Za-z_][A-Za-z0-9_]{2,}", token_source):
        low = token.casefold()
        if low not in _STOPWORDS and low not in keywords:
            keywords.append(low)
        if len(keywords) >= 20:
            break

    return signature[:220], files[:10], keywords[:20]


def compress_ci_log(raw_log: str, *, max_chars: int = 6_000) -> CompressedLog:
    """Compress a potentially multi-thousand-line CI/pytest log while preserving root errors & tracebacks."""
    clean = _ANSI_RE.sub("", raw_log.replace("\r\n", "\n").replace("\r", "\n"))
    lines = clean.splitlines()
    original_lines = len(lines)
    original_chars = len(clean)

    signature, files, keywords = _extract_signals(lines)

    if original_chars <= max_chars:
        return CompressedLog(
            text=clean.strip(),
            original_lines=original_lines,
            kept_lines=original_lines,
            original_chars=original_chars,
            kept_chars=len(clean.strip()),
            was_truncated=False,
            error_signature=signature,
            extracted_files=files,
            extracted_keywords=keywords,
        )

    # Prioritize structured pytest sections + tracebacks + error lines; drop passed/noise lines.
    summary_lines: list[str] = []
    failure_blocks: list[list[str]] = []
    current_block: list[str] = []
    section: str | None = None
    in_traceback = False

    for line in lines:
        stripped = line.strip()
        if m := _SECTION_RE.match(stripped):
            if current_block:
                failure_blocks.append(current_block)
                current_block = []
            section = m.group(1).lower()
            if "summary" in section:
                summary_lines.append(line)
            continue
        if stripped.startswith("====") and section is not None:
            if current_block:
                failure_blocks.append(current_block)
                current_block = []
            if "summary" in section:
                summary_lines.append(line)
            section = None
            continue
        if section and "summary" in section:
            summary_lines.append(line)
            continue
        if section in ("failures", "errors"):
            if _SUBHEADER_RE.match(stripped) and current_block:
                failure_blocks.append(current_block)
                current_block = [line]
            else:
                current_block.append(line)
            continue
        if stripped.startswith("Traceback (most recent call last):"):
            if current_block:
                failure_blocks.append(current_block)
            current_block = [line]
            in_traceback = True
            continue
        if in_traceback:
            current_block.append(line)
            if _EXC_LINE_RE.match(stripped):
                failure_blocks.append(current_block)
                current_block = []
                in_traceback = False
            continue
        if not _NOISE_RE.match(stripped) and (
            _FAILED_NODE_RE.match(stripped)
            or _EXC_LINE_RE.match(stripped)
            or stripped.startswith(("E   ", ">   ", "ERROR", "CRITICAL", "FATAL"))
        ):
            summary_lines.append(line)

    if current_block:
        failure_blocks.append(current_block)

    # Assemble within max_chars: always keep summary first, then evenly budget each failure block
    # preserving each block's header and tail (root exception + assertion lines).
    summary_text = "\n".join(summary_lines[:80]).strip()
    if len(summary_text) > max_chars // 2:
        summary_text = summary_text[: max_chars // 2]

    remaining = max_chars - len(summary_text) - (80 if summary_text else 0)
    kept_blocks: list[str] = []
    if failure_blocks and remaining > 200:
        per_block = max(250, remaining // min(len(failure_blocks), 8))
        for block in failure_blocks[:8]:
            joined = "\n".join(block).strip()
            if len(joined) <= per_block:
                kept_blocks.append(joined)
            else:
                head_len = per_block // 3
                tail_len = per_block - head_len - 25
                kept_blocks.append(
                    f"{joined[:head_len]}\n... [trimmed] ...\n{joined[-tail_len:]}"
                )
        if len(failure_blocks) > 8:
            kept_blocks.append(f"... (+{len(failure_blocks) - 8} more failure blocks omitted)")

    parts: list[str] = []
    if summary_text:
        parts.append("=== SUMMARY / KEY ERRORS ===\n" + summary_text)
    if kept_blocks:
        parts.append("=== FAILURE TRACEBACKS ===\n" + "\n\n".join(kept_blocks))
    if not parts:
        # Fallback for unstructured CI logs: keep head + tail.
        half = max_chars // 2 - 20
        parts.append(f"{clean[:half]}\n... [trimmed] ...\n{clean[-half:]}")

    compressed = "\n\n".join(parts)[:max_chars].strip()
    return CompressedLog(
        text=compressed,
        original_lines=original_lines,
        kept_lines=len(compressed.splitlines()),
        original_chars=original_chars,
        kept_chars=len(compressed),
        was_truncated=True,
        error_signature=signature,
        extracted_files=files,
        extracted_keywords=keywords,
    )
