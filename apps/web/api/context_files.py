"""Convert allowed local/project files (docs & code) into safe Markdown context."""

from __future__ import annotations

import base64
import html
import io
import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

from fastapi import HTTPException

from harness.safety.path_jail import is_denied_relative
from harness.safety.redaction import redact_secret_values

MAX_UPLOAD_BYTES = 2 * 1024 * 1024  # 2 MiB raw file cap
MAX_MARKDOWN_CHARS = 24_000

DOC_EXTENSIONS: frozenset[str] = frozenset(
    {".md", ".markdown", ".txt", ".rst", ".docx", ".html", ".htm", ".csv", ".tsv", ".log"}
)
CODE_EXTENSIONS: dict[str, str] = {
    ".py": "python",
    ".pyi": "python",
    ".js": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".ts": "typescript",
    ".tsx": "tsx",
    ".jsx": "jsx",
    ".java": "java",
    ".c": "c",
    ".h": "c",
    ".cpp": "cpp",
    ".hpp": "cpp",
    ".cs": "csharp",
    ".go": "go",
    ".rs": "rust",
    ".rb": "ruby",
    ".php": "php",
    ".sql": "sql",
    ".sh": "bash",
    ".ps1": "powershell",
    ".bat": "bat",
    ".css": "css",
    ".scss": "scss",
    ".json": "json",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".toml": "toml",
    ".ini": "ini",
    ".cfg": "ini",
    ".xml": "xml",
}
ALLOWED_EXTENSIONS: frozenset[str] = DOC_EXTENSIONS | frozenset(CODE_EXTENSIONS)

_TAG_RE = re.compile(r"<[^>]+>")
_SCRIPT_STYLE_RE = re.compile(r"<(script|style)\b[^>]*>.*?</\1>", re.I | re.S)


def _validate_filename(filename: str) -> tuple[str, str]:
    clean = Path(filename.replace("\\", "/")).name.strip()
    if not clean or "\x00" in clean:
        raise HTTPException(400, "Tên tệp không hợp lệ.")
    if is_denied_relative(clean) or clean.lower().startswith(".env"):
        raise HTTPException(400, "Không cho phép đính kèm tệp nhạy cảm hoặc chứa bí mật.")
    suffix = Path(clean).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            400,
            f"Định dạng '{suffix or 'không có đuôi'}' chưa được hỗ trợ chuyển sang Markdown.",
        )
    return clean, suffix


def _extract_docx_markdown(raw: bytes) -> str:
    try:
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            xml_bytes = archive.read("word/document.xml")
    except (zipfile.BadZipFile, KeyError, OSError) as exc:
        raise HTTPException(400, "Không đọc được nội dung tệp .docx.") from exc
    try:
        root = ET.fromstring(xml_bytes)
    except ET.ParseError as exc:
        raise HTTPException(400, "Cấu trúc XML của tệp .docx không hợp lệ.") from exc
    paragraphs: list[str] = []
    for para in root.iter():
        if para.tag.endswith("}p") or para.tag == "p":
            texts = [
                node.text
                for node in para.iter()
                if (node.tag.endswith("}t") or node.tag == "t") and node.text
            ]
            line = "".join(texts).strip()
            if line:
                paragraphs.append(line)
    return "\n\n".join(paragraphs)


def _extract_html_markdown(text: str) -> str:
    stripped = _SCRIPT_STYLE_RE.sub("", text)
    stripped = re.sub(r"</?(?:p|div|br|li|tr|h[1-6])\b[^>]*>", "\n", stripped, flags=re.I)
    stripped = _TAG_RE.sub("", stripped)
    lines = [html.unescape(line).strip() for line in stripped.splitlines()]
    return "\n".join(line for line in lines if line)


def convert_bytes_to_markdown(filename: str, raw: bytes) -> dict[str, object]:
    clean, suffix = _validate_filename(filename)
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(400, "Tệp vượt quá giới hạn 2 MB.")
    if suffix == ".docx":
        body = _extract_docx_markdown(raw)
        markdown = f"# {clean}\n\n{body}".strip()
    else:
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            text = raw.decode("utf-8", errors="replace")
        text = text.replace("\r\n", "\n").strip()
        if suffix in {".html", ".htm"}:
            markdown = f"# {clean}\n\n{_extract_html_markdown(text)}".strip()
        elif suffix in CODE_EXTENSIONS:
            lang = CODE_EXTENSIONS[suffix]
            markdown = f"# {clean}\n\n```{lang}\n{text}\n```"
        else:
            markdown = f"# {clean}\n\n{text}".strip()

    markdown = redact_secret_values(markdown)
    truncated = len(markdown) > MAX_MARKDOWN_CHARS
    if truncated:
        markdown = markdown[:MAX_MARKDOWN_CHARS] + "\n...[đã rút gọn nội dung]"
    return {
        "name": clean,
        "key": clean.casefold(),
        "markdown": markdown,
        "chars": len(markdown),
        "truncated": truncated,
    }


def decode_base64_payload(content_base64: str) -> bytes:
    try:
        return base64.b64decode(content_base64, validate=True)
    except (ValueError, TypeError) as exc:
        raise HTTPException(400, "Dữ liệu tệp không hợp lệ.") from exc
