"""Audit log cho MCP server: JSONL chỉ ghi thêm, mỗi dòng nối hash với dòng trước.

Mỗi bản ghi có `prev_hash` và `hash = sha256(prev_hash + nội dung)`. Sửa hay xoá một dòng ở giữa
làm đứt chuỗi hash, nên `verify_audit_log` phát hiện được log đã bị chỉnh tay.
"""

from __future__ import annotations

import hashlib
import json
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from harness.safety.redaction import redact_data

GENESIS_HASH = "0" * 64


def _digest(prev_hash: str, body: dict[str, Any]) -> str:
    payload = json.dumps(body, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256((prev_hash + payload).encode("utf-8")).hexdigest()


class AuditLog:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._last_hash = self._read_last_hash()

    def _read_last_hash(self) -> str:
        if not self.path.exists():
            return GENESIS_HASH
        last = GENESIS_HASH
        with self.path.open(encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    try:
                        last = json.loads(line).get("hash", last)
                    except json.JSONDecodeError:
                        continue
        return last

    def append(self, **entry: Any) -> dict[str, Any]:
        with self._lock:
            body = {
                "ts": datetime.now(UTC).isoformat(timespec="milliseconds"),
                **redact_data(entry),
                "prev_hash": self._last_hash,
            }
            body["hash"] = _digest(self._last_hash, body)
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(body, ensure_ascii=False, default=str) + "\n")
            self._last_hash = body["hash"]
            return body


def verify_audit_log(path: str | Path) -> tuple[bool, int]:
    """Kiểm tra chuỗi hash. Trả về (hợp lệ, số dòng đã kiểm)."""
    prev = GENESIS_HASH
    count = 0
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            record = json.loads(line)
            stored = record.pop("hash", None)
            if record.get("prev_hash") != prev or stored != _digest(prev, record):
                return False, count
            prev = stored
            count += 1
    return True, count
