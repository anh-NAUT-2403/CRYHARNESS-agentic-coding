"""Tracer: ghi lại mọi việc agent làm thành các event có thứ tự, lưu JSONL.

Mỗi dòng JSON là một event: {run_id, seq, ts, kind, ...dữ liệu}. Các kind dùng trong hệ thống:

    run.start / run.end          bao quanh một lần chạy
    node.start / node.end        mỗi node của workflow (kèm duration_ms)
    llm.call                     input_tokens, output_tokens, cost_usd, duration_ms
    tool.call                    name, arguments, ok, duration_ms, result (đã cắt ngắn)
    guard.block                  policy từ chối một tool call
    injection.suspected          bộ quét phát hiện chỉ dẫn đáng ngờ
    route.taken                  nhánh route workflow đã đi
"""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from harness.safety.redaction import redact_data

MAX_STRING = 2000


def new_run_id() -> str:
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    return f"{stamp}-{uuid.uuid4().hex[:6]}"


def _clip(value: Any) -> Any:
    if isinstance(value, str) and len(value) > MAX_STRING:
        return f"{value[:MAX_STRING]}...[+{len(value) - MAX_STRING} chars]"
    if isinstance(value, dict):
        return {k: _clip(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clip(v) for v in value]
    return value


class Sink(Protocol):
    def write(self, event: dict[str, Any]) -> None: ...


class MemorySink:
    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []

    def write(self, event: dict[str, Any]) -> None:
        self.events.append(event)


class JsonlSink:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, event: dict[str, Any]) -> None:
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(event, ensure_ascii=False, default=str) + "\n")


@dataclass(frozen=True)
class Totals:
    llm_calls: int = 0
    tool_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float | None = None
    cached_input_tokens: int = 0


class Tracer:
    def __init__(self, run_id: str | None = None, sinks: list[Sink] | None = None) -> None:
        self.run_id = run_id or new_run_id()
        self.memory = MemorySink()
        self._sinks: list[Sink] = [self.memory, *(sinks or [])]
        self._seq = 0

    @classmethod
    def to_dir(cls, directory: str | Path, run_id: str | None = None) -> Tracer:
        """Tracer ghi ra `<directory>/<run_id>.jsonl`."""
        rid = run_id or new_run_id()
        return cls(rid, [JsonlSink(Path(directory) / f"{rid}.jsonl")])

    @property
    def path(self) -> Path | None:
        for sink in self._sinks:
            if isinstance(sink, JsonlSink):
                return sink.path
        return None

    @property
    def events(self) -> list[dict[str, Any]]:
        return self.memory.events

    def event(self, kind: str, **data: Any) -> dict[str, Any]:
        self._seq += 1
        record = {
            "run_id": self.run_id,
            "seq": self._seq,
            "ts": datetime.now(UTC).isoformat(timespec="milliseconds"),
            "kind": kind,
            **_clip(redact_data(data)),
        }
        for sink in self._sinks:
            sink.write(record)
        return record

    @contextmanager
    def span(self, kind: str, **data: Any) -> Iterator[None]:
        """Phát `<kind>.start` rồi `<kind>.end` (kèm duration_ms, và error nếu có ngoại lệ)."""
        self.event(f"{kind}.start", **data)
        started = time.perf_counter()
        try:
            yield
        except BaseException as exc:
            self.event(
                f"{kind}.end",
                **data,
                duration_ms=_ms(started),
                error=f"{type(exc).__name__}: {exc}",
            )
            raise
        self.event(f"{kind}.end", **data, duration_ms=_ms(started))

    def kinds(self) -> list[str]:
        return [e["kind"] for e in self.events]

    def totals(self) -> Totals:
        llm = [e for e in self.events if e["kind"] == "llm.call"]
        costs = [e["cost_usd"] for e in llm if e.get("cost_usd") is not None]
        return Totals(
            llm_calls=len(llm),
            tool_calls=sum(1 for e in self.events if e["kind"] == "tool.call"),
            input_tokens=sum(e.get("input_tokens", 0) for e in llm),
            output_tokens=sum(e.get("output_tokens", 0) for e in llm),
            cached_input_tokens=sum(e.get("cached_input_tokens", 0) for e in llm),
            cost_usd=sum(costs) if costs else None,
        )


def _ms(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 2)


def read_trace(path: str | Path) -> list[dict[str, Any]]:
    """Đọc lại file trace JSONL."""
    with Path(path).open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]
