"""Đưa báo cáo eval của mọi UC về một dạng chung: tỉ lệ pass, token, chi phí, độ trễ.

Mỗi UC tự ghi báo cáo theo định dạng riêng; module này chỉ ĐỌC và chuẩn hoá, không sửa runner nào.
Dùng bởi dashboard web (``/api/evals``), ``evals.live_repeat`` và ``evals.regression``.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "evals" / "reports"
_PRICING = yaml.safe_load((ROOT / "evals" / "pricing.yaml").read_text(encoding="utf-8"))
_UC_NAMES = {
    "uc01": "Phân loại issue",
    "uc02": "Hỏi đáp codebase",
    "uc03": "Sửa bug",
    "uc04": "Tính năng nhiều bước",
    "uc05": "Duyệt hành động rủi ro",
    "uc06": "Reviewer agent",
    "uc07": "Sinh unit test",
    "uc08": "Phân tích log CI",
    "uc11": "MCP server",
    "security": "5 case tấn công",
}


def estimate_cost(input_tokens: int, output_tokens: int, model: str | None = None) -> float | None:
    price = _PRICING["models"].get(model or "") or _PRICING["models"].get(_PRICING["default"])
    if not price or not (input_tokens or output_tokens):
        return None
    return round((input_tokens * price["input"] + output_tokens * price["output"]) / 1e6, 6)


def _trace_paths(node: Any, found: set[Path]) -> None:
    if isinstance(node, dict):
        for value in node.values():
            _trace_paths(value, found)
    elif isinstance(node, list):
        for value in node:
            _trace_paths(value, found)
    elif isinstance(node, str) and node.endswith(".jsonl"):
        path = Path(node) if Path(node).is_absolute() else ROOT / node
        if path.is_file():
            found.add(path.resolve())


def trace_stats(path: Path) -> dict[str, Any]:
    """Token, chi phí và thời gian của một file trace JSONL."""
    tokens_in = tokens_out = 0
    costs: list[float] = []
    stamps: list[str] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if event.get("ts"):
            stamps.append(event["ts"])
        if event.get("kind") == "llm.call":
            tokens_in += event.get("input_tokens", 0) or 0
            tokens_out += event.get("output_tokens", 0) or 0
            if event.get("cost_usd") is not None:
                costs.append(event["cost_usd"])
    seconds = 0.0
    if len(stamps) >= 2:
        first, last = (datetime.fromisoformat(s) for s in (min(stamps), max(stamps)))
        seconds = (last - first).total_seconds()
    return {
        "input_tokens": tokens_in,
        "output_tokens": tokens_out,
        "cost_usd": sum(costs) if costs else None,
        "seconds": seconds,
    }


def _counts(report: dict, cases: list) -> tuple[int, int]:
    for passed_key, total_key in (("passed", "total"), ("passed_cases", "total_cases")):
        if isinstance(report.get(passed_key), int) and isinstance(report.get(total_key), int):
            return report[passed_key], report[total_key]
    metrics = report.get("metrics") or {}
    if isinstance(metrics.get("cases_passed"), int):
        return metrics["cases_passed"], metrics.get("cases_total", len(cases))
    return sum(bool(c.get("passed")) for c in cases if isinstance(c, dict)), len(cases)


def normalize(path: Path) -> dict[str, Any] | None:
    """Một báo cáo bất kỳ -> {uc, variant, mode, pass_rate, avg_tokens, avg_cost_usd, ...}."""
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(raw, dict):
        return None
    report = raw.get("benchmark", raw)  # UC-01 bọc kết quả trong "benchmark"
    uc = str(report.get("uc") or report.get("uc_id") or "").lower().replace("-", "")
    if not uc:
        uc = next((p for p in path.parts if p.startswith("uc") and len(p) == 4), "")
    if uc not in _UC_NAMES:
        return None
    cases = report.get("cases") or report.get("case_results") or []
    passed, total = _counts(report, cases)
    if not total:
        return None
    traces: set[Path] = set()
    _trace_paths(raw, traces)
    stats = [trace_stats(t) for t in traces]
    rows = [c for c in cases if isinstance(c, dict)]
    tok_in = sum(c.get("input_tokens", 0) or 0 for c in rows) or sum(
        s["input_tokens"] for s in stats
    )
    tok_out = sum(c.get("output_tokens", 0) or 0 for c in rows) or sum(
        s["output_tokens"] for s in stats
    )
    tok_in += sum(c.get("tokens", 0) or 0 for c in rows) if not tok_in else 0
    known_costs = [s["cost_usd"] for s in stats if s["cost_usd"] is not None]
    cost = sum(known_costs) if known_costs else estimate_cost(tok_in, tok_out, report.get("model"))
    seconds = [
        c.get("duration_s")
        or (c.get("latency_ms") or 0) / 1000
        or c.get("duration_seconds")
        or (c.get("duration_ms") or 0) / 1000
        for c in rows
    ]
    seconds = [s for s in seconds if s] or [s["seconds"] for s in stats if s["seconds"]]
    stamp = (
        report.get("generated_at")
        or report.get("finished_at")
        or raw.get("timestamp")
        or datetime.fromtimestamp(path.stat().st_mtime, UTC).isoformat(timespec="seconds")
    )
    return {
        "uc": uc,
        "name": _UC_NAMES[uc],
        "variant": report.get("variant", "full"),
        "mode": report.get("mode", "live"),
        "status": report.get("status", ""),
        "passed": passed,
        "total": total,
        "pass_rate": round(passed / total, 3),
        "avg_tokens": round((tok_in + tok_out) / total) if tok_in + tok_out else None,
        "avg_cost_usd": round(cost / total, 6) if cost else None,
        "cost_estimated": not known_costs and bool(cost),
        "avg_latency_s": round(sum(seconds) / len(seconds), 2) if seconds else None,
        "metrics": report.get("metrics") or report.get("summary_metrics") or {},
        "generated_at": str(stamp),
        "path": path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path),
    }


def all_reports(root: Path = REPORTS) -> list[dict[str, Any]]:
    """Mọi báo cáo đọc được, mới nhất trước. Bỏ qua thư mục traces."""
    rows = []
    for path in root.rglob("*.json"):
        if "traces" in path.parts or path.name == "latest.json":
            continue
        row = normalize(path)
        if row:
            rows.append(row)
    return sorted(rows, key=lambda r: r["generated_at"], reverse=True)


def latest_by_uc(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Báo cáo mới nhất cho mỗi (uc, variant, mode)."""
    latest: dict[str, dict[str, Any]] = {}
    for row in rows:
        latest.setdefault(f"{row['uc']}|{row['variant']}|{row['mode']}", row)
    return latest
