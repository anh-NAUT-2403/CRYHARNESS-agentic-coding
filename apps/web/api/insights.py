"""API chỉ đọc cho dashboard eval, lịch sử trace và audit log (không chạy agent, không ghi gì).

GET  /api/evals              báo cáo eval đã chuẩn hoá + regression + live_repeat mới nhất
GET  /api/traces             danh sách file trace (web, MCP, eval)
GET  /api/traces/view?path=  nội dung một trace (đường dẫn phải nằm trong các thư mục cho phép)
GET  /api/audit              audit MCP (chuỗi hash) + audit phê duyệt UC-05 (SQLite chỉ ghi thêm)
POST /api/audit/verify       kiểm tra lại chuỗi hash của audit log MCP
"""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from evals.summary import all_reports, latest_by_uc, trace_stats
from fastapi import APIRouter, HTTPException, Query

from harness.mcp.audit import verify_audit_log

PROJECT = Path(__file__).resolve().parents[3]
MAX_EVENTS = 3000
MAX_TRACES = 400


def _json_files(folder: Path, pattern: str) -> list[Path]:
    return sorted(folder.glob(pattern), key=lambda p: p.stat().st_mtime) if folder.is_dir() else []


def _latest_json(folder: Path, pattern: str, root: Path) -> dict[str, Any] | None:
    files = _json_files(folder, pattern)
    if not files:
        return None
    return {
        "path": files[-1].relative_to(root).as_posix(),
        **json.loads(files[-1].read_text(encoding="utf-8")),
    }


def _merged_repeats(folder: Path, root: Path) -> dict[str, Any] | None:
    """Mỗi UC lấy lần chạy lặp mới nhất có số liệu (các UC có thể chạy lặp ở các lần khác nhau)."""
    ucs: dict[str, Any] = {}
    repeat = 0
    for path in _json_files(folder, "live_repeat-*.json"):
        data = json.loads(path.read_text(encoding="utf-8"))
        for uc, stats in data.get("ucs", {}).items():
            if stats.get("pass_rate", {}).get("mean") is not None:
                ucs[uc] = {**stats, "source": path.relative_to(root).as_posix()}
                repeat = max(repeat, data.get("repeat", 0))
    return {"repeat": repeat, "ucs": dict(sorted(ucs.items()))} if ucs else None


def _read_jsonl(path: Path, limit: int) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8", errors="replace") as stream:
        for line in stream:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
            if len(rows) >= limit:
                break
    return rows


def create_insights_router(project: Path = PROJECT) -> APIRouter:
    router = APIRouter(prefix="/api")
    trace_roots = {
        "web": project / "runs" / "web",
        "mcp": project / "runs" / "mcp",
        "eval": project / "evals" / "reports",
        "sample": project / "traces_sample",
    }
    mcp_audit = project / "runs" / "mcp" / "audit.jsonl"

    def _allowed(path: Path) -> bool:
        return path.suffix == ".jsonl" and any(
            path.is_relative_to(r.resolve()) for r in trace_roots.values()
        )

    @router.get("/evals")
    def evals() -> dict[str, Any]:
        rows = all_reports(project / "evals" / "reports")
        reports = project / "evals" / "reports"
        return {
            "latest": sorted(
                latest_by_uc(rows).values(), key=lambda r: (r["uc"], r["variant"], r["mode"])
            ),
            "history": rows[:300],
            "regression": _latest_json(reports / "regression", "regression-*.json", project),
            "live_repeat": _merged_repeats(reports / "live_repeat", project),
        }

    @router.get("/traces")
    def traces() -> list[dict[str, Any]]:
        found = []
        for source, root in trace_roots.items():
            if not root.is_dir():
                continue
            for path in root.rglob("*.jsonl"):
                if path.name == "audit.jsonl":
                    continue
                stat = path.stat()
                found.append(
                    {
                        "path": path.relative_to(project).as_posix(),
                        "source": source,
                        "name": path.stem,
                        "size": stat.st_size,
                        "modified": datetime.fromtimestamp(stat.st_mtime, UTC).isoformat(
                            timespec="seconds"
                        ),
                    }
                )
        return sorted(found, key=lambda r: r["modified"], reverse=True)[:MAX_TRACES]

    @router.get("/traces/view")
    def trace_view(path: str = Query(..., max_length=500)) -> dict[str, Any]:
        target = (project / path).resolve()
        if not _allowed(target) or not target.is_file():
            raise HTTPException(404, "Không tìm thấy trace trong các thư mục cho phép.")
        events = _read_jsonl(target, MAX_EVENTS)
        kinds: dict[str, int] = {}
        for event in events:
            kinds[event.get("kind", "?")] = kinds.get(event.get("kind", "?"), 0) + 1
        return {
            "path": path,
            "events": events,
            "kinds": kinds,
            "stats": trace_stats(target),
            "truncated": len(events) >= MAX_EVENTS,
        }

    @router.get("/audit")
    def audit() -> dict[str, Any]:
        mcp = _read_jsonl(mcp_audit, 100_000)[-500:] if mcp_audit.is_file() else []
        approvals = []
        for db in sorted((project / "runs").rglob("*.approvals.sqlite3"))[-40:]:
            try:
                conn = sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True)
                rows = conn.execute("SELECT payload FROM audit_logs ORDER BY id").fetchall()
                conn.close()
            except sqlite3.Error:
                continue
            approvals += [json.loads(row[0]) for row in rows]
        approvals.sort(key=lambda r: str(r.get("timestamp", "")), reverse=True)
        return {
            "mcp": list(reversed(mcp)),
            "mcp_path": "runs/mcp/audit.jsonl",
            "approvals": approvals[:300],
        }

    @router.post("/audit/verify")
    def audit_verify() -> dict[str, Any]:
        if not mcp_audit.is_file():
            return {"valid": True, "count": 0, "message": "Chưa có audit log MCP."}
        valid, count = verify_audit_log(mcp_audit)
        return {
            "valid": valid,
            "count": count,
            "message": f"Chuỗi hash hợp lệ ({count} bản ghi)."
            if valid
            else f"Chuỗi hash bị phá ở bản ghi {count + 1}: audit log đã bị sửa.",
        }

    return router
