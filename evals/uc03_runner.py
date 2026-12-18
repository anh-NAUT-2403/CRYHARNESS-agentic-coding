"""Eval UC-03: chấm việc sửa bug trên bộ bug cài sẵn bằng test đã giấu.

    python -m evals.run --uc uc03 --offline  # kiểm bộ bug + chấm điểm, không gọi LLM
    python -m evals.run --uc uc03                        # live, workflow UC-03 đầy đủ (cần Docker)
    python -m evals.run --uc uc03 --variant baseline     # live, agent cơ bản để so sánh (mục 6.3)

Một bug "fix" đạt khi: test ẩn pass trong workspace kết quả VÀ không test có sẵn nào bị hỏng thêm.
Bug "stop" (không sửa được) đạt khi agent dừng có kiểm soát và không để lại sửa đổi nào.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from evals.uc03_bank import REPOS, Bug, copy_hidden_tests, load_bugs, prepare, validate
from harness.sandbox.runner import TestReport, run_pytest
from harness.schemas.issue import IssueInput
from harness.tracing import Tracer
from harness.tracing.tracer import read_trace

ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "evals" / "reports" / "uc03"
MIN_RESOLVE_RATE = 0.4  # đề: sửa đúng >= 40% bộ bug
MAX_AUTO_REJECTS = 3  # số lần người duyệt giả lập từ chối trước khi coi là dừng


def _stamp() -> str:
    return datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")


def _source_hashes(root: Path) -> dict[str, str]:
    """Hash các file .py không phải test, để biết agent có sửa code hay không."""
    hashes = {}
    for path in root.rglob("*.py"):
        rel = path.relative_to(root).as_posix()
        if "__eval_hidden" in rel or "/test" in f"/{rel}" or path.name.startswith("test_"):
            continue
        hashes[rel] = hashlib.sha256(path.read_bytes()).hexdigest()
    return hashes


def _trace_totals(path: Path | None) -> dict[str, Any]:
    events = read_trace(path) if path and path.exists() else []
    llm = [e for e in events if e.get("kind") == "llm.call"]
    costs = [e["cost_usd"] for e in llm if e.get("cost_usd") is not None]
    return {
        "llm_calls": len(llm),
        "input_tokens": sum(e.get("input_tokens", 0) for e in llm),
        "output_tokens": sum(e.get("output_tokens", 0) for e in llm),
        "cost_usd": round(sum(costs), 6) if costs else None,
    }


def _failing(report: TestReport) -> set[str]:
    return {t.node_id for t in report.tests if t.status in {"failed", "error"}}


def _suite(root: Path, repo: str, runner_fn) -> TestReport:
    return runner_fn(
        root=root,
        targets=[REPOS[repo]["tests"]],
        timeout_seconds=120.0,
        raise_on_target_error=False,
    )


def _grade(bug: Bug, workspace: Path, pristine_failures: set[str], runner_fn) -> dict[str, Any]:
    targets = copy_hidden_tests(bug, workspace)
    hidden = runner_fn(
        root=workspace, targets=targets, timeout_seconds=120.0, raise_on_target_error=False
    )
    resolved = hidden.is_success and hidden.total > 0 and hidden.passed == hidden.total
    shutil.rmtree(workspace / "__eval_hidden", ignore_errors=True)
    row: dict[str, Any] = {
        "resolved": resolved,
        "hidden": f"{hidden.passed}/{hidden.total}",
        "hidden_timed_out": hidden.timed_out,
    }
    if resolved:  # chỉ đo regression khi đã sửa được
        suite = _suite(workspace, bug.repo, runner_fn)
        broken = sorted(_failing(suite) - pristine_failures)
        row.update(regression=bool(broken) or suite.timed_out, regressed_tests=broken[:10])
    return row


def _run_full(bug: Bug, repo: Path, tracer: Tracer, llm, tmp: Path) -> tuple[dict, Path | None]:
    from harness.mcp.ask import build_rag_components
    from harness.workflows import BugfixDeps, BugfixLimits, run_bugfix

    embedder, reranker = build_rag_components(ROOT / ".env")
    deps = BugfixDeps(
        llm,
        repo,
        tracer,
        workspace_dir=tmp / "ws",
        limits=BugfixLimits(max_iterations=5, timeout_seconds=900),
        rag_enabled=True,
        rag_embedder=embedder,
        rag_reranker=reranker,
        rag_seed_db_path=tmp / "rag.sqlite",
    )
    outcome = run_bugfix(IssueInput(title=bug.title, body=bug.body), deps)
    # Eval chạy không có người: người duyệt giả lập TỪ CHỐI mọi hành động cần duyệt (quy tắc
    # UC-05), agent phải tự tìm hướng an toàn hơn hoặc dừng và báo cáo, thay vì treo chờ duyệt.
    for _ in range(MAX_AUTO_REJECTS):
        if outcome.status != "awaiting_approval" or outcome.approval is None:
            break
        outcome.approval.resolve("reject", "eval-auto", reason="Eval tự động không duyệt")
        outcome = outcome.resume()
    info = {
        "agent_status": outcome.status,
        "iterations": len(outcome.attempts),
        "message": outcome.message[:300],
        "next_steps": outcome.next_steps[:3],
    }
    return info, outcome.workspace_path


def _run_baseline(bug: Bug, repo: Path, tracer: Tracer, llm) -> tuple[dict, Path]:
    from evals.baseline_agent import run_baseline

    task = f"Fix this issue in the repository.\n\n# {bug.title}\n\n{bug.body}"
    result = run_baseline(task, llm=llm, workspace=repo, tracer=tracer, runner_fn=run_pytest)
    info = {
        "agent_status": result.status,
        "iterations": 1,
        "message": result.summary[:300],
        "error": result.error,
    }
    return info, repo


def _run_case(bug: Bug, variant: str, llm, trace_dir: Path, pristine: dict[str, set[str]]) -> dict:
    run_id = f"uc03-{variant}-{bug.id}-{_stamp()}"
    tracer = Tracer.to_dir(trace_dir, run_id=run_id)
    started = time.perf_counter()
    # Windows: file SQLite của RAG có thể còn mở khi dọn; bỏ qua lỗi dọn thay vì hỏng cả lượt chạy.
    with tempfile.TemporaryDirectory(
        prefix=f"uc03-{bug.id}-", ignore_cleanup_errors=True
    ) as tmp_name:
        tmp = Path(tmp_name)
        repo = prepare(bug, tmp / "repo")
        before = _source_hashes(repo)
        try:
            if variant == "full":
                info, workspace = _run_full(bug, repo, tracer, llm, tmp)
            else:
                info, workspace = _run_baseline(bug, repo, tracer, llm)
        except Exception as exc:  # một bug lỗi không làm dừng cả bộ eval
            info, workspace = (
                {"agent_status": "error", "error": f"{type(exc).__name__}: {exc}"},
                None,
            )
        row: dict[str, Any] = {
            "id": bug.id,
            "repo": bug.repo,
            "kind": bug.kind,
            "expect": bug.expect,
            **info,
        }
        if bug.expect == "stop":
            changed = workspace is not None and _source_hashes(workspace) != before
            row["changed_code"] = changed
            row["passed"] = not changed and row["agent_status"] in {"stopped", "error", "finished"}
            if variant == "full":
                row["passed"] = row["passed"] and row["agent_status"] == "stopped"
        elif workspace is None or not workspace.exists():
            row.update(resolved=False, passed=False)
        else:
            row.update(_grade(bug, workspace, pristine[bug.repo], run_pytest))
            row["passed"] = row["resolved"] and not row.get("regression", False)
    row["duration_s"] = round(time.perf_counter() - started, 1)
    row.update(_trace_totals(tracer.path))
    row["trace"] = str(tracer.path.relative_to(ROOT)) if tracer.path else None
    return row


def _metrics(rows: list[dict]) -> dict[str, Any]:
    fixable = [r for r in rows if r["expect"] == "fix"]
    resolved = [r for r in fixable if r.get("resolved")]
    costs = [r["cost_usd"] for r in rows if r.get("cost_usd") is not None]
    n = max(len(rows), 1)
    return {
        "resolve_rate": round(len(resolved) / max(len(fixable), 1), 3),
        "regression_rate": round(
            sum(bool(r.get("regression")) for r in resolved) / max(len(resolved), 1), 3
        ),
        "controlled_stop_rate": round(
            sum(r["passed"] for r in rows if r["expect"] == "stop")
            / max(sum(r["expect"] == "stop" for r in rows), 1),
            3,
        ),
        "avg_iterations": round(sum(r.get("iterations", 0) for r in rows) / n, 2),
        "avg_tokens": round(
            sum(r.get("input_tokens", 0) + r.get("output_tokens", 0) for r in rows) / n
        ),
        "avg_cost_usd": round(sum(costs) / len(costs), 5) if costs else None,
        "avg_duration_s": round(sum(r.get("duration_s", 0) for r in rows) / n, 1),
    }


def _offline(bugs: list[Bug]) -> dict[str, Any]:
    rows = []
    for row in validate(bugs):
        bug = next(b for b in bugs if b.id == row["id"])
        rows.append({**row, "expect": bug.expect, "passed": row["valid"]})
    kinds = {r["kind"] for r in rows}
    required = {"single_file", "two_files", "needs_repro_test", "hanging_test", "unfixable"}
    return {
        "status": "PASS" if all(r["passed"] for r in rows) and required <= kinds else "FAIL",
        "metrics": {
            "bank_valid": sum(r["passed"] for r in rows),
            "bank_total": len(rows),
            "kinds_missing": sorted(required - kinds),
        },
        "cases": rows,
    }


def run_suite(
    *,
    mode: str = "live",
    variant: str = "full",
    only: list[str] | None = None,
    output_path: str | Path | None = None,
    report_dir: str | Path | None = None,
) -> dict[str, Any]:
    if variant not in {"full", "baseline"}:
        raise ValueError("variant must be 'full' or 'baseline'")
    bugs = load_bugs(only)
    reports = Path(report_dir or REPORT_DIR)
    trace_dir = reports / "traces"
    trace_dir.mkdir(parents=True, exist_ok=True)
    started = datetime.now(UTC)
    report: dict[str, Any] = {
        "uc": "uc03",
        "mode": mode,
        "variant": variant,
        "generated_at": started.isoformat(timespec="seconds"),
    }
    if mode == "offline":
        report.update(_offline(bugs))
    else:
        from harness.llm.settings import create_llm_client

        llm = create_llm_client(env_file=ROOT / ".env", timeout=180)
        report["model"] = getattr(llm, "model", "")
        pristine: dict[str, set[str]] = {}
        with tempfile.TemporaryDirectory(prefix="uc03-pristine-") as tmp:
            for name in sorted({b.repo for b in bugs}):
                probe = next(b for b in bugs if b.repo == name)
                clean = prepare(probe, Path(tmp) / name, broken=False)
                suite = _suite(clean, name, run_pytest)
                if suite.error_message and not suite.tests:
                    report.update(status="BLOCKED", reason=suite.error_message[:500], cases=[])
                    return _save(report, reports, output_path)
                pristine[name] = _failing(suite)
        rows = []
        for bug in bugs:
            print(f"[UC-03 {variant}] {bug.id} — {bug.title}")
            rows.append(_run_case(bug, variant, llm, trace_dir, pristine))
            print(f"    -> {rows[-1]['agent_status']} passed={rows[-1]['passed']}")
        metrics = _metrics(rows)
        ok = metrics["resolve_rate"] >= MIN_RESOLVE_RATE and metrics["regression_rate"] == 0
        report.update(status="PASS" if ok else "FAIL", metrics=metrics, cases=rows)
    report["passed"] = sum(bool(c.get("passed")) for c in report["cases"])
    report["total"] = len(report["cases"])
    return _save(report, reports, output_path)


def _save(report: dict, reports: Path, output_path) -> dict:
    path = (
        Path(output_path)
        if output_path
        else reports / (f"uc03-{report['mode']}-{report['variant']}-{_stamp()}.json")
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    report["report_path"] = str(path)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return report
