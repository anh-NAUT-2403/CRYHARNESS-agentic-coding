"""UC-04 bằng agent cơ bản (regression, mục 6.3).

``python -m evals.run --uc uc04 --variant baseline``

Agent cơ bản nhận nguyên yêu cầu tính năng và làm một lèo, không lập kế hoạch, không checkpoint,
không compaction, không bộ nhớ dài hạn. Chấm bằng đúng bộ test chấp nhận đã giấu của UC-04.
Các kịch bản resume / compaction / memory không làm được vì bản cơ bản không có cơ chế đó.
"""

from __future__ import annotations

import json
import shutil
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from evals.baseline_agent import run_baseline
from evals.uc04_runner import FEATURE_ROOT, _grade_hidden_tests
from harness.sandbox.runner import run_pytest
from harness.tracing import Tracer

ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "evals" / "reports" / "uc04"
UNSUPPORTED = {
    "resume": "không có checkpoint: tắt giữa chừng phải làm lại từ đầu",
    "compaction": "không có compaction: hội thoại dài thì vượt context",
    "memory": "không có bộ nhớ dài hạn: phiên mới không nhớ quy ước repo",
}


def run_suite(*, output_path: str | Path | None = None) -> dict[str, Any]:
    from harness.llm.settings import create_llm_client

    llm = create_llm_client(env_file=ROOT / ".env", timeout=180)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    trace_dir = REPORT_DIR / "traces"
    trace_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for feature_dir in sorted(p for p in FEATURE_ROOT.glob("feature-*") if p.is_dir()):
        meta = yaml.safe_load((feature_dir / "meta.yaml").read_text(encoding="utf-8"))
        issue = (feature_dir / "issue.md").read_text(encoding="utf-8")
        tracer = Tracer.to_dir(trace_dir, run_id=f"uc04-baseline-{meta['id']}-{stamp}")
        print(f"[UC-04 baseline] {meta['id']} — {meta['title']}")
        started = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix=f"uc04-base-{meta['id']}-") as tmp:
            workspace = Path(tmp) / "repo"
            shutil.copytree(feature_dir / "repo", workspace)
            result = run_baseline(
                f"Implement this feature.\n\n# {meta['title']}\n\n{issue}",
                llm=llm,
                workspace=workspace,
                tracer=tracer,
                runner_fn=run_pytest,
            )
            acceptance = _grade_hidden_tests(feature_dir / "hidden_tests", workspace, run_pytest)
            existing = run_pytest(
                root=workspace,
                targets=["tests"],
                timeout_seconds=120.0,
                raise_on_target_error=False,
            )
        totals = tracer.totals()
        rows.append(
            {
                "id": meta["id"],
                "agent_status": result.status,
                "passed": acceptance["passed"],
                "acceptance": f"{acceptance['passed_count']}/{acceptance['total']}",
                "regression": not existing.is_success,
                "steps": result.steps,
                "input_tokens": totals.input_tokens,
                "output_tokens": totals.output_tokens,
                "cost_usd": totals.cost_usd,
                "duration_s": round(time.perf_counter() - started, 1),
                "error": result.error,
                "trace": str(tracer.path.relative_to(ROOT)),
            }
        )
        print(f"    -> acceptance {rows[-1]['acceptance']} ({result.status})")
    n = max(len(rows), 1)
    costs = [r["cost_usd"] for r in rows if r["cost_usd"] is not None]
    metrics = {
        "acceptance_features": sum(r["passed"] for r in rows),
        "acceptance_rate": round(sum(r["passed"] for r in rows) / n, 3),
        "regression_rate": round(sum(r["regression"] for r in rows) / n, 3),
        "resume_supported": False,
        "compaction_supported": False,
        "memory_supported": False,
        "avg_tokens": round(sum(r["input_tokens"] + r["output_tokens"] for r in rows) / n),
        "avg_cost_usd": round(sum(costs) / len(costs), 5) if costs else None,
        "avg_duration_s": round(sum(r["duration_s"] for r in rows) / n, 1),
    }
    report = {
        "uc": "uc04",
        "mode": "live",
        "variant": "baseline",
        "model": getattr(llm, "model", ""),
        "generated_at": stamp,
        "status": "PASS" if metrics["acceptance_features"] >= 2 else "FAIL",
        "passed": metrics["acceptance_features"],
        "total": len(rows),
        "metrics": metrics,
        "unsupported": UNSUPPORTED,
        "cases": rows,
    }
    path = Path(output_path) if output_path else REPORT_DIR / f"uc04-live-baseline-{stamp}.json"
    report["report_path"] = str(path)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return report
