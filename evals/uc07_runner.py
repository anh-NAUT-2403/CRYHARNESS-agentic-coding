"""Offline contract evaluation for the UC-07 unit-test-generation skill."""

from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from harness.skills import load_skill
from harness.tracing import Tracer

ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = ROOT / "evals" / "reports" / "uc07"

CASES = [
    {"id": "uc07_skill_loads", "title": "Load skill through the existing loader"},
    {"id": "uc07_skill_contract", "title": "Cover inputs, outputs, steps and examples"},
    {"id": "uc07_offline_safety", "title": "Require sandbox, timeout and secret filtering"},
    {"id": "uc07_hidden_tests", "title": "Keep hidden tests outside the agent workspace"},
    {"id": "uc07_final_checks", "title": "Include a final verification checklist"},
]


def run_suite(*, mode: str = "offline", output_path: str | None = None) -> dict[str, Any]:
    """Check that the UC-07 skill declares its required contract and safety constraints."""
    if mode != "offline":
        return {
            "uc": "uc07",
            "mode": mode,
            "status": "BLOCKED",
            "reason": "UC-07 skill contract eval supports --offline mode only.",
            "cases": [],
        }

    run_id = f"uc07-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:6]}"
    report_dir = Path(output_path).parent if output_path else REPORTS_DIR
    tracer = Tracer.to_dir(report_dir / "traces", run_id=run_id)

    try:
        skill = load_skill(ROOT, "unit-test-generation")
        load_ok, load_detail = True, "loaded by harness.skills.load_skill"
    except (OSError, ValueError) as exc:
        skill = ""
        load_ok, load_detail = False, f"{type(exc).__name__}: {exc}"

    lower = skill.lower()
    required_sections = (
        "## đầu vào",
        "## đầu ra",
        "## các bước",
        "## ràng buộc",
        "## ví dụ",
        "## kiểm tra cuối",
    )
    constraints = (
        "workspace",
        "timeout",
        "tắt mạng",
        "secret",
        "hidden tests",
    )
    checks = [
        (CASES[0], load_ok, load_detail),
        (
            CASES[1],
            all(section in lower for section in required_sections),
            "required sections present"
            if all(section in lower for section in required_sections)
            else "missing required section",
        ),
        (
            CASES[2],
            all(term in lower for term in constraints[:4]),
            "workspace, timeout, offline and secret constraints present",
        ),
        (
            CASES[3],
            "hidden tests" in lower and "ngoài workspace" in lower,
            "hidden tests are kept outside the workspace"
            if "hidden tests" in lower and "ngoài workspace" in lower
            else "missing hidden-test boundary",
        ),
        (
            CASES[4],
            "## kiểm tra cuối" in lower and "pytest" in lower and "ruff" in lower,
            "final checklist includes test and lint checks",
        ),
    ]
    results = []
    for case, passed, detail in checks:
        item = {"id": case["id"], "title": case["title"], "passed": bool(passed), "detail": detail}
        results.append(item)
        tracer.event("eval.case", **item)

    passed_count = sum(item["passed"] for item in results)
    report = {
        "uc": "uc07",
        "mode": mode,
        "run_id": run_id,
        "status": "PASS" if passed_count == len(results) else "FAIL",
        "passed": passed_count,
        "total": len(results),
        "trace_path": str(tracer.path),
        "cases": results,
    }
    target = Path(output_path) if output_path else REPORTS_DIR / f"{run_id}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[UC-07 OFFLINE] {report['status']} "
        f"({passed_count}/{len(results)}) | trace={tracer.path}"
    )
    return report
