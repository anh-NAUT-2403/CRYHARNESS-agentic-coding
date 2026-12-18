"""``python -m evals.run --all``: chạy mọi suite offline (không tốn token) + 5 case tấn công.

Mỗi suite chạy bằng chính lệnh ``python -m evals.run --uc X --offline`` trong tiến trình riêng,
rồi gom kết quả vào ``evals/reports/all/all-<thời điểm>.json``. Phần live xem ``evals.live_repeat``.
"""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import UTC, datetime

from evals.summary import ROOT, normalize

SUITES = [
    ("uc02", ["--offline"]),
    ("uc03", ["--offline"]),
    ("uc04", ["--offline"]),
    ("uc05", ["--offline"]),
    ("uc06", ["--offline"]),
    ("uc07", ["--offline"]),
    ("uc08", ["--offline"]),
    ("uc11", []),
    ("security", []),
]


def run_all() -> int:
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out_dir = ROOT / "evals" / "reports" / "all" / stamp
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for uc, extra in SUITES:
        output = out_dir / f"{uc}.json"
        print(f"[all] {uc} ...", flush=True)
        done = subprocess.run(
            [sys.executable, "-m", "evals.run", "--uc", uc, *extra, "--output", str(output)],
            cwd=ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        row = normalize(output) if output.exists() else None
        status = row["status"] if row else f"ERROR (exit {done.returncode})"
        rows.append(
            {
                "uc": uc,
                "status": status,
                "passed": row and row["passed"],
                "total": row and row["total"],
                "report": row and row["path"],
            }
        )
        print(f"      {status} {row['passed']}/{row['total']}" if row else f"      {status}")
    print("[all] UC-01 cần LLM thật: python -m evals.run --uc uc01 --target shop")
    summary = {
        "generated_at": stamp,
        "suites": rows,
        "all_passed": all(str(r["status"]).upper() == "PASS" for r in rows),
    }
    (out_dir.parent / f"all-{stamp}.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return 0 if summary["all_passed"] else 1
