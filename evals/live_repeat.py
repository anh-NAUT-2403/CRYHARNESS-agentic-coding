"""Chạy live mỗi UC nhiều lần để thấy độ dao động của LLM.

    python -m evals.live_repeat                           # UC-01, 02, 06, 08, mỗi UC 3 lần
    python -m evals.live_repeat --uc uc03 uc04 --repeat 3

Mỗi lần chạy gọi đúng lệnh eval có sẵn (``python -m evals.run --uc X``) trong một tiến trình riêng,
nên không đụng tới logic của runner nào. Kết quả gom thành trung bình / thấp nhất / cao nhất /
độ lệch chuẩn của tỉ lệ pass, token, chi phí và độ trễ, ghi ở ``evals/reports/live_repeat/``.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
from datetime import UTC, datetime

from evals.summary import ROOT, normalize

OUT_DIR = ROOT / "evals" / "reports" / "live_repeat"
LIVE_UCS = ["uc01", "uc02", "uc03", "uc04", "uc06", "uc08"]
DEFAULT_UCS = ["uc01", "uc02", "uc06", "uc08"]  # UC-03/04 chạy lâu, chọn thêm bằng --uc
EXTRA_ARGS = {"uc01": ["--target", "shop"]}
DEFAULT_MODEL = "deepseek/deepseek-v4.1-flash-1214"


def _env(uc: str) -> dict[str, str]:
    """UC-01 dùng client kiểu Anthropic; trỏ nó sang OpenRouter để mọi UC cùng một model."""
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    if uc == "uc01":
        from dotenv import dotenv_values

        cfg = {**dotenv_values(ROOT / ".env"), **os.environ}
        if cfg.get("OPENROUTER_API_KEY"):
            env["ANTHROPIC_API_KEY"] = cfg["OPENROUTER_API_KEY"]
            env["ANTHROPIC_BASE_URL"] = "https://openrouter.ai/api"
            env["ANTHROPIC_MODEL"] = cfg.get("OPENROUTER_MODEL") or DEFAULT_MODEL
    return env


def _spread(values: list[float]) -> dict[str, float | None]:
    values = [v for v in values if v is not None]
    if not values:
        return {"mean": None, "min": None, "max": None, "stdev": None}
    return {
        "mean": round(statistics.mean(values), 4),
        "min": round(min(values), 4),
        "max": round(max(values), 4),
        "stdev": round(statistics.pstdev(values), 4),
    }


def run(ucs: list[str], repeat: int) -> dict:
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    run_dir = OUT_DIR / stamp
    run_dir.mkdir(parents=True, exist_ok=True)
    summary: dict = {"generated_at": stamp, "repeat": repeat, "ucs": {}}
    for uc in ucs:
        runs = []
        for index in range(1, repeat + 1):
            output = run_dir / f"{uc}-run{index}.json"
            command = [
                sys.executable,
                "-m",
                "evals.run",
                "--uc",
                uc,
                *EXTRA_ARGS.get(uc, []),
                "--output",
                str(output),
            ]
            print(f"[live_repeat] {uc} lần {index}/{repeat}", flush=True)
            done = subprocess.run(
                command,
                cwd=ROOT,
                env=_env(uc),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            row = normalize(output) if output.exists() else None
            if row is None:
                print(f"    không có báo cáo (exit {done.returncode}): {done.stderr[-300:]}")
                runs.append({"run": index, "error": (done.stderr or done.stdout)[-500:]})
                continue
            runs.append(
                {
                    "run": index,
                    **{
                        k: row[k]
                        for k in (
                            "status",
                            "passed",
                            "total",
                            "pass_rate",
                            "avg_tokens",
                            "avg_cost_usd",
                            "avg_latency_s",
                            "path",
                        )
                    },
                }
            )
            print(
                f"    {row['passed']}/{row['total']} pass, {row['avg_tokens']} token/case, "
                f"{row['avg_latency_s']}s/case"
            )
        ok = [r for r in runs if "pass_rate" in r]
        summary["ucs"][uc] = {
            "runs": runs,
            "pass_rate": _spread([r["pass_rate"] for r in ok]),
            "avg_tokens": _spread([r["avg_tokens"] for r in ok]),
            "avg_cost_usd": _spread([r["avg_cost_usd"] for r in ok]),
            "avg_latency_s": _spread([r["avg_latency_s"] for r in ok]),
        }
    path = OUT_DIR / f"live_repeat-{stamp}.json"
    path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Đã ghi {path}")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Chạy live nhiều lần để đo dao động")
    parser.add_argument("--uc", nargs="+", choices=LIVE_UCS, default=DEFAULT_UCS)
    parser.add_argument("--repeat", type=int, default=3)
    args = parser.parse_args(argv)
    run(args.uc, max(1, args.repeat))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
