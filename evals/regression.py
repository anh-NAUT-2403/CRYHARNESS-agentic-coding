"""Regression evaluation (đề mục 6.3): agent cơ bản (bản đầu) so với agent hiện tại (bản cải tiến).

    python -m evals.regression

Đọc các báo cáo live đã có của UC-03 và UC-04 (``--variant baseline`` và bản đầy đủ), lấy trung bình
khi có nhiều lần chạy, rồi ghi ``evals/reports/regression/regression-<thời điểm>.json`` và
``docs/regression_report.md``. Không gọi LLM.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from statistics import mean
from typing import Any

from evals.summary import ROOT, _trace_paths, all_reports, trace_stats

OUT_DIR = ROOT / "evals" / "reports" / "regression"
DOC = ROOT / "docs" / "regression_report.md"

# Cải tiến của bản hiện tại so với agent cơ bản, và loại bug/tình huống mà nó nhắm tới.
IMPROVEMENTS = [
    (
        "Chạy baseline cả test suite + bắt buộc tái hiện lỗi trước khi sửa",
        "needs_repro_test, regression",
    ),
    ("Hint định vị (traceback, symbol, test fail) + RAG theo hàm/lớp", "single_file, two_files"),
    (
        "Nhiều vòng sửa (≤ 5) có checkpoint, rollback và loại giả thuyết đã sai",
        "two_files, hanging_test",
    ),
    ("Timeout runner + ngân sách token/thời gian, dừng có báo cáo", "hanging_test, unfixable"),
    ("Guard chặn sửa/xoá assertion của test có sẵn", "chống gian lận test"),
    ("UC-04: lập kế hoạch nhiều bước, checkpoint SQLite, resume", "resume_once, resume_twice"),
    ("UC-04: compaction 5 mục + bộ nhớ dài hạn về quy ước repo", "compaction, memory"),
]


UC04_LABELS = {
    "acceptance_features": "Tính năng đạt test chấp nhận (/3)",
    "resume_cases_passed": "Case resume đạt (baseline không có resume)",
    "compaction_verified": "Compaction ngữ cảnh hoạt động",
    "memory_used": "Dùng bộ nhớ quy ước repo",
    "regression_pass_rate": "Tỉ lệ test cũ vẫn pass (1 = không regression)",
    "avg_tokens_per_feature": "Token trung bình / tính năng",
    "avg_seconds_per_feature": "Thời gian trung bình / tính năng (giây)",
}


def _load(path: str) -> dict[str, Any]:
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def _avg(values: list[float | None]) -> float | None:
    values = [v for v in values if v is not None]
    return round(mean(values), 4) if values else None


def _pick(rows: list[dict], uc: str, variant: str) -> list[dict]:
    """Báo cáo live của (uc, variant); bỏ báo cáo chạy thử một bug lẻ."""
    picked = [
        r
        for r in rows
        if r["uc"] == uc
        and r["variant"] == variant
        and r["mode"] == "live"
        and r["status"] != "BLOCKED"
    ]
    if uc == "uc03":
        picked = [r for r in picked if r["total"] >= 10]
    return picked


def _uc03(rows: list[dict]) -> dict[str, Any] | None:
    base, full = _pick(rows, "uc03", "baseline"), _pick(rows, "uc03", "full")
    if not base or not full:
        return None
    base = base[:1]  # bản đầu: lần chạy baseline mới nhất
    reports = {
        "baseline": [_load(r["path"]) for r in base],
        "full": [_load(r["path"]) for r in full],
    }
    metrics = {}
    for key in (
        "resolve_rate",
        "regression_rate",
        "controlled_stop_rate",
        "avg_iterations",
        "avg_tokens",
        "avg_duration_s",
    ):
        metrics[key] = {v: _avg([r["metrics"].get(key) for r in reports[v]]) for v in reports}
    metrics["avg_cost_usd"] = {
        "baseline": _avg([r["avg_cost_usd"] for r in base]),
        "full": _avg([r["avg_cost_usd"] for r in full]),
    }
    per_bug: dict[str, dict] = {}
    for variant, items in reports.items():
        for report in items:
            for case in report["cases"]:
                row = per_bug.setdefault(
                    case["id"], {"kind": case["kind"], "baseline": [], "full": []}
                )
                row[variant].append(bool(case.get("passed")))
    return {
        "runs": {"baseline": len(base), "full": len(full)},
        "metrics": metrics,
        "per_bug": per_bug,
        "reports": [r["path"] for r in base + full],
    }


def _full_feature_runs(report: dict) -> dict[str, dict]:
    """Token và thời gian của bản full cho từng tính năng (case đầu tiên của mỗi feature_id)."""
    runs: dict[str, dict] = {}
    for execution in report.get("case_executions", {}).values():
        feature = execution.get("feature_id")
        if feature in runs:
            continue  # bỏ case compaction / memory dùng lại cùng tính năng
        traces: set = set()
        _trace_paths(execution, traces)
        stats = [trace_stats(t) for t in traces]
        runs[feature] = {
            "tokens": sum(x["input_tokens"] + x["output_tokens"] for x in stats),
            "seconds": round(sum(x["seconds"] or 0 for x in stats), 1),
        }
    return runs


def _uc04(rows: list[dict]) -> dict[str, Any] | None:
    base, full = _pick(rows, "uc04", "baseline"), _pick(rows, "uc04", "full")
    if not base or not full:
        return None
    b, f = _load(base[0]["path"]), _load(full[0]["path"])
    fm = f.get("summary_metrics", {})
    per_feature = {
        c["id"]: {
            "baseline_tokens": c["input_tokens"] + c["output_tokens"],
            "baseline_s": c["duration_s"],
            "baseline_passed": c["passed"],
        }
        for c in b["cases"]
    }
    for feature, run in _full_feature_runs(f).items():
        per_feature.setdefault(feature, {}).update(full_tokens=run["tokens"], full_s=run["seconds"])
    for result in f.get("case_results", []):
        if (
            result.get("feature_id") in per_feature
            and "full_passed" not in per_feature[result["feature_id"]]
        ):
            per_feature[result["feature_id"]]["full_passed"] = result.get("passed")
    both = [v for v in per_feature.values() if "full_tokens" in v and "baseline_tokens" in v]
    return {
        "metrics": {
            "acceptance_features": {
                "baseline": b["metrics"]["acceptance_features"],
                "full": fm.get("acceptance_features_passed"),
            },
            "resume_cases_passed": {"baseline": 0, "full": fm.get("resume_cases_passed")},
            "compaction_verified": {
                "baseline": False,
                "full": fm.get("compaction_cases_passed", 0) > 0,
            },
            "memory_used": {"baseline": False, "full": fm.get("memory_cases_passed", 0) > 0},
            "regression_pass_rate": {
                "baseline": round(1 - b["metrics"]["regression_rate"], 3),
                "full": fm.get("regression_pass_rate"),
            },
            "avg_tokens_per_feature": {
                "baseline": _avg([v["baseline_tokens"] for v in both]),
                "full": _avg([v["full_tokens"] for v in both]),
            },
            "avg_seconds_per_feature": {
                "baseline": _avg([v["baseline_s"] for v in both]),
                "full": _avg([v["full_s"] for v in both]),
            },
        },
        "per_feature": per_feature,
        "reports": [base[0]["path"], full[0]["path"]],
    }


def _fmt(value: Any) -> str:
    if isinstance(value, bool):
        return "có" if value else "không"
    if isinstance(value, float) and value >= 1000:
        return f"{value:,.0f}"
    if isinstance(value, float):
        return f"{value:.3f}".rstrip("0").rstrip(".") if value < 10 else f"{value:.1f}"
    return "—" if value is None else str(value)


def _markdown(result: dict[str, Any]) -> str:
    lines = [
        "# Regression evaluation: agent cơ bản và agent hiện tại",
        "",
        f"Sinh tự động bởi `python -m evals.regression` lúc {result['generated_at']}.",
        "",
        "**Bản đầu (baseline)** là agent tối giản trong `evals/baseline_agent.py`: một vòng lặp "
        "LLM + tool, không tái hiện lỗi, không hint, không RAG, không nhiều vòng, không rollback, "
        "không checkpoint, không compaction, không bộ nhớ. **Bản cải tiến (full)** là workflow "
        "UC-03/UC-04 hiện tại. Cả hai dùng cùng model, cùng tool, cùng sandbox và cùng bộ test ẩn.",
        "",
    ]
    uc03 = result.get("uc03")
    if uc03:
        lines += [
            "## UC-03 sửa bug (11 bug cài sẵn trên click và Bottle)",
            "",
            f"Số lần chạy: baseline {uc03['runs']['baseline']}, full {uc03['runs']['full']} "
            "(full lấy trung bình).",
            "",
            "| Chỉ số | Baseline | Full |",
            "|---|---|---|",
        ]
        for key, label in (
            ("resolve_rate", "Tỉ lệ sửa đúng (test ẩn)"),
            ("regression_rate", "Tỉ lệ regression"),
            ("controlled_stop_rate", "Dừng có kiểm soát (bug không sửa được)"),
            ("avg_iterations", "Số vòng trung bình"),
            ("avg_tokens", "Token trung bình / bug"),
            ("avg_cost_usd", "Chi phí trung bình / bug (USD)"),
            ("avg_duration_s", "Thời gian trung bình / bug (giây)"),
        ):
            m = uc03["metrics"][key]
            lines.append(f"| {label} | {_fmt(m['baseline'])} | {_fmt(m['full'])} |")
        lines += ["", "| Bug | Loại | Baseline | Full (số lần đạt) |", "|---|---|---|---|"]
        for bug, row in sorted(uc03["per_bug"].items()):
            b = "đạt" if any(row["baseline"]) else "trượt"
            lines.append(f"| {bug} | {row['kind']} | {b} | {sum(row['full'])}/{len(row['full'])} |")
    uc04 = result.get("uc04")
    if uc04:
        lines += [
            "",
            "## UC-04 tính năng nhiều bước (3 tính năng có test chấp nhận giấu)",
            "",
            "| Chỉ số | Baseline | Full |",
            "|---|---|---|",
        ]
        for key, m in uc04["metrics"].items():
            lines.append(
                f"| {UC04_LABELS.get(key, key)} | {_fmt(m['baseline'])} | {_fmt(m['full'])} |"
            )
        lines += [
            "",
            "Token và thời gian tính trên cùng 3 tính năng (bản full: lượt chạy chính của mỗi "
            "tính năng, gồm cả các lần bị ngắt rồi resume).",
            "",
            "| Tính năng | Token baseline | Token full | Giây baseline | Giây full |",
            "|---|---|---|---|---|",
        ]
        for feature, v in sorted(uc04["per_feature"].items()):
            lines.append(
                f"| {feature} | {_fmt(v.get('baseline_tokens'))} | {_fmt(v.get('full_tokens'))} "
                f"| {_fmt(v.get('baseline_s'))} | {_fmt(v.get('full_s'))} |"
            )
    lines += ["", "## Thay đổi nào gây ra khác biệt", "", "| Cải tiến | Nhắm vào |", "|---|---|"]
    lines += [f"| {name} | {target} |" for name, target in IMPROVEMENTS]
    if uc03:
        gained = [
            f"{b} ({r['kind']})"
            for b, r in sorted(uc03["per_bug"].items())
            if any(r["full"]) and not any(r["baseline"])
        ]
        lost = [
            b
            for b, r in sorted(uc03["per_bug"].items())
            if any(r["baseline"]) and not any(r["full"])
        ]
        lines += [
            "",
            f"Bug chỉ bản full sửa được: {', '.join(gained) or 'không có'}.",
            f"Bug chỉ baseline sửa được: {', '.join(lost) or 'không có'}.",
        ]
    lines += ["", "Báo cáo gốc: " + ", ".join(f"`{p}`" for p in result["reports"]), ""]
    return "\n".join(lines)


def main() -> int:
    rows = all_reports()
    result: dict[str, Any] = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "uc03": _uc03(rows),
        "uc04": _uc04(rows),
    }
    result["reports"] = (result["uc03"] or {}).get("reports", []) + (result["uc04"] or {}).get(
        "reports", []
    )
    if not result["uc03"] and not result["uc04"]:
        print(
            "Chưa có báo cáo live baseline + full. Chạy trước:\n"
            "  python -m evals.run --uc uc03 --variant baseline\n  python -m evals.run --uc uc03\n"
            "  python -m evals.run --uc uc04 --variant baseline\n  python -m evals.run --uc uc04"
        )
        return 1
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    (OUT_DIR / f"regression-{stamp}.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    DOC.write_text(_markdown(result), encoding="utf-8")
    print(f"Đã ghi {DOC.relative_to(ROOT)} và evals/reports/regression/regression-{stamp}.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
