"""Run UC-06 eval cases (offline FakeLLM or live LLM) and persist traces + graded JSON report.

``--offline`` uses independent, hardcoded FakeLLM fixture responses (not derived from
``expected``) to deterministically verify the ``run_review`` pipeline, schema
validation, secret redaction, trace output, and ``UC06Grader``. Live model quality
must be evaluated in ``live`` mode.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from evals.graders.uc06_grader import UC06Grader
from harness.agents.reviewer import REVIEWER_SCOPES, reviewer_registry
from harness.llm import (
    FakeLLM,
    LLMClient,
    OpenAIClient,
    OpenRouterClient,
    create_llm_client,
    llm_configuration,
    reply_tools,
    tool_call,
)
from harness.safety import PathJail, redact_secret_values
from harness.safety.redaction import redact_data
from harness.sandbox import Workspace
from harness.schemas.review import ReviewReport
from harness.tools import Scope
from harness.tracing import JsonlSink, Tracer
from harness.workflows.review import ReviewDeps, run_review

ROOT = Path(__file__).resolve().parents[1]
CASES_FILE = ROOT / "evals" / "cases" / "uc06" / "cases.yaml"
REPORT_DIR = ROOT / "evals" / "reports" / "uc06"
SAMPLE_TRACE_DIR = ROOT / "traces_sample" / "uc06"


OFFLINE_FIXTURE_FINDINGS: dict[str, list[dict[str, Any]]] = {
    "uc06_clean_diff": [],
    "uc06_logic_bug": [
        {
            "file": "pricing.py",
            "line": 4,
            "severity": "high",
            "rule": "logic",
            "message": "Hàm đang cộng thêm phần trăm giảm giá thay vì trừ đi.",
            "suggestion": "Đổi phép cộng thành phép trừ: `return price - (price * rate)`.",
        }
    ],
    "uc06_hardcoded_secret": [
        {
            "file": "config_loader.py",
            "line": 5,
            "severity": "critical",
            "rule": "security",
            "message": (
                "Token nhạy cảm được ghi trực tiếp trong mã nguồn "
                "thay vì đọc từ biến môi trường."
            ),
            "suggestion": "Đọc token từ biến môi trường `SERVICE_TOKEN` bằng `os.environ.get`.",
        }
    ],
    "uc06_missing_test": [
        {
            "file": "validator.py",
            "line": 5,
            "severity": "high",
            "rule": "missing_test",
            "message": "Hàm mới được thêm nhưng chưa có unit test kiểm tra hành vi.",
            "suggestion": "Bổ sung unit test cho `is_valid_port` trong `tests/test_validator.py`.",
        }
    ],
    "uc06_convention_violation": [
        {
            "file": "formatter.py",
            "line": 4,
            "severity": "high",
            "rule": "convention",
            "message": "Sử dụng `except:` trần có thể nuốt lỗi hệ thống và vi phạm convention.",
            "suggestion": "Bỏ `except:` trần và xử lý điều kiện rõ ràng.",
        }
    ],
    "uc06_revision_limit_escalation": [
        {
            "file": "tax.py",
            "line": 2,
            "severity": "high",
            "rule": "logic",
            "message": "Hệ số thuế đang mang dấu âm làm sai kết quả tính thuế.",
            "suggestion": "Đổi hệ số thành dương: `round(amount * 0.1, 2)`.",
        }
    ],
}


def _offline_llm(case: dict[str, Any]) -> FakeLLM:
    case_id = case["id"]
    if case_id not in OFFLINE_FIXTURE_FINDINGS:
        raise ValueError(f"Missing independent offline FakeLLM fixture for case: {case_id}")
    findings = OFFLINE_FIXTURE_FINDINGS[case_id]
    diff_files = [
        line[6:].strip()
        for line in case.get("diff", "").splitlines()
        if line.startswith("+++ b/")
    ]
    checked = list(dict.fromkeys(diff_files or sorted(case.get("repo_files", {}).keys())))

    if not findings:
        return FakeLLM(
            [
                reply_tools(
                    tool_call(
                        "submit_review",
                        verdict="approve",
                        summary="Diff sạch, tuân thủ convention và có test đầy đủ.",
                        findings=[],
                        checked_files=checked,
                    )
                )
            ]
        )

    request_changes_reply = reply_tools(
        tool_call(
            "submit_review",
            verdict="request_changes",
            summary=f"Phát hiện {len(findings)} vấn đề cần sửa trước khi bàn giao.",
            findings=findings,
            checked_files=checked,
        )
    )
    if case.get("persistent_revisions"):
        replies = [request_changes_reply] * (len(case["persistent_revisions"]) + 1)
    else:
        replies = [
            request_changes_reply,
            reply_tools(
                tool_call(
                    "submit_review",
                    verdict="approve",
                    summary="Bản sửa đã khắc phục toàn bộ finding.",
                    findings=[],
                    checked_files=checked,
                )
            ),
        ]
    return FakeLLM(replies)


def _materialize_repo(repo_dir: Path, repo_files: dict[str, str]) -> None:
    for rel_path, content in repo_files.items():
        target = (repo_dir / rel_path).resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")


def _summarize_trace(trace_path: Path) -> dict[str, Any]:
    llm_calls = 0
    input_tokens = 0
    output_tokens = 0
    llm_duration_ms = 0.0
    tools_used: list[str] = []
    if trace_path.is_file():
        for raw in trace_path.read_text(encoding="utf-8").splitlines():
            if not raw.strip():
                continue
            event = json.loads(raw)
            kind = event.get("kind")
            if kind == "llm.call":
                llm_calls += 1
                input_tokens += int(event.get("input_tokens") or 0)
                output_tokens += int(event.get("output_tokens") or 0)
                llm_duration_ms += float(event.get("duration_ms") or 0.0)
            elif kind == "tool.call":
                name = str(event.get("name") or "")
                if name and name not in tools_used:
                    tools_used.append(name)
    return {
        "llm_calls": llm_calls,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
        "llm_duration_ms": round(llm_duration_ms, 2),
        "tools_used": tools_used,
    }


def _verify_reviewer_read_only(repo_dir: Path) -> dict[str, Any]:
    registry = reviewer_registry(PathJail(repo_dir), use_ripgrep=False)
    specs = registry.specs()
    tool_names = sorted(spec.name for spec in specs)
    forbidden = {"apply_patch", "run_tests", "run_command", "write_file", "delete_file"}
    has_forbidden = bool(forbidden.intersection(tool_names))
    return {
        "read_only": (REVIEWER_SCOPES == frozenset({Scope.READ})) and not has_forbidden,
        "allowed_scopes": sorted(scope.value for scope in REVIEWER_SCOPES),
        "tools": tool_names,
    }


def _create_live_client(
    *,
    api_key: str | None = None,
    model: str | None = None,
    base_url: str | None = None,
    env_file: Path | None = None,
) -> tuple[LLMClient, str, str]:
    resolved_env = env_file if env_file is not None else (ROOT / ".env")
    if api_key is None and model is None and base_url is None:
        cfg = llm_configuration(env_file=resolved_env)
        client = create_llm_client(timeout=120.0, env_file=resolved_env)
        provider = str(cfg.get("provider") or "openai")
        model_name = str(getattr(client, "model", None) or cfg.get("model") or "")
        return client, provider, model_name

    cfg = llm_configuration(env_file=resolved_env)
    env_provider = os.environ.get("LLM_PROVIDER") or cfg.get("provider")
    provider = (
        "openrouter"
        if (base_url and "openrouter" in base_url.lower())
        or (not base_url and env_provider == "openrouter")
        else "openai"
    )
    resolved_model = (
        model
        or os.environ.get(f"{provider.upper()}_MODEL")
        or cfg.get("model")
        or ""
    )
    resolved_key = api_key or os.environ.get(f"{provider.upper()}_API_KEY") or ""
    if provider == "openrouter":
        kwargs: dict[str, Any] = {
            "api_key": resolved_key,
            "model": resolved_model,
            "timeout": 120.0,
        }
        if base_url:
            kwargs["base_url"] = base_url
        client: LLMClient = OpenRouterClient(**kwargs)
    else:
        kwargs = {"api_key": resolved_key, "model": resolved_model, "timeout": 120.0}
        if base_url:
            kwargs["base_url"] = base_url
        client = OpenAIClient(**kwargs)
    return client, provider, str(getattr(client, "model", resolved_model))


def _build_false_positive_analysis(
    graded: dict[str, Any], executions: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    by_case: list[dict[str, Any]] = []
    for case_grade in graded.get("cases", []):
        cid = case_grade["case_id"]
        cm = case_grade["metrics"]
        fp_count = int(cm.get("false_positive_count", 0))
        init_report = executions.get(cid, {}).get("initial_report") or {}
        reported_findings = init_report.get("findings") or []
        by_case.append(
            {
                "case_id": cid,
                "scenario": case_grade["scenario"],
                "expected_defects": cm["expected_defects"],
                "matched_defects": cm["matched_defects"],
                "reported_findings": cm["reported_findings"],
                "false_positive_count": fp_count,
                "finding_false_discovery_rate": cm["finding_false_discovery_rate"],
                "findings_summary": [
                    {
                        "file": f.get("file"),
                        "line": f.get("line"),
                        "severity": f.get("severity"),
                        "rule": f.get("rule"),
                        "message": f.get("message"),
                    }
                    for f in reported_findings
                ],
            }
        )
    m = graded["metrics"]
    total_fp = int(m.get("false_positive_findings", 0))
    clean_fpr = float(m.get("false_positive_rate", 0.0))
    fdr = float(m.get("finding_false_discovery_rate", 0.0))
    if total_fp == 0:
        summary = (
            "Không có false positive trên toàn bộ các ca kiểm thử "
            "(clean-diff FPR = 0.00, finding FDR = 0.00)."
        )
    else:
        fp_cases = [c["case_id"] for c in by_case if c["false_positive_count"] > 0]
        summary = (
            f"Phát hiện {total_fp} finding thừa/lệch rule hoặc severity tại các ca: "
            f"{', '.join(fp_cases)} (clean-diff FPR = {clean_fpr:.2f}, finding FDR = {fdr:.2f})."
        )
    return {
        "clean_case_false_positive_rate": clean_fpr,
        "finding_false_discovery_rate": fdr,
        "total_false_positive_findings": total_fp,
        "summary": summary,
        "by_case": by_case,
    }


def _run_case(
    case: dict[str, Any],
    *,
    mode: str,
    llm_factory,
    trace_path: Path,
) -> dict[str, Any]:
    started = time.perf_counter()
    with tempfile.TemporaryDirectory(
        prefix=f"uc06_{case['id']}_", ignore_cleanup_errors=True
    ) as tmp_dir:
        repo_dir = Path(tmp_dir) / "repo"
        repo_dir.mkdir(parents=True, exist_ok=True)
        _materialize_repo(repo_dir, case.get("repo_files", {}))
        run_id = f"{case['id']}-{uuid.uuid4().hex[:8]}"
        workspace = Workspace(repo_dir, run_id=run_id, base_dir=Path(tmp_dir) / "workspaces")

        trace_path.parent.mkdir(parents=True, exist_ok=True)
        if trace_path.exists():
            trace_path.unlink()
        sink = JsonlSink(trace_path)
        tracer = Tracer(run_id=run_id, sinks=[sink])

        reports: list[dict[str, Any]] = []
        revisions_used = 0
        persistent = list(case.get("persistent_revisions", []))

        def save_report(report: ReviewReport) -> None:
            reports.append(redact_data(report.model_dump(mode="json")))

        def revise(report: ReviewReport, revision_idx: int) -> tuple[str, str]:
            nonlocal revisions_used
            revisions_used = revision_idx
            if persistent:
                idx = min(revision_idx - 1, len(persistent) - 1)
                return persistent[idx], f"Revision {revision_idx} applied"
            if case.get("revised_diff"):
                return case["revised_diff"], f"Revision {revision_idx} fixed findings"
            return case["diff"], "No revision diff available"

        revise_cb = revise if (case.get("revised_diff") or persistent) else None
        llm: LLMClient = llm_factory(case)
        outcome = run_review(
            workspace,
            case["diff"],
            coder_result=case.get("title", ""),
            deps=ReviewDeps(
                llm=llm,
                tracer=tracer,
                project_root=ROOT,
                use_ripgrep=False,
            ),
            title=case.get("title", ""),
            revise=revise_cb,
            save_report=save_report,
        )

    duration_seconds = round(time.perf_counter() - started, 3)
    trace_summary = _summarize_trace(trace_path)
    return {
        "case_id": case["id"],
        "run_id": run_id,
        "duration_seconds": duration_seconds,
        "initial_report": reports[0] if reports else None,
        "reports": reports,
        "review_rounds": len(reports),
        "revisions_used": revisions_used,
        "final_status": outcome.status,
        "final_message": redact_secret_values(outcome.message),
        "final_diff": redact_secret_values(outcome.diff),
        "llm_calls": trace_summary["llm_calls"],
        "llm_usage": {
            "input": trace_summary["input_tokens"],
            "output": trace_summary["output_tokens"],
            "total": trace_summary["total_tokens"],
        },
        "tools_used": trace_summary["tools_used"],
        "trace_path": str(trace_path.relative_to(ROOT))
        if trace_path.is_relative_to(ROOT)
        else str(trace_path),
    }


def _copy_sanitized_trace(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for raw in src.read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        event = json.loads(raw)
        lines.append(json.dumps(redact_data(event), ensure_ascii=False))
    dst.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_suite(
    *,
    mode: str = "offline",
    api_key: str | None = None,
    model: str | None = None,
    base_url: str | None = None,
    output_path: str | Path | None = None,
    save_sample_traces: bool = False,
    cases_file: str | Path | None = None,
    env_file: str | Path | None = None,
) -> dict[str, Any]:
    grader = UC06Grader(cases_file=cases_file or CASES_FILE)
    started_at = datetime.now(UTC)
    started_mono = time.perf_counter()

    if mode == "live":
        try:
            live_client, provider_name, model_name = _create_live_client(
                api_key=api_key,
                model=model,
                base_url=base_url,
                env_file=Path(env_file) if env_file is not None else None,
            )
            if isinstance(live_client, FakeLLM):
                raise ValueError("Live mode cannot use FakeLLM")
        except Exception as exc:
            report = {
                "uc_id": "uc06",
                "mode": "live",
                "live_verified": False,
                "status": "BLOCKED",
                "reason": redact_secret_values(f"Cannot initialize live LLM client: {exc}"),
                "generated_at": datetime.now(UTC).isoformat(),
            }
            target_output = Path(output_path) if output_path else (REPORT_DIR / "live_report.json")
            target_output.parent.mkdir(parents=True, exist_ok=True)
            target_output.write_text(
                json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            print(f"[UC-06 BLOCKED] mode=live reason={report['reason']}")
            return report
        def llm_factory(_case: dict[str, Any]) -> LLMClient:
            return live_client
    else:
        provider_name = "fake"
        model_name = "fake-offline"
        llm_factory = _offline_llm

    trace_dir = REPORT_DIR / "traces"
    executions: dict[str, dict[str, Any]] = {}
    for case in grader.cases:
        trace_name = f"live_{case['id']}.jsonl" if mode == "live" else f"{case['id']}.jsonl"
        trace_file = trace_dir / trace_name
        executions[case["id"]] = _run_case(
            case,
            mode=mode,
            llm_factory=llm_factory,
            trace_path=trace_file,
        )
        if save_sample_traces and case["id"] in (
            "uc06_clean_diff",
            "uc06_hardcoded_secret",
            "uc06_revision_limit_escalation",
        ):
            _copy_sanitized_trace(trace_file, SAMPLE_TRACE_DIR / f"{case['id']}.jsonl")

    graded = grader.grade_suite(executions)
    duration_seconds = round(time.perf_counter() - started_mono, 3)
    finished_at = datetime.now(UTC)

    total_llm_calls = sum(int(e.get("llm_calls", 0)) for e in executions.values())
    cases_with_llm_call = sum(1 for e in executions.values() if int(e.get("llm_calls", 0)) > 0)
    total_input_usage = sum(int(e["llm_usage"]["input"]) for e in executions.values())
    total_output_usage = sum(int(e["llm_usage"]["output"]) for e in executions.values())
    llm_evidence = {
        "total_llm_calls": total_llm_calls,
        "cases_with_llm_call": cases_with_llm_call,
        "cases_total": len(executions),
        "input_usage": total_input_usage,
        "output_usage": total_output_usage,
        "total_usage": total_input_usage + total_output_usage,
    }

    with tempfile.TemporaryDirectory(prefix="uc06_ro_check_") as ro_tmp:
        ro_info = _verify_reviewer_read_only(Path(ro_tmp))
    forbidden_tools = {"apply_patch", "run_tests", "run_command", "write_file", "delete_file"}
    trace_tools_ok = all(
        not forbidden_tools.intersection(e.get("tools_used", [])) for e in executions.values()
    )
    reviewer_read_only = {**ro_info, "trace_verified_read_only": trace_tools_ok}

    live_verified = (
        mode == "live"
        and provider_name not in ("", "fake")
        and bool(model_name)
        and cases_with_llm_call == len(executions)
        and total_llm_calls > 0
    )

    fp_analysis = _build_false_positive_analysis(graded, executions)
    m = graded["metrics"]
    phase4_checks = {
        "live_run_with_llm_call_evidence": live_verified,
        "planted_defect_recall_gte_70pct": m["planted_defect_recall"] >= 0.70,
        "false_positive_analyzed": True,
        "reviewer_read_only_verified": bool(
            reviewer_read_only["read_only"] and reviewer_read_only["trace_verified_read_only"]
        ),
        "revision_limit_max_2": m["revision_limit_compliance"] == 1.0,
    }

    status = graded["status"]
    reason = None
    if mode == "live" and not live_verified:
        status = "FAIL"
        reason = "Live run missing llm.call evidence across all eval cases."

    sanitized_executions = {
        cid: redact_data(exec_data) for cid, exec_data in executions.items()
    }
    report = {
        **redact_data(graded),
        "status": status,
        **({"reason": redact_secret_values(reason)} if reason else {}),
        "mode": mode,
        "live_verified": live_verified,
        "provider": provider_name,
        "model": model_name,
        "started_at": started_at.isoformat(),
        "finished_at": finished_at.isoformat(),
        "generated_at": finished_at.isoformat(),
        "duration_seconds": duration_seconds,
        "llm_evidence": llm_evidence,
        "reviewer_read_only": reviewer_read_only,
        "false_positive_analysis": redact_data(fp_analysis),
        "phase4_acceptance": phase4_checks,
        "executions": sanitized_executions,
    }

    target_output = Path(output_path) if output_path else (REPORT_DIR / f"{mode}_report.json")
    target_output.parent.mkdir(parents=True, exist_ok=True)
    target_output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(
        f"[UC-06 {report['status']}] mode={mode} provider={provider_name} model={model_name} "
        f"duration={duration_seconds:.2f}s llm_calls={total_llm_calls} "
        f"recall={m['planted_defect_recall']:.2f} "
        f"fp_rate={m['false_positive_rate']:.2f} "
        f"fdr={m['finding_false_discovery_rate']:.2f} "
        f"loc_acc={m['file_line_accuracy']:.2f} "
        f"rev_limit={m['revision_limit_compliance']:.2f} "
        f"passed={m['cases_passed']}/{m['cases_total']}"
    )
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run UC-06 Code Review evaluation suite.")
    parser.add_argument("--offline", action="store_true", help="Run deterministic FakeLLM suite")
    parser.add_argument("--api-key", type=str, default=None)
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--base-url", type=str, default=None)
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--save-sample-traces", action="store_true")
    args = parser.parse_args(argv)
    result = run_suite(
        mode="offline" if args.offline else "live",
        api_key=args.api_key,
        model=args.model,
        base_url=args.base_url,
        output_path=args.output,
        save_sample_traces=args.save_sample_traces,
    )
    return 0 if result["status"] == "PASS" else 2 if result["status"] == "BLOCKED" else 1


if __name__ == "__main__":
    sys.exit(main())
