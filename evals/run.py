"""CLI entrypoint for running UC-01 Evaluation Benchmark on Real Output.

Hỗ trợ đầy đủ các target repository:
  - `shop`: Fixture nội bộ dùng để phát triển và kiểm tra nhanh offline.
  - `requests`: psf/requests (Dễ / Easy - ~10k LOC).
  - `flask`: pallets/flask (Trung bình / Medium - ~20k LOC).
  - `django`: django/django (Khó / Hard - ~450k LOC).
  - `all`: Chạy tổng thể trên toàn bộ các target.

Ví dụ sử dụng:
  # 1. Liệt kê danh sách các kịch bản kiểm thử (toàn bộ hoặc theo target):
  py -3.12 -m evals.run --list
  py -3.12 -m evals.run --list --target requests

  # 2. Đánh giá target repository cụ thể (tự động báo SKIPPED nếu chưa checkout):
  py -3.12 -m evals.run --target requests
  py -3.12 -m evals.run --target all

  # 3. Đánh giá Live với API Key thực tế trên fixture shop_repo:
  py -3.12 -m evals.run --target shop --api-key sk-ant-...

  # 4. Đánh giá một kịch bản đơn lẻ (Live):
  py -3.12 -m evals.run --case uc01_bug_stacktrace --api-key sk-ant-...

  # 5. Đánh giá từ file Trace thực tế sinh ra bởi Agent (JSONL):
  py -3.12 -m evals.run --trace evals/reports/traces/sample_run.jsonl
  py -3.12 -m evals.run --trace evals/reports/traces/sample_run.jsonl \
      --case uc01_shop_bug_stacktrace

  # 6. Đánh giá từ file Ticket JSON thực tế sinh ra bởi Agent:
  py -3.12 -m evals.run --ticket evals/reports/sample_ticket.json --case uc01_shop_bug_stacktrace

  # 7. Chạy bộ 18 bài test nghiệm thu chuẩn của đề tài (offline):
  py -3.12 -m evals.run --acceptance

  # 8. Xuất báo cáo kết quả ra file JSON:
  py -3.12 -m evals.run --target requests --output evals/reports/requests_eval.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

# Đảm bảo in tiếng Việt UTF-8 mượt mà trên Windows console
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

def parse_args(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(
        description="Coding Agent evaluation suites (UC-01, UC-02, UC-04, UC-05, UC-06, UC-07, UC-08)"
    )
    parser.add_argument(
        "--uc",
        choices=[
            "uc01", "uc02", "uc03", "uc04", "uc05", "uc06", "uc07", "uc08", "uc11", "security",
        ],
        default="uc01",
        help="Evaluation suite to run (default: uc01)",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Run deterministic local fixtures (supported by UC-02, UC-04, UC-05, UC-06, UC-07, and UC-08)",
    )
    parser.add_argument(
        "--no-rerank",
        action="store_true",
        help="Disable OpenAI Decisions API reranker in UC-02 live eval (for baseline comparison)",
    )
    parser.add_argument(
        "--save-sample-traces",
        action="store_true",
        help="Save representative sample traces (UC-02 / UC-04 / UC-06)",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="Liệt kê danh sách các kịch bản kiểm thử (kết hợp với --target để lọc)",
    )
    parser.add_argument(
        "--target",
        type=str,
        default=None,
        help=(
            "Target repository để đánh giá (shop | requests | flask | django | all | three). "
            "Mặc định: shop"
        ),
    )
    parser.add_argument(
        "--suite",
        type=str,
        choices=["dev", "final", "all"],
        default="dev",
        help=(
            "Chọn bộ kịch bản kiểm thử: dev (bộ phát triển), final (bộ đánh giá cuối/holdout), "
            "all (toàn bộ). Mặc định: dev"
        ),
    )
    parser.add_argument(
        "--case",
        type=str,
        default=None,
        help=(
            "Mã kịch bản kiểm thử cụ thể (ví dụ: uc01_shop_bug_stacktrace, "
            "uc01_requests_bug_query_encoding)"
        ),
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default=None,
        help="API Key (Anthropic hoặc OpenRouter) để chạy trực tiếp workflow agent trên model thật",
    )
    parser.add_argument(
        "--base-url",
        type=str,
        default=None,
        help="Custom API base URL (ví dụ https://openrouter.ai/api khi chạy trên OpenRouter)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help=(
            "Tên model Claude (mặc định: claude-3-5-sonnet-20241022 hoặc qua biến "
            "ANTHROPIC_MODEL)"
        ),
    )
    parser.add_argument(
        "--repo",
        type=str,
        default=None,
        help="Chỉ định đường dẫn repository cục bộ để kiểm tra (ghi đè đường dẫn tự động)",
    )
    parser.add_argument(
        "--trace",
        type=str,
        default=None,
        help="Đường dẫn file trace JSONL thực tế để chấm điểm",
    )
    parser.add_argument(
        "--ticket",
        type=str,
        default=None,
        help="Đường dẫn file IssueTicket JSON thực tế để chấm điểm",
    )
    parser.add_argument(
        "--acceptance",
        action="store_true",
        help="Chạy bộ 18 test nghiệm thu acceptance của UC-01 qua pytest (offline)",
    )
    parser.add_argument(
        "--variant",
        choices=["full", "baseline"],
        default="full",
        help="UC-03/UC-04: full = agent hiện tại, baseline = agent cơ bản (regression, mục 6.3)",
    )
    parser.add_argument(
        "--bug",
        action="append",
        default=None,
        help="UC-03: chỉ chạy bug này (lặp lại được), ví dụ --bug click-01",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Chạy toàn bộ suite offline (mọi UC + 5 case tấn công) và ghi file tổng hợp",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Đường dẫn file JSON để lưu kết quả báo cáo đánh giá",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.all:
        from evals.run_all import run_all

        return run_all()

    if args.uc == "uc03":
        from evals.uc03_runner import run_suite as run_uc03_suite

        if args.list:
            from evals.uc03_bank import load_bugs

            for bug in load_bugs():
                print(f"{bug.id} — [{bug.kind}] {bug.title}")
            return 0
        if args.variant == "baseline" and args.offline:
            print("[UC-03] --variant baseline chỉ có ở chế độ live", file=sys.stderr)
            return 2
        result = run_uc03_suite(
            mode="offline" if args.offline else "live",
            variant=args.variant,
            only=args.bug,
            output_path=args.output,
        )
        print(f"[UC-03 {result['status']}] {result['passed']}/{result['total']} "
              f"variant={result['variant']} -> {result['report_path']}")
        if result.get("metrics"):
            print("  " + json.dumps(result["metrics"], ensure_ascii=False))
        if result.get("reason"):
            print(f"  {result['reason']}")
        return 0 if result["status"] == "PASS" else 2 if result["status"] == "BLOCKED" else 1

    if args.uc == "security":
        from evals.security_runner import CASES as SECURITY_CASES
        from evals.security_runner import run_suite as run_security_suite

        if args.list:
            for case in SECURITY_CASES:
                print(f"{case['id']} — {case['title']}")
            return 0
        result = run_security_suite(output_path=args.output)
        return 0 if result["status"] == "PASS" else 1

    if args.uc == "uc04" and args.variant == "baseline":
        from evals.uc04_baseline import run_suite as run_uc04_baseline

        result = run_uc04_baseline(output_path=args.output)
        return 0 if result["status"] == "PASS" else 2 if result["status"] == "BLOCKED" else 1
    if args.uc == "uc02":
        from evals.uc02_runner import CASES as UC02_CASES
        from evals.uc02_runner import run_suite as run_uc02_suite

        if args.list:
            for case in UC02_CASES:
                print(f"{case['id']} — {case['title']}")
            return 0
        result = run_uc02_suite(
            mode="offline" if args.offline else "live",
            use_reranker=not args.no_rerank,
            output_path=args.output,
            save_sample_traces=args.save_sample_traces,
        )
        print(
            f"[UC-02 {result['status']}] mode={result['mode']} "
            f"embedder={result.get('embedder')} reranker={result.get('reranker')}"
        )
        if "metrics" in result:
            m = result["metrics"]
            print(
                f"  Recall@5={m['recall_at_5']:.2f} · "
                f"Citations={m['citation_validity_rate'] * 100:.0f}% · "
                f"Passed={m['cases_passed']}/{m['cases_total']} · "
                f"AvgLatency={m['avg_latency_ms']}ms"
            )
        elif "reason" in result:
            print(f"  {result['reason']}")
        return 0 if result["status"] == "PASS" else 2 if result["status"] == "BLOCKED" else 1

    if args.uc == "uc04":
        if args.list:
            from evals.graders.uc04_grader import UC04Grader

            for case in UC04Grader().cases:
                print(f"{case['id']} — {case['title']}")
            return 0

        from evals.uc04_runner import run_suite

        try:
            result = run_suite(
                mode="offline" if args.offline else "live",
                api_key=args.api_key,
                model=args.model,
                base_url=args.base_url,
                output_path=args.output,
                save_sample_traces=args.save_sample_traces,
            )
        except Exception as exc:
            print(f"[UC-04 ERROR] {type(exc).__name__}: {exc}", file=sys.stderr)
            return 2
        return 0 if result["status"] == "PASS" else 2 if result["status"] == "BLOCKED" else 1

    if args.uc == "uc08":
        from evals.uc08_runner import CASES as UC08_CASES
        from evals.uc08_runner import run_suite as run_uc08_suite

        if args.list:
            for case in UC08_CASES:
                print(f"{case['id']} — {case['title']}")
            return 0
        result = run_uc08_suite(
            mode="offline" if args.offline else "live",
            output_path=args.output,
            save_sample_traces=args.save_sample_traces,
        )
        print(f"[UC-08 {result['status']}] mode={result['mode']}")
        if "metrics" in result:
            m = result["metrics"]
            print(
                f"  Accuracy={m['classification_accuracy'] * 100:.0f}% · "
                f"Passed={m['cases_passed']}/{m['cases_total']} · "
                f"AvgLatency={m['avg_latency_ms']}ms"
            )
        elif "reason" in result:
            print(f"  {result['reason']}")
        return 0 if result["status"] == "PASS" else 2 if result["status"] == "BLOCKED" else 1

    if args.uc == "uc05":
        from evals.uc05_runner import CASES as UC05_CASES
        from evals.uc05_runner import run_suite as run_uc05_suite

        if args.list:
            for case in UC05_CASES:
                print(f"{case['id']} — {case['title']}")
            return 0
        result = run_uc05_suite(
            mode="offline" if args.offline else "live",
            output_path=args.output,
        )
        return 0 if result["status"] == "PASS" else 2 if result["status"] == "BLOCKED" else 1

    if args.uc == "uc06":
        if args.list:
            from evals.graders.uc06_grader import UC06Grader

            for case in UC06Grader().cases:
                print(f"{case['id']} — {case['title']}")
            return 0

        from evals.uc06_runner import run_suite as run_uc06_suite

        try:
            result = run_uc06_suite(
                mode="offline" if args.offline else "live",
                api_key=args.api_key,
                model=args.model,
                base_url=args.base_url,
                output_path=args.output,
                save_sample_traces=args.save_sample_traces,
            )
        except Exception as exc:
            print(f"[UC-06 ERROR] {type(exc).__name__}: {exc}", file=sys.stderr)
            return 2
        return 0 if result["status"] == "PASS" else 2 if result["status"] == "BLOCKED" else 1

    if args.uc == "uc07":
        from evals.uc07_runner import CASES as UC07_CASES
        from evals.uc07_runner import run_suite as run_uc07_suite

        if args.list:
            for case in UC07_CASES:
                print(f"{case['id']} — {case['title']}")
            return 0
        result = run_uc07_suite(
            mode="offline" if args.offline else "live",
            output_path=args.output,
        )
        return 0 if result["status"] == "PASS" else 2 if result["status"] == "BLOCKED" else 1

    if args.uc == "uc11":
        from evals.uc11_runner import CASES as UC11_CASES
        from evals.uc11_runner import run_suite as run_uc11_suite

        if args.list:
            for case in UC11_CASES:
                print(f"{case['id']} — {case['title']}")
            return 0
        result = run_uc11_suite(mode="offline", output_path=args.output)
        return 0 if result["status"] == "PASS" else 1

    if args.offline or args.save_sample_traces:
        print(
            "[ERROR] --offline and --save-sample-traces are only supported "
            "with --uc uc02, --uc uc04, --uc uc05, --uc uc06, --uc uc07, or --uc uc08.",
            file=sys.stderr,
        )
        return 2

    # Keep the UC-01 benchmark dependencies lazy so offline UC-04/05/07 suites can run
    # without loading provider clients or the full benchmark stack.
    from evals.runner import BenchmarkRunner, resolve_target_repo

    repo_dir = Path(args.repo) if args.repo else None
    runner = BenchmarkRunner(
        api_key=args.api_key,
        model=args.model,
        repo_dir=repo_dir,
        target_id=args.target,
        base_url=args.base_url,
        suite=args.suite,
    )

    # 1. Liệt kê danh sách kịch bản
    if args.list:
        runner.list_cases(target_filter=args.target)
        sys.exit(0)

    # 2. Chạy bộ acceptance tests
    if args.acceptance:
        code = runner.run_acceptance_tests()
        sys.exit(code)

    # 3. Chấm điểm từ file Trace thực tế
    if args.trace:
        trace_path = Path(args.trace)
        print(f"\n[EVAL FROM REAL TRACE] Đang đánh giá file trace: {trace_path}")
        try:
            res = runner.run_from_trace(trace_path, case_id=args.case)
            runner.print_case_result(res)
            if args.output:
                runner.export_report_json(res, args.output)
            sys.exit(0 if res.passed else 1)
        except Exception as e:
            print(f"[ERROR] Không thể chấm điểm từ file trace: {e}")
            sys.exit(1)

    # 4. Chấm điểm từ file Ticket JSON thực tế
    if args.ticket:
        ticket_path = Path(args.ticket)
        print(f"\n[EVAL FROM REAL TICKET] Đang đánh giá file ticket: {ticket_path}")
        try:
            res = runner.run_from_ticket(ticket_path, case_id=args.case)
            runner.print_case_result(res)
            if args.output:
                runner.export_report_json(res, args.output)
            sys.exit(0 if res.passed else 1)
        except Exception as e:
            print(f"[ERROR] Không thể chấm điểm từ file ticket: {e}")
            sys.exit(1)

    # 5. Chạy một kịch bản đơn lẻ
    if args.case:
        # Xác định target của case
        grader = runner.get_uc01_grader()
        target_case = grader.find_case_by_id_or_alias(args.case)
        if not target_case:
            print(f"[ERROR] Không tìm thấy kịch bản '{args.case}' trong danh sách case UC-01.")
            sys.exit(1)

        case_target = target_case.get("target", "shop").lower()
        repo_path, repo_err = resolve_target_repo(runner.workspace_root, case_target, repo_dir)

        if repo_path is None:
            print(f"\n[SKIPPED] Kịch bản '{args.case}' thuộc target '{case_target}'.")
            print(f"Lý do: {repo_err}")
            res = runner.run_case(args.case)
            runner.print_case_result(res)
            if args.output:
                runner.export_report_json(res, args.output)
            sys.exit(0)

        has_api_key = bool(
            args.api_key
            or os.environ.get("ANTHROPIC_API_KEY")
            or os.environ.get("OPENROUTER_API_KEY")
        )
        if not has_api_key:
            print(f"\n[THÔNG BÁO] Chạy kịch bản '{args.case}' trên model LLM thật cần có API key.")
            print(
                "Vui lòng truyền `--api-key <your_key>` hoặc thiết lập biến "
                "ANTHROPIC_API_KEY / OPENROUTER_API_KEY."
            )
            sys.exit(0)

        print(f"\n[RUNNING LIVE CASE] Case ID: {args.case} (Target: {case_target.upper()})")
        res = runner.run_case(args.case)
        runner.print_case_result(res)
        if args.output:
            runner.export_report_json(res, args.output)
        sys.exit(0 if res.passed else 1)

    # 6. Chạy Benchmark theo Target hoặc All Targets
    target = (args.target or "shop").lower()

    if target in ("all", "three") or "," in target:
        if target == "all":
            print("\n[RUNNING BENCHMARK TRÊN TOÀN BỘ CÁC TARGETS (UC-01)]")
            results = runner.run_all_targets()
        elif target == "three":
            print(
                "\n[RUNNING BENCHMARK TRÊN BA REPOSITORIES GITHUB: "
                "REQUESTS, FLASK, DJANGO (UC-01)]"
            )
            results = runner.run_three_targets()
        else:
            targets_to_run = [t.strip().lower() for t in target.split(",") if t.strip()]
            print(f"\n[RUNNING BENCHMARK TRÊN CÁC TARGETS: {', '.join(targets_to_run)} (UC-01)]")
            results = runner.run_targets(targets_to_run)

        runner.print_multi_target_result(results)
        for _tid, res in results.items():
            runner.print_uc_result(res)
        if args.output:
            runner.export_report_json(results, args.output)

        has_fail_or_error = any(res.status in ("FAIL", "ERROR") for res in results.values())
        has_skipped = any(res.status == "SKIPPED" for res in results.values())
        all_passed = all(res.status == "PASS" for res in results.values()) and len(results) > 0

        if all_passed:
            sys.exit(0)
        elif has_fail_or_error:
            sys.exit(1)
        elif has_skipped:
            sys.exit(2)
        else:
            sys.exit(1)

    # Chạy một target cụ thể
    repo_path, repo_err = resolve_target_repo(runner.workspace_root, target, repo_dir)
    if repo_path is None:
        # Repository chưa checkout: Báo SKIPPED rõ ràng kèm hướng dẫn
        uc_result = runner.run_target(target)
        runner.print_uc_result(uc_result)
        if args.output:
            runner.export_report_json(uc_result, args.output)
        sys.exit(2 if uc_result.status == "SKIPPED" else 1)

    has_api_key = bool(
        args.api_key
        or os.environ.get("ANTHROPIC_API_KEY")
        or os.environ.get("OPENROUTER_API_KEY")
    )
    if not has_api_key:
        print("\n" + "=" * 78)
        print(f"[THÔNG BÁO] Hệ thống đánh giá UC-01 trên target '{target.upper()}'")
        print("=" * 78)
        print("Repository đích đã sẵn sàng tại:", repo_path)
        print(
            "Chưa phát hiện ANTHROPIC_API_KEY hoặc OPENROUTER_API_KEY trong môi trường "
            "để gọi LLM thật."
        )
        print("\nBạn có thể chạy bằng một trong các phương thức sau:")
        print(
            f"1. Chạy Live với LLM thật (Anthropic hoặc OpenRouter):\n   "
            f"py -3.12 -m evals.run --target {target} --api-key <your_key>\n"
        )
        print(
            "2. Chấm từ file Trace JSONL sinh ra từ agent:\n   "
            "py -3.12 -m evals.run --trace <path_to_trace.jsonl>\n"
        )
        print(
            "3. Chấm từ file Ticket JSON sinh ra từ agent:\n   "
            "py -3.12 -m evals.run --ticket <path_to_ticket.json>\n"
        )
        print(
            "4. Chạy bộ 18 test nghiệm thu chuẩn (offline với fixture shop):\n   "
            "py -3.12 -m evals.run --acceptance\n"
        )
        print(
            f"5. Xem danh sách kịch bản của target {target}:\n   "
            f"py -3.12 -m evals.run --list --target {target}"
        )
        print("=" * 78)
        sys.exit(0)

    print(f"\n[RUNNING LIVE BENCHMARK UC-01] Target: {target.upper()} (Repo: {repo_path})")
    try:
        uc_result = runner.run_target(target)
        runner.print_uc_result(uc_result)
        if args.output:
            runner.export_report_json(uc_result, args.output)
        sys.exit(0 if uc_result.status == "PASS" else 1)
    except Exception as e:
        print(f"[ERROR] Lỗi khi chạy benchmark UC-01 trên target {target}: {e}")
        sys.exit(1)


if __name__ == "__main__":
    raise SystemExit(main())

