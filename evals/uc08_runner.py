"""UC-08 Evaluation Runner: CI/pytest failure log triage (K2, K3, K4).

6 eval cases covering all rubric requirements:
  1. code_bug — logic error in application code
  2. bad_test — outdated/incorrect assertion in test
  3. flaky_test — intermittent timing/network timeout (must recommend controlled rerun)
  4. environment_dependency — missing third-party dependency (ModuleNotFoundError)
  5. huge_multi_error_log — 2,000+ lines with multiple mixed errors (tests log compression)
  6. repeated_incident_memory — repeats case 1 to verify IncidentStore recalls prior diagnosis
"""

from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path
from typing import Any

from harness.llm import create_llm_client, llm_configuration
from harness.llm.fake import FakeLLM, reply_tools, tool_call
from harness.rag.embedder import LocalHashEmbedder
from harness.rag.reranker import NoopReranker
from harness.safety import PathJail
from harness.schemas.log_triage import FailureCategory
from harness.tracing import Tracer
from harness.tracing.tracer import JsonlSink
from harness.workflows.log_triage import LogTriageDeps, run_log_triage

SHOP_FIXTURE = Path(__file__).resolve().parent / "fixtures" / "shop_repo"
DEFAULT_REPORT_PATH = Path(__file__).resolve().parent / "reports" / "uc08_eval.json"


def _huge_log() -> str:
    noise = "\n".join(f"tests/test_bulk_{i}.py::test_ok PASSED [ 50%]" for i in range(1800))
    return (
        noise
        + "\n=================================== FAILURES ===================================\n"
        "____________________________ test_cart_discount ____________________________\n"
        "    def test_cart_discount():\n"
        ">       assert total == 90\n"
        "E       AssertionError: assert 110 == 90\n"
        "tests/test_cart.py:12: AssertionError\n"
        "____________________________ test_cart_empty _______________________________\n"
        "    def test_cart_empty():\n"
        ">       assert cart.total() == 0\n"
        "E       ValueError: empty cart cannot be discounted\n"
        "src/shop/cart.py:18: ValueError\n"
        "=========================== short test summary info ============================\n"
        "FAILED tests/test_cart.py::test_cart_discount - AssertionError: assert 110 == 90\n"
        "FAILED tests/test_cart.py::test_cart_empty - ValueError: empty cart cannot be discounted\n"
    )


CASES: list[dict[str, Any]] = [
    {
        "id": "uc08_code_bug",
        "title": "Lỗi logic trong mã nguồn (code_bug)",
        "expected_category": FailureCategory.CODE_BUG.value,
        "expect_past_match": False,
        "expect_truncated": False,
        "log": (
            "FAILED tests/test_cart.py::test_cart_total - AssertionError: assert -10 == 90\n"
            'File "src/shop/cart.py", line 14, in total\n'
            "E   AssertionError: assert -10 == 90\n"
        ),
        "offline_reply": reply_tools(
            tool_call(
                "submit_log_triage",
                category="code_bug",
                root_cause="Hàm tính tổng trong src/shop/cart.py tính sai chiết khấu dẫn đến giá trị âm.",
                error_signature="AssertionError: assert -10 == 90 @ tests/test_cart.py::test_cart_total",
                affected_files=["src/shop/cart.py", "tests/test_cart.py"],
                evidence_lines=["E   AssertionError: assert -10 == 90"],
                past_matches=[],
                recommended_action="Kiểm tra và sửa công thức tính tổng trong src/shop/cart.py.",
            )
        ),
    },
    {
        "id": "uc08_bad_test",
        "title": "Assertion/kỳ vọng trong test bị sai (bad_test)",
        "expected_category": FailureCategory.BAD_TEST.value,
        "expect_past_match": False,
        "expect_truncated": False,
        "log": (
            "FAILED tests/test_cart.py::test_tax_label - AssertionError: assert 'VAT 10%' == 'TAX 8%'\n"
            "tests/test_cart.py:25: AssertionError\n"
            "E   AssertionError: assert 'VAT 10%' == 'TAX 8%'\n"
        ),
        "offline_reply": reply_tools(
            tool_call(
                "submit_log_triage",
                category="bad_test",
                root_cause="Assertion trong tests/test_cart.py kỳ vọng chuỗi cũ 'TAX 8%' đã lỗi thời.",
                error_signature="AssertionError: assert 'VAT 10%' == 'TAX 8%' @ tests/test_cart.py::test_tax_label",
                affected_files=["tests/test_cart.py"],
                evidence_lines=["E   AssertionError: assert 'VAT 10%' == 'TAX 8%'"],
                past_matches=[],
                recommended_action="Cập nhật kỳ vọng trong tests/test_cart.py khớp với đặc tả VAT 10%.",
            )
        ),
    },
    {
        "id": "uc08_flaky_test",
        "title": "Test chập chờn do timeout ngẫu nhiên (flaky_test)",
        "expected_category": FailureCategory.FLAKY_TEST.value,
        "expect_past_match": False,
        "expect_truncated": False,
        "log": (
            "FAILED tests/test_cart.py::test_checkout_sync - TimeoutError: timed out after 0.5s\n"
            "tests/test_cart.py:40: TimeoutError\n"
            "E   TimeoutError: timed out after 0.5s (passed on previous CI run)\n"
        ),
        "offline_reply": reply_tools(
            tool_call(
                "submit_log_triage",
                category="flaky_test",
                root_cause="Test phụ thuộc thời gian chờ ngắn (0.5s) gây timeout ngẫu nhiên trên CI.",
                error_signature="TimeoutError: timed out after 0.5s @ tests/test_cart.py::test_checkout_sync",
                affected_files=["tests/test_cart.py"],
                evidence_lines=["E   TimeoutError: timed out after 0.5s (passed on previous CI run)"],
                past_matches=[],
                recommended_action="Chạy lại có kiểm soát 5 lần để xác nhận độ ổn định thay vì sửa code ngay.",
                rerun_command="pytest tests/test_cart.py::test_checkout_sync --count=5 -v",
            )
        ),
    },
    {
        "id": "uc08_env_dependency",
        "title": "Thiếu thư viện phụ thuộc (environment_dependency)",
        "expected_category": FailureCategory.ENVIRONMENT_DEPENDENCY.value,
        "expect_past_match": False,
        "expect_truncated": False,
        "log": (
            "ERROR collecting tests/test_cart.py\n"
            "ModuleNotFoundError: No module named 'pydantic_settings'\n"
        ),
        "offline_reply": reply_tools(
            tool_call(
                "submit_log_triage",
                category="environment_dependency",
                root_cause="Môi trường CI thiếu gói phụ thuộc 'pydantic_settings'.",
                error_signature="ModuleNotFoundError: No module named 'pydantic_settings' @ tests/test_cart.py",
                affected_files=["tests/test_cart.py"],
                evidence_lines=["ModuleNotFoundError: No module named 'pydantic_settings'"],
                past_matches=[],
                recommended_action="Cài đặt 'pydantic_settings' vào môi trường CI và kiểm tra tệp phụ thuộc.",
            )
        ),
    },
    {
        "id": "uc08_huge_multi_error_log",
        "title": "Log rất dài (>1.800 dòng) nhiều lỗi lẫn nhau",
        "expected_category": FailureCategory.CODE_BUG.value,
        "expect_past_match": False,
        "expect_truncated": True,
        "log": _huge_log(),
        "offline_reply": reply_tools(
            tool_call(
                "submit_log_triage",
                category="code_bug",
                root_cause="Nhiều test giỏ hàng fail do logic tính discount và xử lý giỏ rỗng trong src/shop/cart.py.",
                error_signature="ValueError: empty cart cannot be discounted @ tests/test_cart.py::test_cart_discount",
                affected_files=["src/shop/cart.py", "tests/test_cart.py"],
                evidence_lines=[
                    "FAILED tests/test_cart.py::test_cart_discount - AssertionError: assert 110 == 90",
                    "FAILED tests/test_cart.py::test_cart_empty - ValueError: empty cart cannot be discounted",
                ],
                past_matches=[],
                recommended_action="Sửa xử lý giỏ hàng rỗng và công thức giảm giá trong src/shop/cart.py.",
            )
        ),
    },
    {
        "id": "uc08_repeated_incident_memory",
        "title": "Lặp lại lỗi đã gặp để kiểm chứng bộ nhớ lỗi (IncidentStore)",
        "expected_category": FailureCategory.CODE_BUG.value,
        "expect_past_match": True,
        "expect_truncated": False,
        "log": (
            "FAILED tests/test_cart.py::test_cart_total - AssertionError: assert -10 == 90\n"
            'File "src/shop/cart.py", line 14, in total\n'
            "E   AssertionError: assert -10 == 90\n"
        ),
        "offline_reply": reply_tools(
            tool_call(
                "submit_log_triage",
                category="code_bug",
                root_cause="Trùng lỗi đã ghi nhận trước đó ở src/shop/cart.py: tính sai chiết khấu ra số âm.",
                error_signature="AssertionError: assert -10 == 90 @ tests/test_cart.py::test_cart_total",
                affected_files=["src/shop/cart.py"],
                evidence_lines=["E   AssertionError: assert -10 == 90"],
                past_matches=[],
                recommended_action="Áp dụng lại hướng xử lý đã lưu cho lỗi tính tổng trong src/shop/cart.py.",
            )
        ),
    },
]


def run_suite(
    *,
    mode: str = "offline",
    output_path: str | Path | None = None,
    save_sample_traces: bool = False,
) -> dict[str, Any]:
    if not SHOP_FIXTURE.is_dir():
        return {"status": "BLOCKED", "mode": mode, "reason": f"Missing fixture: {SHOP_FIXTURE}"}

    live_llm = None
    if mode == "live":
        env_file = SHOP_FIXTURE.parents[2] / ".env"  # .env ở gốc dự án
        cfg = llm_configuration(env_file=env_file)
        if not cfg.get("ready"):
            return {"status": "BLOCKED", "mode": mode, "reason": "LLM API key not configured."}
        live_llm = create_llm_client(env_file=env_file)

    jail = PathJail(SHOP_FIXTURE)
    results: list[dict[str, Any]] = []
    correct_category = 0
    total_latency_ms = 0.0

    with tempfile.TemporaryDirectory(prefix="uc08_eval_") as tmp:
        tmp_dir = Path(tmp)
        rag_db = tmp_dir / "rag.sqlite3"
        incident_db = tmp_dir / "incidents.sqlite3"
        trace_dir = Path(__file__).resolve().parents[1] / "traces_sample"

        for case in CASES:
            started = time.perf_counter()
            sinks = []
            if save_sample_traces:
                trace_dir.mkdir(parents=True, exist_ok=True)
                sinks.append(JsonlSink(trace_dir / f"{case['id']}.jsonl"))
            tracer = Tracer(run_id=case["id"], sinks=sinks)
            llm = FakeLLM([case["offline_reply"]]) if mode == "offline" else live_llm
            outcome = run_log_triage(
                case["log"],
                LogTriageDeps(
                    llm=llm,
                    jail=jail,
                    tracer=tracer,
                    embedder=LocalHashEmbedder(),
                    reranker=NoopReranker(),
                    rag_db_path=rag_db,
                    incident_db_path=incident_db,
                    use_ripgrep=False,
                ),
            )
            elapsed_ms = round((time.perf_counter() - started) * 1000, 1)
            total_latency_ms += elapsed_ms

            cat_ok = (
                outcome.status == "success"
                and outcome.report is not None
                and outcome.report.category.value == case["expected_category"]
            )
            if cat_ok:
                correct_category += 1
            trunc_ok = (
                outcome.compressed is not None
                and outcome.compressed.was_truncated == case["expect_truncated"]
                and outcome.compressed.kept_chars <= 6_000
            )
            mem_ok = (not case["expect_past_match"]) or bool(outcome.past_matches)
            passed = bool(cat_ok and trunc_ok and mem_ok)
            results.append(
                {
                    "id": case["id"],
                    "title": case["title"],
                    "passed": passed,
                    "expected_category": case["expected_category"],
                    "actual_category": outcome.report.category.value if outcome.report else None,
                    "was_truncated": outcome.compressed.was_truncated if outcome.compressed else None,
                    "past_matches": len(outcome.past_matches),
                    "latency_ms": elapsed_ms,
                    "error": outcome.error,
                }
            )

    accuracy = correct_category / len(CASES)
    cases_passed = sum(1 for r in results if r["passed"])
    report = {
        "uc": "UC-08",
        "mode": mode,
        "status": "PASS" if accuracy >= 0.75 and cases_passed == len(CASES) else "FAIL",
        "metrics": {
            "classification_accuracy": round(accuracy, 4),
            "cases_passed": cases_passed,
            "cases_total": len(CASES),
            "avg_latency_ms": round(total_latency_ms / len(CASES), 1),
        },
        "cases": results,
    }
    target = Path(output_path) if output_path else DEFAULT_REPORT_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report
