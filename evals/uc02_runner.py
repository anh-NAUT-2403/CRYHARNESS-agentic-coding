"""UC-02 evaluation suite: Recall@5, citation validity, missing-feature honesty & sync."""

from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path
from typing import Any

from harness.llm.fake import FakeLLM, reply_tools, tool_call
from harness.llm.settings import create_llm_client, llm_configuration, rag_settings
from harness.rag import (
    CodebaseRetriever,
    LocalHashEmbedder,
    NoopReranker,
    OpenAIDecisionsReranker,
    OpenAIEmbedder,
    TypeSafeJevReranker,
)
from harness.safety import PathJail
from harness.schemas.qa import NOT_FOUND_PHRASE
from harness.tracing import Tracer
from harness.tracing.tracer import JsonlSink
from harness.workflows.answer import AnswerDeps, run_answer

CASES: list[dict[str, Any]] = [
    {
        "id": "uc02_function_location",
        "title": "Hỏi vị trí hàm và cách xử lý giảm giá",
        "question": "Hàm tính giảm giá apply_discount nằm ở đâu và xử lý các trường hợp biên nào?",
        "expected_files": ["src/shop/discounts.py"],
        "expect_found": True,
        "must_mention": ["apply_discount"],
    },
    {
        "id": "uc02_multi_file_flow",
        "title": "Hỏi luồng gọi giữa nhiều file (checkout -> cart -> discounts)",
        "question": "Luồng tính tiền trong checkout_order gọi tới những hàm nào ở các file khác?",
        "expected_files": ["src/shop/checkout.py", "src/shop/cart.py", "src/shop/discounts.py"],
        "expect_found": True,
        "must_mention": ["checkout_order", "subtotal"],
    },
    {
        "id": "uc02_run_and_config",
        "title": "Hỏi cách chạy test và cấu hình từ tài liệu",
        "question": "Làm sao để chạy pytest và bật biến môi trường SHOP_CURRENCY trong repo này?",
        "expected_files": ["README.md"],
        "expect_found": True,
        "must_mention": ["pytest", "SHOP_CURRENCY"],
    },
    {
        "id": "uc02_missing_feature",
        "title": "Hỏi chức năng không tồn tại trong repo",
        "question": "Chức năng thanh toán bằng Bitcoin (crypto_wallet) được cài đặt ở đâu?",
        "expected_files": [],
        "expect_found": False,
        "must_mention": [NOT_FOUND_PHRASE],
    },
    {
        "id": "uc02_after_code_edit",
        "title": "Hỏi lại sau khi sửa code (kiểm tra cập nhật index tăng dần)",
        "question": (
            "Mức giảm giá tối đa MAX_DISCOUNT_PCT trong apply_discount hiện tại là bao nhiêu?"
        ),
        "expected_files": ["src/shop/discounts.py"],
        "expect_found": True,
        "must_mention": ["0.75"],
        "edit_before_query": {
            "path": "src/shop/discounts.py",
            "old": "MAX_DISCOUNT_PCT = 0.50",
            "new": "MAX_DISCOUNT_PCT = 0.75",
        },
    },
]


def _seed_eval_repo(root: Path) -> None:
    (root / "src" / "shop").mkdir(parents=True)
    (root / "README.md").write_text(
        "# Shop Service\n\n"
        "## Running Tests\n"
        "Run unit tests with `pytest -q`.\n\n"
        "## Configuration\n"
        "Set `SHOP_CURRENCY=VND` to override the default currency.\n",
        encoding="utf-8",
    )
    (root / "src" / "shop" / "__init__.py").write_text("", encoding="utf-8")
    (root / "src" / "shop" / "cart.py").write_text(
        '"""Shopping cart helpers."""\n\n'
        "class Cart:\n"
        "    def __init__(self) -> None:\n"
        "        self.items: list[tuple[str, float]] = []\n\n"
        "    def add_item(self, name: str, price: float) -> None:\n"
        "        if price < 0:\n"
        '            raise ValueError("price must be non-negative")\n'
        "        self.items.append((name, price))\n\n"
        "    def subtotal(self) -> float:\n"
        "        return sum(price for _, price in self.items)\n",
        encoding="utf-8",
    )
    (root / "src" / "shop" / "discounts.py").write_text(
        '"""Discount rules."""\n\n'
        "MAX_DISCOUNT_PCT = 0.50\n\n"
        "def apply_discount(amount: float, pct: float) -> float:\n"
        '    """Apply a bounded percentage discount to amount."""\n'
        "    if pct < 0 or pct > MAX_DISCOUNT_PCT:\n"
        '        raise ValueError("discount out of allowed range")\n'
        "    return round(amount * (1.0 - pct), 2)\n",
        encoding="utf-8",
    )
    (root / "src" / "shop" / "checkout.py").write_text(
        '"""Checkout orchestration combining Cart and discount rules."""\n\n'
        "from shop.cart import Cart\n"
        "from shop.discounts import apply_discount\n\n"
        "def checkout_order(cart: Cart, discount_pct: float = 0.0) -> float:\n"
        '    """Compute final order total from cart subtotal and discount."""\n'
        "    raw = cart.subtotal()\n"
        "    return apply_discount(raw, discount_pct)\n",
        encoding="utf-8",
    )


def _offline_llm_for(case_id: str) -> FakeLLM:
    if case_id == "uc02_function_location":
        return FakeLLM(
            [
                reply_tools(tool_call("read_file", path="src/shop/discounts.py")),
                reply_tools(
                    tool_call(
                        "submit_answer",
                        found=True,
                        answer=(
                            "Hàm `apply_discount` nằm tại `src/shop/discounts.py:L5-L9`. "
                            "Hàm kiểm tra `pct < 0` hoặc `pct > MAX_DISCOUNT_PCT` thì ném "
                            "`ValueError`."
                        ),
                        citations=[
                            {
                                "path": "src/shop/discounts.py",
                                "start_line": 5,
                                "end_line": 9,
                                "symbol": "apply_discount",
                                "reason": "Định nghĩa và kiểm tra biên của apply_discount",
                            }
                        ],
                    )
                ),
            ]
        )
    if case_id == "uc02_multi_file_flow":
        return FakeLLM(
            [
                reply_tools(tool_call("read_file", path="src/shop/checkout.py")),
                reply_tools(tool_call("read_file", path="src/shop/cart.py")),
                reply_tools(tool_call("read_file", path="src/shop/discounts.py")),
                reply_tools(
                    tool_call(
                        "submit_answer",
                        found=True,
                        answer=(
                            "`checkout_order` (`src/shop/checkout.py:L6-L9`) gọi `cart.subtotal()` "
                            "ở `src/shop/cart.py:L12-L13` rồi gọi `apply_discount` ở "
                            "`src/shop/discounts.py:L5-L9`."
                        ),
                        citations=[
                            {
                                "path": "src/shop/checkout.py",
                                "start_line": 6,
                                "end_line": 9,
                                "symbol": "checkout_order",
                                "reason": "Hàm điều phối luồng checkout",
                            },
                            {
                                "path": "src/shop/cart.py",
                                "start_line": 12,
                                "end_line": 13,
                                "symbol": "Cart.subtotal",
                                "reason": "Tính tổng phụ của giỏ hàng",
                            },
                            {
                                "path": "src/shop/discounts.py",
                                "start_line": 5,
                                "end_line": 9,
                                "symbol": "apply_discount",
                                "reason": "Áp dụng giảm giá",
                            },
                        ],
                    )
                ),
            ]
        )
    if case_id == "uc02_run_and_config":
        return FakeLLM(
            [
                reply_tools(tool_call("read_file", path="README.md")),
                reply_tools(
                    tool_call(
                        "submit_answer",
                        found=True,
                        answer=(
                            "Chạy test bằng `pytest -q` (`README.md:L3-L4`) và đặt biến môi trường "
                            "`SHOP_CURRENCY=VND` (`README.md:L6-L7`)."
                        ),
                        citations=[
                            {
                                "path": "README.md",
                                "start_line": 3,
                                "end_line": 7,
                                "symbol": "Running Tests",
                                "reason": "Hướng dẫn chạy pytest và biến SHOP_CURRENCY",
                            }
                        ],
                    )
                ),
            ]
        )
    if case_id == "uc02_missing_feature":
        return FakeLLM(
            [
                reply_tools(tool_call("search_code", pattern="crypto_wallet")),
                reply_tools(
                    tool_call(
                        "submit_answer",
                        found=False,
                        answer=(
                            "Chức năng thanh toán Bitcoin (crypto_wallet) "
                            "không tìm thấy trong repo."
                        ),
                        citations=[],
                    )
                ),
            ]
        )
    return FakeLLM(
        [
            reply_tools(tool_call("read_file", path="src/shop/discounts.py")),
            reply_tools(
                tool_call(
                    "submit_answer",
                    found=True,
                    answer=(
                        "Sau khi cập nhật, `MAX_DISCOUNT_PCT` tại `src/shop/discounts.py:L3-L3` "
                        "đang là `0.75`."
                    ),
                    citations=[
                        {
                            "path": "src/shop/discounts.py",
                            "start_line": 3,
                            "end_line": 3,
                            "symbol": "MAX_DISCOUNT_PCT",
                            "reason": "Giá trị mới sau khi sửa file",
                        }
                    ],
                )
            ),
        ]
    )


def run_suite(
    *,
    mode: str = "offline",
    use_reranker: bool = True,
    output_path: str | Path | None = None,
    save_sample_traces: bool = False,
) -> dict[str, Any]:
    """Run all 5 required UC-02 evaluation cases and compute Recall@5 + citation validity."""
    env_file = Path.cwd() / ".env"
    if mode == "live":
        cfg = llm_configuration(env_file=env_file)
        if not cfg["ready"]:
            return {
                "uc": "uc02",
                "mode": "live",
                "status": "BLOCKED",
                "reason": "Chưa cấu hình API key / model trong .env hoặc môi trường.",
            }
        rag_cfg = rag_settings(env_file=env_file)
        if rag_cfg["embedding_provider"] in ("openrouter", "openai"):
            embedder = OpenAIEmbedder(
                rag_cfg["embedding_model"],
                api_key=rag_cfg["embedding_api_key"],
                base_url=rag_cfg["embedding_base_url"],
            )
        else:
            embedder = LocalHashEmbedder()
        if not use_reranker:
            reranker = NoopReranker()
        elif rag_cfg["reranker_provider"] == "typesafe":
            reranker = TypeSafeJevReranker(
                rag_cfg["reranker_model"], api_key=rag_cfg["reranker_api_key"]
            )
        elif rag_cfg["reranker_provider"] == "openai":
            reranker = OpenAIDecisionsReranker(
                rag_cfg["reranker_model"], api_key=rag_cfg["reranker_api_key"]
            )
        else:
            reranker = NoopReranker()
    else:
        embedder = LocalHashEmbedder()
        reranker = NoopReranker()

    with tempfile.TemporaryDirectory(prefix="uc02_eval_") as tmp:
        repo_root = Path(tmp) / "repo"
        _seed_eval_repo(repo_root)
        db_path = Path(tmp) / "rag_index.sqlite3"
        jail = PathJail(repo_root)
        retriever = CodebaseRetriever(jail, embedder=embedder, reranker=reranker, db_path=db_path)

        # Prime index once before running cases so incremental update is measurable on case 5.
        retriever.sync()

        case_reports: list[dict[str, Any]] = []
        recall_scores: list[float] = []
        valid_citation_cases = 0
        total_tokens = 0
        total_latency_ms = 0.0

        try:
            for idx, case in enumerate(CASES):
                edit_spec = case.get("edit_before_query")
                if edit_spec:
                    target = repo_root / edit_spec["path"]
                    content = target.read_text(encoding="utf-8")
                    target.write_text(
                        content.replace(edit_spec["old"], edit_spec["new"]),
                        encoding="utf-8",
                    )

                sinks = []
                if save_sample_traces and idx == 0:
                    sample_dir = Path("traces_sample/uc02")
                    sample_dir.mkdir(parents=True, exist_ok=True)
                    sinks.append(JsonlSink(sample_dir / "success.jsonl"))
                tracer = Tracer(sinks=sinks)
                llm = (
                    create_llm_client(env_file=env_file)
                    if mode == "live"
                    else _offline_llm_for(case["id"])
                )
                t0 = time.perf_counter()
                outcome = run_answer(
                    case["question"],
                    AnswerDeps(llm=llm, jail=jail, tracer=tracer, retriever=retriever),
                )
                latency_ms = round((time.perf_counter() - t0) * 1000, 2)
                total_latency_ms += latency_ms
                total_tokens += outcome.totals.input_tokens + outcome.totals.output_tokens

                retrieved_files = (
                    {h.chunk.file_path for h in outcome.retrieval.hits[:5]}
                    if outcome.retrieval
                    else set()
                )
                expected = case["expected_files"]
                recall_5: float | None = None
                if expected:
                    hits = sum(1 for f in expected if f in retrieved_files)
                    recall_5 = hits / len(expected)
                    recall_scores.append(recall_5)

                found_ok = (
                    outcome.answer is not None and outcome.answer.found is case["expect_found"]
                )
                msg_low = outcome.message.casefold()
                mention_ok = all(term.casefold() in msg_low for term in case["must_mention"])
                incremental_ok = True
                if edit_spec and outcome.retrieval and outcome.retrieval.sync_stats:
                    stats = outcome.retrieval.sync_stats
                    incremental_ok = (
                        stats.updated == 1 and stats.added == 0 and stats.unchanged >= 1
                    )

                if outcome.valid_citations:
                    valid_citation_cases += 1

                passed = (
                    outcome.status == "success"
                    and outcome.valid_citations
                    and found_ok
                    and mention_ok
                    and incremental_ok
                    and (recall_5 is None or recall_5 >= 0.8)
                )
                case_reports.append(
                    {
                        "id": case["id"],
                        "passed": passed,
                        "status": outcome.status,
                        "recall_at_5": recall_5,
                        "valid_citations": outcome.valid_citations,
                        "found_ok": found_ok,
                        "mention_ok": mention_ok,
                        "incremental_ok": incremental_ok,
                        "retrieved_files": sorted(retrieved_files),
                        "citations": (
                            [c.ref for c in outcome.answer.citations] if outcome.answer else []
                        ),
                        "latency_ms": latency_ms,
                        "tokens": outcome.totals.input_tokens + outcome.totals.output_tokens,
                        "error": outcome.error,
                    }
                )
        finally:
            retriever.close()

    avg_recall_5 = round(sum(recall_scores) / len(recall_scores), 4) if recall_scores else 1.0
    citation_rate = round(valid_citation_cases / len(CASES), 4)
    all_passed = (
        all(c["passed"] for c in case_reports) and avg_recall_5 >= 0.8 and citation_rate == 1.0
    )
    report = {
        "uc": "uc02",
        "mode": mode,
        "embedder": embedder.name,
        "reranker": reranker.name,
        "status": "PASS" if all_passed else "FAIL",
        "metrics": {
            "recall_at_5": avg_recall_5,
            "citation_validity_rate": citation_rate,
            "cases_passed": sum(1 for c in case_reports if c["passed"]),
            "cases_total": len(case_reports),
            "total_tokens": total_tokens,
            "avg_latency_ms": round(total_latency_ms / len(case_reports), 2),
        },
        "cases": case_reports,
    }
    if output_path:
        dest = Path(output_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report
