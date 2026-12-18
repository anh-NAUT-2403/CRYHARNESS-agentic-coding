"""Unit & integration tests for UC-02 (Codebase RAG, Decisions rerank, Q&A workflow, Web UI)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from evals.uc02_runner import run_suite as run_uc02_eval
from openai.types.decision import Decision

from harness.llm.fake import FakeLLM, reply_tools, tool_call
from harness.rag import (
    CodebaseRetriever,
    LocalHashEmbedder,
    OpenAIDecisionsReranker,
    OpenAIEmbedder,
    TypeSafeJevReranker,
    chunk_markdown,
    chunk_python,
)
from harness.safety import PathJail
from harness.schemas import Citation, CodebaseAnswer, IssueInput, Route, validate_citations
from harness.tracing import Tracer
from harness.workflows import AnswerDeps, TriageDeps, run_answer, run_triage


@pytest.fixture
def sample_repo(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    (root / "src" / "shop").mkdir(parents=True)
    (root / ".env").write_text("OPENAI_API_KEY=sk-secret-must-never-be-indexed\n", encoding="utf-8")
    (root / "README.md").write_text(
        "# Shop\n\n## Tests\nRun `pytest -q`.\n\n## Config\nSet `SHOP_CURRENCY=VND`.\n",
        encoding="utf-8",
    )
    (root / "src" / "shop" / "cart.py").write_text(
        '"""Cart module."""\n\n'
        "class Cart:\n"
        "    def add_item(self, name: str, price: float) -> None:\n"
        "        self.items.append((name, price))\n\n"
        "    def subtotal(self) -> float:\n"
        "        return sum(p for _, p in self.items)\n",
        encoding="utf-8",
    )
    (root / "src" / "shop" / "discounts.py").write_text(
        "MAX_DISCOUNT = 0.5\n\n"
        "def apply_discount(amount: float, pct: float) -> float:\n"
        "    if pct > MAX_DISCOUNT:\n"
        '        raise ValueError("too high")\n'
        "    return amount * (1 - pct)\n",
        encoding="utf-8",
    )
    return root


def test_ast_and_markdown_chunking_exact_lines():
    py_src = (
        "import math\n\n"
        "class Calc:\n"
        '    """Calculator."""\n'
        "    def add(self, a, b):\n"
        "        return a + b\n\n"
        "def helper():\n"
        "    return 42\n"
    )
    py_chunks = chunk_python("calc.py", py_src)
    symbols = {c.symbol: (c.start_line, c.end_line, c.kind) for c in py_chunks}
    assert symbols["module:calc"] == (1, 1, "module")
    assert symbols["Calc"] == (3, 4, "class")
    assert symbols["Calc.add"] == (5, 6, "method")
    assert symbols["helper"] == (8, 9, "function")

    md_src = "# Intro\nHello\n## Run\n```bash\n# not a heading\npytest\n```\n"
    md_chunks = chunk_markdown("README.md", md_src)
    assert [c.symbol for c in md_chunks] == ["README.md#Intro", "README.md#Run"]
    assert md_chunks[1].start_line == 3 and md_chunks[1].end_line == 7


def test_incremental_sync_and_path_jail_skips_secrets(sample_repo: Path):
    jail = PathJail(sample_repo)
    retriever = CodebaseRetriever(jail, embedder=LocalHashEmbedder(), db_path=":memory:")
    try:
        s1 = retriever.sync()
        assert s1.added == 3 and s1.updated == 0 and s1.removed == 0
        # Secret .env must never enter the index.
        secret_hits = retriever.retrieve("sk-secret-must-never-be-indexed", auto_sync=False)
        assert all(".env" not in h.chunk.file_path for h in secret_hits.hits)

        # Second sync with no changes does zero work.
        s2 = retriever.sync()
        assert s2.added == 0 and s2.updated == 0 and s2.unchanged == 3

        # Modify one file -> only that file is updated.
        discounts = sample_repo / "src" / "shop" / "discounts.py"
        discounts.write_text(
            discounts.read_text(encoding="utf-8").replace("0.5", "0.75"), encoding="utf-8"
        )
        s3 = retriever.sync()
        assert s3.updated == 1 and s3.unchanged == 2 and s3.added == 0

        # Remove a file -> pruned from index.
        discounts.unlink()
        s4 = retriever.sync()
        assert s4.removed == 1 and s4.unchanged == 2
    finally:
        retriever.close()


def test_openai_embedder_and_decisions_reranker_contracts(sample_repo: Path):
    embed_calls: list[dict] = []

    class FakeOpenAISDK:
        def __init__(self, decision_payload: dict | Exception):
            self._decision = decision_payload
            self.decision_calls: list[dict] = []
            self.embeddings = SimpleNamespace(create=self._create_embedding)
            self.decisions = SimpleNamespace(create=self._create_decision)

        def _create_embedding(self, **kwargs):
            embed_calls.append(kwargs)
            return SimpleNamespace(
                data=[
                    SimpleNamespace(index=i, embedding=[1.0, float(i + 1)])
                    for i in range(len(kwargs["input"]))
                ]
            )

        def _create_decision(self, **kwargs):
            self.decision_calls.append(kwargs)
            if isinstance(self._decision, Exception):
                raise self._decision
            return Decision.model_validate(self._decision)

    decision_response = {
        "model": "gpt-6-luna",
        "answers": [
            {"type": "predicate", "name": "c_0", "probability": 0.12},
            {"type": "predicate", "name": "c_1", "probability": 0.94},
            {"type": "predicate", "name": "c_2", "probability": 0.45},
        ],
        "usage": {
            "input_tokens": 120,
            "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
            "output_tokens": 0,
            "output_tokens_details": {"reasoning_tokens": 0},
            "total_tokens": 120,
        },
    }
    sdk = FakeOpenAISDK(decision_response)
    embedder = OpenAIEmbedder("text-embedding-3-small", client=sdk)
    reranker = OpenAIDecisionsReranker("gpt-6-luna", min_probability=0.20, client=sdk)
    jail = PathJail(sample_repo)
    retriever = CodebaseRetriever(jail, embedder=embedder, reranker=reranker, db_path=":memory:")
    try:
        result = retriever.retrieve("apply_discount", top_k=3)
        assert embed_calls[0]["model"] == "text-embedding-3-small"
        assert sdk.decision_calls[0]["model"] == "gpt-6-luna"
        assert result.telemetry["used_decisions"] is True
        # Candidate c_0 (0.12 < 0.20) is pruned; c_1 (0.94) ranks first.
        assert len(result.hits) == 2
        assert result.hits[0].rerank_score == pytest.approx(0.94)
        assert result.hits[1].rerank_score == pytest.approx(0.45)

        # Transient Decisions API error falls back cleanly to RRF without failing.
        failing_reranker = OpenAIDecisionsReranker(
            "gpt-6-luna", client=FakeOpenAISDK(RuntimeError("network down"))
        )
        retriever.reranker = failing_reranker
        fallback = retriever.retrieve("apply_discount", top_k=2, auto_sync=False)
        assert len(fallback.hits) == 2
        assert fallback.telemetry["used_decisions"] is False
        assert fallback.telemetry["fallback_reason"] == "RuntimeError"
    finally:
        retriever.close()


def test_citation_validator_catches_invalid_and_uninspected_refs(sample_repo: Path):
    jail = PathJail(sample_repo)
    valid = CodebaseAnswer(
        found=True,
        answer="Xem `src/shop/discounts.py:L3-L6` cho hàm `apply_discount`.",
        citations=[
            Citation(
                path="src/shop/discounts.py",
                start_line=3,
                end_line=6,
                symbol="apply_discount",
            )
        ],
    )
    assert validate_citations(valid, jail, inspected_files={"src/shop/discounts.py"}) == []
    # Uninspected file fails when inspected_files is enforced.
    assert validate_citations(valid, jail, inspected_files=set())

    bad_range = CodebaseAnswer(
        found=True,
        answer="Hàm ở `src/shop/discounts.py:L1-L99`.",
        citations=[Citation(path="src/shop/discounts.py", start_line=1, end_line=99)],
    )
    assert any("vượt phạm vi" in err for err in validate_citations(bad_range, jail))

    bad_symbol = CodebaseAnswer(
        found=True,
        answer="Xem `src/shop/cart.py:L1-L2`.",
        citations=[
            Citation(path="src/shop/cart.py", start_line=1, end_line=2, symbol="apply_discount")
        ],
    )
    assert any("không chứa symbol" in err for err in validate_citations(bad_symbol, jail))

    bad_inline = CodebaseAnswer(
        found=True,
        answer="Xem thêm `src/shop/ghost.py:L1-L3`.",
        citations=[Citation(path="src/shop/discounts.py", start_line=3, end_line=6)],
    )
    assert any("không tồn tại" in err for err in validate_citations(bad_inline, jail))


def test_run_answer_repairs_bad_citation_and_handles_missing_feature(sample_repo: Path):
    jail = PathJail(sample_repo)
    # First submission cites an unread/invalid range -> AgentLoop triggers self-repair!
    llm = FakeLLM(
        [
            reply_tools(
                tool_call(
                    "submit_answer",
                    found=True,
                    answer="Hàm ở `src/shop/discounts.py:L1-L99`.",
                    citations=[
                        {
                            "path": "src/shop/discounts.py",
                            "start_line": 1,
                            "end_line": 99,
                            "symbol": "apply_discount",
                        }
                    ],
                )
            ),
            reply_tools(tool_call("read_file", path="src/shop/discounts.py")),
            reply_tools(
                tool_call(
                    "submit_answer",
                    found=True,
                    answer="Hàm `apply_discount` nằm ở `src/shop/discounts.py:L3-L6`.",
                    citations=[
                        {
                            "path": "src/shop/discounts.py",
                            "start_line": 3,
                            "end_line": 6,
                            "symbol": "apply_discount",
                        }
                    ],
                )
            ),
        ]
    )
    tracer = Tracer()
    outcome = run_answer(
        "Hàm apply_discount nằm ở đâu?",
        AnswerDeps(llm=llm, jail=jail, tracer=tracer, db_path=":memory:"),
    )
    assert outcome.status == "success"
    assert outcome.valid_citations is True
    assert outcome.answer is not None
    assert outcome.answer.citations[0].ref == "src/shop/discounts.py:L3-L6"
    assert any(e["kind"] == "rag.sync" for e in tracer.events)
    assert any(e["kind"] == "rag.retrieve" for e in tracer.events)
    assert any(e["kind"] == "qa.citations_validated" and e["valid"] for e in tracer.events)


def test_triage_route_answer_executes_uc02_when_configured(sample_repo: Path):
    jail = PathJail(sample_repo)
    llm = FakeLLM(
        [
            # UC-01 triage inspects file and routes to question -> answer
            reply_tools(tool_call("read_file", path="src/shop/discounts.py")),
            reply_tools(
                tool_call(
                    "submit_ticket",
                    summary="Hỏi vị trí hàm giảm giá",
                    type="question",
                    priority="P3",
                    priority_reason="Câu hỏi tìm hiểu codebase",
                    affected_files=["src/shop/discounts.py"],
                    reproduction_steps=[],
                    acceptance_criteria=["Trả lời đúng kèm trích dẫn"],
                    missing_info=[],
                    clarifying_questions=[],
                )
            ),
            # UC-02 reads file and submits cited answer
            reply_tools(tool_call("read_file", path="src/shop/discounts.py")),
            reply_tools(
                tool_call(
                    "submit_answer",
                    found=True,
                    answer="Hàm `apply_discount` nằm tại `src/shop/discounts.py:L3-L6`.",
                    citations=[
                        {
                            "path": "src/shop/discounts.py",
                            "start_line": 3,
                            "end_line": 6,
                            "symbol": "apply_discount",
                        }
                    ],
                )
            ),
        ]
    )
    tracer = Tracer()
    answer_deps = AnswerDeps(llm=llm, jail=jail, tracer=tracer, db_path=":memory:")
    out = run_triage(
        IssueInput(title="Hàm giảm giá nằm ở đâu?", body="Giải thích giúp hàm apply_discount."),
        TriageDeps(llm=llm, jail=jail, tracer=tracer, answer_deps=answer_deps),
    )
    assert out.route is Route.ANSWER
    assert out.status == "success"
    assert out.answer is not None and out.answer.valid_citations is True
    assert "src/shop/discounts.py:L3-L6" in out.message


def test_web_chat_runs_uc02_when_enable_answer_is_true(
    sample_repo: Path, tmp_path: Path, monkeypatch
):
    pytest.importorskip("fastapi")
    from apps.web.app import create_app
    from fastapi.testclient import TestClient

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    llm = FakeLLM(
        [
            reply_tools(tool_call("read_file", path="src/shop/discounts.py")),
            reply_tools(
                tool_call(
                    "submit_ticket",
                    ticket={
                        "summary": "Câu hỏi về apply_discount",
                        "type": "question",
                        "priority": "P3",
                        "priority_reason": "Hỏi đáp codebase",
                        "affected_files": ["src/shop/discounts.py"],
                        "reproduction_steps": [],
                        "acceptance_criteria": ["Trích dẫn file và dòng"],
                        "missing_info": [],
                        "clarifying_questions": [],
                    },
                )
            ),
            reply_tools(tool_call("read_file", path="src/shop/discounts.py")),
            reply_tools(
                tool_call(
                    "submit_answer",
                    found=True,
                    answer="Hàm `apply_discount` ở `src/shop/discounts.py:L3-L6`.",
                    citations=[
                        {
                            "path": "src/shop/discounts.py",
                            "start_line": 3,
                            "end_line": 6,
                            "symbol": "apply_discount",
                        }
                    ],
                )
            ),
        ]
    )
    with TestClient(
        create_app(
            repository=sample_repo,
            traces_dir=tmp_path / "traces",
            llm_factory=lambda: llm,
            enable_answer=True,
        )
    ) as client:
        resp = client.post("/api/chat", json={"message": "Hàm apply_discount nằm ở đâu?"})
        assert resp.status_code == 200
        data_lines = [
            json.loads(line.removeprefix("data: "))
            for line in resp.text.splitlines()
            if line.startswith("data: ")
        ]
        result = data_lines[-1]
        assert result["route"] == "answer"
        assert result["status"] == "success"
        assert result["valid_citations"] is True
        assert result["answer"]["citations"][0]["path"] == "src/shop/discounts.py"


def test_typesafe_jev_reranker_and_openrouter_rag_settings(
    sample_repo: Path, tmp_path: Path, monkeypatch
):
    import httpx

    from harness.llm.settings import rag_settings

    captured: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "https://api.typesafe.ai/v1/systemone"
        assert request.headers["authorization"] == "Bearer ts-test-key"
        body = json.loads(request.content)
        captured.append(body)
        return httpx.Response(
            200,
            json={
                "answers": {
                    "c_0": {"type": "noul", "noul": 0.15},
                    "c_1": {"type": "noul", "noul": 0.96},
                    "c_2": {"type": "noul", "noul": 0.62},
                },
                "usage": {"input_tokens": 88},
            },
        )

    http = httpx.Client(transport=httpx.MockTransport(handler))
    reranker = TypeSafeJevReranker(
        "jev-latest", api_key="ts-test-key", min_probability=0.20, http_client=http
    )
    jail = PathJail(sample_repo)
    retriever = CodebaseRetriever(
        jail, embedder=LocalHashEmbedder(), reranker=reranker, db_path=":memory:"
    )
    try:
        result = retriever.retrieve("apply_discount", top_k=3)
        assert captured[0]["model"] == "jev-latest"
        assert result.telemetry["used_jev"] is True
        assert result.telemetry["input_tokens"] == 88
        assert len(result.hits) == 2
        assert result.hits[0].rerank_score == pytest.approx(0.96)
        assert result.hits[1].rerank_score == pytest.approx(0.62)
    finally:
        retriever.close()
        http.close()

    pytest.importorskip("dotenv")
    env_file = tmp_path / ".env"
    env_file.write_text(
        "LLM_PROVIDER=openrouter\n"
        "OPENROUTER_API_KEY=or-key\n"
        "OPENROUTER_MODEL=deepseek/deepseek-v4.1-flash-1214\n"
        "OPENROUTER_PROVIDER=Ambient\n"
        "OPENROUTER_REASONING_EFFORT=low\n"
        "OPENROUTER_EMBEDDING_MODEL=openai/text-embedding-3-small\n"
        "TYPESAFE_API_KEY=ts-key\n"
        "TYPESAFE_JEV_MODEL=jev-latest\n",
        encoding="utf-8",
    )
    cfg = rag_settings(env_file=env_file)
    assert cfg["embedding_provider"] == "openrouter"
    assert cfg["embedding_model"] == "openai/text-embedding-3-small"
    assert cfg["reranker_provider"] == "typesafe"
    assert cfg["reranker_base_url"] == "https://api.typesafe.ai/v1/systemone"
    assert cfg["reranker_model"] == "jev-latest"


def test_openrouter_jev_reranker_routing_and_rag_settings(
    sample_repo: Path, tmp_path: Path, monkeypatch
):
    import httpx

    from harness.llm.settings import rag_settings

    pytest.importorskip("dotenv")
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    monkeypatch.delenv("JEV_API_KEY", raising=False)
    monkeypatch.delenv("TYPESAFE_JEV_MODEL", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text(
        "LLM_PROVIDER=openrouter\n"
        "OPENROUTER_API_KEY=or-unified-key\n"
        "OPENROUTER_MODEL=deepseek/deepseek-v4.1-flash-1214\n"
        "TYPESAFE_JEV_MODEL=jev-latest\n",
        encoding="utf-8",
    )
    cfg = rag_settings(env_file=env_file)
    assert cfg["reranker_provider"] == "typesafe"
    assert cfg["reranker_api_key"] == "or-unified-key"
    assert cfg["reranker_base_url"] == "https://openrouter.ai/api/v1/systemone"
    assert cfg["reranker_model"] == "typesafe/jev-1.14"

    captured: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "https://openrouter.ai/api/v1/systemone"
        assert request.headers["authorization"] == "Bearer or-unified-key"
        captured.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "answers": {
                    "c_0": {"type": "noul", "noul": 0.91},
                    "c_1": {"type": "noul", "noul": 0.10},
                },
                "usage": {"input_tokens": 55},
            },
        )

    http = httpx.Client(transport=httpx.MockTransport(handler))
    reranker = TypeSafeJevReranker(
        cfg["reranker_model"],
        api_key=cfg["reranker_api_key"],
        url=cfg["reranker_base_url"],
        http_client=http,
    )
    retriever = CodebaseRetriever(
        PathJail(sample_repo), embedder=LocalHashEmbedder(), reranker=reranker, db_path=":memory:"
    )
    try:
        result = retriever.retrieve("apply_discount", top_k=2)
        assert captured[0]["model"] == "typesafe/jev-1.14"
        q0 = captured[0]["questions"]["c_0"]
        assert q0["type"] == "noul"
        assert set(q0["criteria"].keys()) == {"true", "false"}
        assert result.telemetry["used_jev"] is True
        assert len(result.hits) == 1
    finally:
        retriever.close()
        http.close()

    # HTTP error exposes status code + detail in telemetry and falls back cleanly to RRF
    err_http = httpx.Client(
        transport=httpx.MockTransport(
            lambda req: httpx.Response(400, json={"error": {"message": "bad payload"}})
        )
    )
    err_reranker = TypeSafeJevReranker(
        "typesafe/jev-1.14",
        api_key="or-unified-key",
        url="https://openrouter.ai/api/v1/systemone",
        http_client=err_http,
    )
    err_retriever = CodebaseRetriever(
        PathJail(sample_repo), embedder=LocalHashEmbedder(), reranker=err_reranker, db_path=":memory:"
    )
    try:
        fallback = err_retriever.retrieve("apply_discount", top_k=2)
        assert fallback.telemetry["used_jev"] is False
        assert "HTTPStatusError(400)" in fallback.telemetry["fallback_reason"]
        assert "bad payload" in fallback.telemetry["fallback_reason"]
        assert len(fallback.hits) >= 1
    finally:
        err_retriever.close()
        err_http.close()


def test_uc02_offline_eval_suite_passes():
    report = run_uc02_eval(mode="offline")
    assert report["status"] == "PASS"
    assert report["metrics"]["recall_at_5"] >= 0.8
    assert report["metrics"]["citation_validity_rate"] == 1.0
    assert report["metrics"]["cases_passed"] == 5


def test_uc02_working_set_reads_fresh_and_populates_initial_evidence(sample_repo: Path):
    (sample_repo / ".env").write_text("API_KEY=secret-uc2-canary\n", encoding="utf-8")
    (sample_repo.parent / "escape.py").write_text("ESCAPE_MARKER = 1\n", encoding="utf-8")
    target = sample_repo / "src" / "shop" / "discounts.py"
    target.write_text(target.read_text(encoding="utf-8") + "\n# FRESH_DISK_LINE\n", encoding="utf-8")

    # First attempt cites an uninspected file outside working_set -> rejected;
    # second attempt cites discounts.py from working_set without calling read_file -> passes!
    llm = FakeLLM([
        reply_tools(
            tool_call(
                "submit_answer",
                found=True,
                answer="Xem src/shop/cart.py:L1-L3",
                citations=[{"path": "src/shop/cart.py", "start_line": 1, "end_line": 3}],
            )
        ),
        reply_tools(
            tool_call(
                "submit_answer",
                found=True,
                answer="Hàm `apply_discount` nằm tại `src/shop/discounts.py:L3-L6`.",
                citations=[{
                    "path": "src/shop/discounts.py",
                    "start_line": 3,
                    "end_line": 6,
                    "symbol": "apply_discount",
                }],
            )
        ),
    ])
    jail = PathJail(sample_repo)
    outcome = run_answer(
        "Hàm apply_discount nằm ở đâu?",
        AnswerDeps(
            llm=llm,
            jail=jail,
            tracer=Tracer(),
            embedder=LocalHashEmbedder(),
            db_path=":memory:",
            working_set_files=["src/shop/discounts.py", ".env", "../escape.py"],
        ),
    )
    assert outcome.status == "success" and outcome.valid_citations is True
    assert outcome.totals.tool_calls == 0  # Không cần gọi read_file cho file trong working_set
    first_prompt = llm.calls[0].messages[1].content
    assert "<working_set " in first_prompt and "FRESH_DISK_LINE" in first_prompt
    assert "secret-uc2-canary" not in first_prompt and "ESCAPE_MARKER" not in first_prompt


def test_validate_citations_ast_accepts_long_method_body_and_blocks_outside_or_fake(tmp_path: Path):
    src = tmp_path / "calc.py"
    src.write_text(
        "class Order:\n"
        "    def compute(self, items):\n"
        "        total = 0\n"
        "        for x in items:\n"
        "            total += x\n"
        "        return total\n"
        "\n"
        "def unrelated():\n"
        "    return 42\n",
        encoding="utf-8",
    )
    jail = PathJail(tmp_path)

    # Lines 4-6 are inside Order.compute body and do not mention 'compute' or 'Order'
    ok_answer = CodebaseAnswer(
        found=True,
        answer="Xem vòng lặp tại `calc.py:L4-L6`.",
        citations=[Citation(path="calc.py", start_line=4, end_line=6, symbol="Order.compute")],
    )
    assert validate_citations(ok_answer, jail) == []

    # Plain method name also accepted when lines fall inside its body
    ok_plain = CodebaseAnswer(
        found=True,
        answer="Xem `calc.py:L4-L6`.",
        citations=[Citation(path="calc.py", start_line=4, end_line=6, symbol="compute")],
    )
    assert validate_citations(ok_plain, jail) == []

    # Outside method range (lines 8-9 belong to unrelated) -> rejected
    out_of_range = CodebaseAnswer(
        found=True,
        answer="Xem `calc.py:L8-L9`.",
        citations=[Citation(path="calc.py", start_line=8, end_line=9, symbol="Order.compute")],
    )
    assert any("Order.compute" in err for err in validate_citations(out_of_range, jail))

    # Nonexistent / wrong class symbol -> rejected
    fake_symbol = CodebaseAnswer(
        found=True,
        answer="Xem `calc.py:L4-L6`.",
        citations=[Citation(path="calc.py", start_line=4, end_line=6, symbol="Ghost.compute")],
    )
    assert any("Ghost.compute" in err for err in validate_citations(fake_symbol, jail))


def test_triage_hints_reach_uc2_prompt_and_preloaded_rag_code_is_citable(sample_repo: Path):
    from harness.schemas import IssueInput
    from harness.workflows import TriageDeps, run_triage

    # UC1 finds src/shop/discounts.py via search_code and routes to UC2;
    # UC2 receives triage_hints plus the RAG code (read from disk with line numbers),
    # so it can cite immediately without another read_file round trip.
    llm = FakeLLM([
        reply_tools(tool_call("search_code", pattern="def apply_discount")),
        reply_tools(
            tool_call(
                "submit_ticket",
                type="question",
                priority="P3",
                priority_reason="Câu hỏi về mã nguồn.",
                summary="Tìm hàm apply_discount.",
                affected_files=["src/shop/discounts.py"],
                reproduction_steps=[],
                acceptance_criteria=["Chỉ ra file và dòng của apply_discount."],
                missing_info=[],
                clarifying_questions=[],
            )
        ),
        reply_tools(
            tool_call(
                "submit_answer",
                found=True,
                answer="Hàm `apply_discount` tại `src/shop/discounts.py:L3-L6`.",
                citations=[{
                    "path": "src/shop/discounts.py",
                    "start_line": 3,
                    "end_line": 6,
                    "symbol": "apply_discount",
                }],
            )
        ),
    ])
    jail = PathJail(sample_repo)
    tracer = Tracer()
    out = run_triage(
        IssueInput(title="Hàm apply_discount ở đâu?", body="Hàm apply_discount ở đâu?"),
        TriageDeps(
            llm,
            jail,
            tracer,
            use_ripgrep=False,
            answer_deps=AnswerDeps(
                llm=llm,
                jail=jail,
                tracer=tracer,
                embedder=LocalHashEmbedder(),
                db_path=":memory:",
                use_ripgrep=False,
            ),
        ),
    )
    assert out.status == "success" and out.answer and out.answer.valid_citations
    # UC2 first call prompt includes triage hints from UC1
    uc2_prompt = llm.calls[2].messages[1].content
    assert "Manh mối từ UC1" in uc2_prompt
    assert "src/shop/discounts.py:" in uc2_prompt
    assert "Tiêu chí:" not in uc2_prompt
    assert '<rag_code path="src/shop/discounts.py"' in uc2_prompt
    assert len(llm.calls) == 3  # UC2 answered in a single LLM call


def test_query_rewrite_fts_phrases_weighted_rrf_and_fallback(sample_repo: Path):
    from harness.llm.fake import reply
    from harness.rag.store import _build_fts_query

    # FTS preserves quoted phrases and keeps words like "did"/"you" (no stopword deletion)
    fts = _build_fts_query('unknown long option "Did you mean" parser apply_discount')
    assert '"did you mean"' in fts
    assert '"did"' in fts and '"you"' in fts and '"mean"' in fts
    assert '"apply_discount"' in fts and '"discount"' in fts

    # Query rewrite trusts the LLM's rewritten query (no force-appending illustrative examples),
    # traces rag.query_rewritten, merges via weighted RRF, and keeps original Vietnamese question for QA
    vn_question = "Khi gõ nhầm --cat thay vì --count thì apply_discount báo 'Did you mean --count?' ở đâu?"
    llm = FakeLLM([
        reply('unknown long option "Did you mean" apply_discount'),
        reply_tools(tool_call("read_file", path="src/shop/discounts.py")),
        reply_tools(
            tool_call(
                "submit_answer",
                found=True,
                answer="Xem `src/shop/discounts.py:L3-L6`.",
                citations=[{
                    "path": "src/shop/discounts.py",
                    "start_line": 3,
                    "end_line": 6,
                    "symbol": "apply_discount",
                }],
            )
        ),
    ])
    tracer = Tracer()
    out = run_answer(
        vn_question,
        AnswerDeps(
            llm=llm,
            jail=PathJail(sample_repo),
            tracer=tracer,
            db_path=":memory:",
            rewrite_query=True,
        ),
    )
    assert out.status == "success" and out.valid_citations
    rewritten_events = [e for e in tracer.events if e["kind"] == "rag.query_rewritten"]
    assert len(rewritten_events) == 1
    rewritten = rewritten_events[0]["rewritten"]
    assert rewritten == 'unknown long option "Did you mean" apply_discount'
    assert "--cat" not in rewritten
    # Agent still receives the original Vietnamese question
    assert vn_question in llm.calls[1].messages[1].content

    # Retriever downweights tests/ when the question does not ask about tests
    (sample_repo / "tests").mkdir(exist_ok=True)
    (sample_repo / "tests" / "test_discounts.py").write_text(
        "def test_apply_discount_behavior():\n"
        "    # apply_discount percent off check\n"
        "    assert True\n",
        encoding="utf-8",
    )
    retriever = CodebaseRetriever(PathJail(sample_repo), db_path=":memory:")
    try:
        res = retriever.retrieve("apply_discount percent off", top_k=3)
        assert res.hits[0].chunk.file_path == "src/shop/discounts.py"
    finally:
        retriever.close()

    # When rewrite fails (raises exception), workflow falls back to original query without failing
    class FailingRewriteLLM(FakeLLM):
        def complete(self, messages, tools=None):
            if tools is None:
                raise RuntimeError("rewrite timeout")
            return super().complete(messages, tools)

    fallback_llm = FailingRewriteLLM([
        reply_tools(tool_call("read_file", path="src/shop/discounts.py")),
        reply_tools(
            tool_call(
                "submit_answer",
                found=True,
                answer="Xem `src/shop/discounts.py:L3-L6`.",
                citations=[{
                    "path": "src/shop/discounts.py",
                    "start_line": 3,
                    "end_line": 6,
                    "symbol": "apply_discount",
                }],
            )
        ),
    ])
    fallback_out = run_answer(
        "Hàm apply_discount ở đâu?",
        AnswerDeps(
            llm=fallback_llm,
            jail=PathJail(sample_repo),
            tracer=Tracer(),
            db_path=":memory:",
            rewrite_query=True,
        ),
    )
    assert fallback_out.status == "success" and fallback_out.valid_citations


def test_uc02_search_code_alone_cannot_bypass_read_file_citation_guard(sample_repo: Path):
    # No RAG code is preloaded (top_k=0) and only search_code matches discounts.py
    # -> submit_answer citing it MUST be rejected;
    # after calling read_file on discounts.py -> submit_answer MUST pass.
    citation = {
        "path": "src/shop/discounts.py",
        "start_line": 3,
        "end_line": 6,
        "symbol": "apply_discount",
    }
    llm = FakeLLM([
        reply_tools(tool_call("search_code", pattern="def apply_discount")),
        reply_tools(
            tool_call(
                "submit_answer",
                found=True,
                answer="Xem `src/shop/discounts.py:L3-L6`.",
                citations=[citation],
            )
        ),
        reply_tools(tool_call("read_file", path="src/shop/discounts.py")),
        reply_tools(
            tool_call(
                "submit_answer",
                found=True,
                answer="Xem `src/shop/discounts.py:L3-L6`.",
                citations=[citation],
            )
        ),
    ])
    out = run_answer(
        "Hàm apply_discount nằm ở đâu?",
        AnswerDeps(
            llm=llm,
            jail=PathJail(sample_repo),
            tracer=Tracer(),
            db_path=":memory:",
            use_ripgrep=False,
            top_k=0,
        ),
    )
    assert out.status == "success" and out.valid_citations is True
    # First submission after search_code only was rejected for lacking read_file
    assert "chưa được kiểm chứng bằng read_file" in llm.calls[2].messages[-1].content


def test_uc01_hints_feed_into_rag_candidates_without_bypassing_reranker(sample_repo: Path):
    from harness.workflows.answer import _parse_hint_locations

    locs = _parse_hint_locations([
        "src/shop/discounts.py:4 return amount * (1 - pct)",
        "src\\shop\\discounts.py:4 duplicate normalized",
        "Tiêu chí: giải thích luồng tính giảm giá",
    ])
    assert locs == [("src/shop/discounts.py", 4)]

    # Inject exact chunk at (path, line) even when query has no keyword match with it,
    # and verify it still goes through the reranker (not hard-forced past reranker).
    seen_candidates: list[str] = []

    class CapturingReranker:
        name = "capturing"

        def rerank(self, query, candidates, *, top_k):
            seen_candidates[:] = [f"{c.chunk.file_path}:{c.chunk.symbol}" for c in candidates]
            # Prune cart.py if it was a wrong hint, keep discounts.py
            kept = [c for c in candidates if c.chunk.file_path == "src/shop/discounts.py"]
            return kept[:top_k], {"used_capturing": True}

    retriever = CodebaseRetriever(
        PathJail(sample_repo),
        embedder=LocalHashEmbedder(),
        reranker=CapturingReranker(),
        db_path=":memory:",
    )
    try:
        res = retriever.retrieve(
            "unrelated_token_xyz",
            hint_files=["src/shop/discounts.py"],
            hint_locations=[("src/shop/discounts.py", 4), ("src/shop/cart.py", 2)],
            top_k=5,
        )
        assert "src/shop/discounts.py:apply_discount" in seen_candidates
        assert "src/shop/cart.py:Cart.add_item" in seen_candidates
        assert [h.chunk.file_path for h in res.hits] == ["src/shop/discounts.py"]
    finally:
        retriever.close()








def test_load_retrieval_snippets_reads_disk_skips_denied_and_redacts(tmp_path: Path):
    from types import SimpleNamespace

    from harness.agents.codebase_qa import load_retrieval_snippets

    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "app.py").write_text(
        'API_KEY = "sk-live-123"\n\ndef run():\n    return 1\n', encoding="utf-8"
    )
    (tmp_path / ".env").write_text("TOKEN=abc\n", encoding="utf-8")

    def hit(path: str, start: int, end: int):
        return SimpleNamespace(chunk=SimpleNamespace(file_path=path, start_line=start, end_line=end))

    retrieval = SimpleNamespace(hits=[
        hit(".env", 1, 1), hit("src/app.py", 1, 99), hit("src/app.py", 1, 99), hit("../x.py", 1, 2),
    ])
    block, evidence = load_retrieval_snippets(PathJail(tmp_path), retrieval)
    assert set(evidence) == {"src/app.py"}
    assert block.count('<rag_code path="src/app.py" lines="1-4">') == 1
    assert "    3\tdef run():" in block
    assert "sk-live-123" not in block and "TOKEN" not in block


def test_long_doc_is_split_under_embedding_limit() -> None:
    """Tài liệu .rst dài không có heading Markdown không được thành một đoạn vượt giới hạn API."""
    from harness.rag.chunker import MAX_CHUNK_CHARS, chunk_file

    lines = [f"Dòng {i}: " + "x" * 60 for i in range(1, 1201)]
    chunks = chunk_file("docs/tutorial.rst", "\n".join(lines))

    assert len(chunks) > 1
    assert all(len(c.content) <= MAX_CHUNK_CHARS for c in chunks)
    assert chunks[0].start_line == 1 and chunks[-1].end_line == 1200
    for prev, nxt in zip(chunks, chunks[1:], strict=False):
        assert nxt.start_line == prev.end_line + 1
    for c in chunks:  # số dòng khớp nội dung để trích dẫn đúng
        assert c.content.splitlines()[0] == lines[c.start_line - 1]
        assert c.content.splitlines()[-1] == lines[c.end_line - 1]
