"""Tool `ask_codebase`: chạy trọn workflow UC-02 của nhóm và trả về câu trả lời dạng chữ.

Client ngoài chỉ gửi câu hỏi; agent của nhóm tự RAG, tự read_file kiểm chứng và trả lời kèm
trích dẫn. Workflow chạy trực tiếp trên PathJail của server (không gọi vòng lại qua MCP).
"""

from __future__ import annotations

import hashlib
import threading
from pathlib import Path

from harness.safety.path_jail import PathJail
from harness.tracing import Tracer

from .service import AskRunner


def rag_db_path(project_root: Path, repo_root: Path) -> Path:
    """Cùng vị trí index RAG với web UI để dùng lại index đã có."""
    key = hashlib.sha256(str(repo_root.resolve()).encode("utf-8")).hexdigest()[:12]
    return project_root / "runs" / "rag" / f"{key}.sqlite3"


def build_rag_components(env_file: Path | None):
    from harness.llm.settings import rag_settings
    from harness.rag import (
        TYPESAFE_SYSTEMONE_URL,
        LocalHashEmbedder,
        NoopReranker,
        OpenAIDecisionsReranker,
        OpenAIEmbedder,
        TypeSafeJevReranker,
    )

    cfg = rag_settings(env_file=env_file)
    if cfg["embedding_provider"] in ("openrouter", "openai"):
        embedder = OpenAIEmbedder(
            cfg["embedding_model"],
            api_key=cfg["embedding_api_key"],
            base_url=cfg["embedding_base_url"],
        )
    else:
        embedder = LocalHashEmbedder()
    if cfg["reranker_provider"] == "typesafe":
        reranker = TypeSafeJevReranker(
            cfg["reranker_model"],
            api_key=cfg["reranker_api_key"],
            url=cfg.get("reranker_base_url") or TYPESAFE_SYSTEMONE_URL,
        )
    elif cfg["reranker_provider"] == "openai":
        reranker = OpenAIDecisionsReranker(cfg["reranker_model"], api_key=cfg["reranker_api_key"])
    else:
        reranker = NoopReranker()
    return embedder, reranker


def make_ask_runner(
    repo_root: Path, *, tracer: Tracer, project_root: Path, env_file: Path | None = None
) -> AskRunner:
    from harness.llm import create_llm_client
    from harness.workflows.answer import AnswerDeps, run_answer

    llm = create_llm_client(env_file=env_file)  # lỗi cấu hình thì báo ngay lúc khởi động
    jail = PathJail(repo_root)
    lock = threading.Lock()  # mỗi lúc chỉ một câu hỏi, tránh dồn token

    def ask(question: str, stop: threading.Event) -> str:
        with lock:
            embedder, reranker = build_rag_components(env_file)
            deps = AnswerDeps(
                llm=llm,
                jail=jail,
                tracer=tracer,
                embedder=embedder,
                reranker=reranker,
                db_path=rag_db_path(project_root, repo_root),
                stop_event=stop,
            )
            outcome = run_answer(question, deps)
        if outcome.status != "success" or outcome.answer is None:
            raise RuntimeError(outcome.error or outcome.message or outcome.status)
        answer = outcome.answer
        lines = [answer.answer.strip()]
        if answer.citations:
            lines.append("\nTrích dẫn:")
            lines += [
                f"- {c.path}:L{c.start_line}-L{c.end_line}" + (f" ({c.symbol})" if c.symbol else "")
                for c in answer.citations
            ]
        totals = outcome.totals
        lines.append(
            f"\n[agent UC-02: {totals.llm_calls} lần gọi LLM, {totals.tool_calls} lần gọi tool]"
        )
        return "\n".join(lines)

    return ask
