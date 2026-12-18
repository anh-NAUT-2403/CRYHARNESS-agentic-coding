"""UC-02 read-only Codebase Q&A agent backed by AgentLoop and deterministic citation checks."""

from __future__ import annotations

from collections.abc import Sequence
from threading import Event

from harness.agents.hints import load_line_windows
from harness.agents.loop import AgentLoop, AgentRun, LoopLimits
from harness.cancellation import check_stop
from harness.llm import LLMClient
from harness.llm.budgets import (
    CODE_OUTPUT_RETRY_TOKENS,
    QA_OUTPUT_TOKENS,
    model_compact_limit,
    model_input_limit,
    model_loop_budget,
    with_output_budget,
)
from harness.llm.context import ContextSources
from harness.prompts import load_messages
from harness.rag.retriever import CodebaseRetriever, RetrievalResult
from harness.safety import PathJail, ToolPolicy, redact_secret_values
from harness.schemas.qa import CodebaseAnswer, validate_citations
from harness.tools import ToolRegistry, qa_registry
from harness.tracing import Tracer

OUTPUT_TOOL = "submit_answer"
MAX_QA_TOOL_CALLS = 6
MAX_RAG_SNIPPETS = 5
MAX_SNIPPET_LINES = 80
MAX_SNIPPET_CHARS = 12_000  # ~3k token: đủ cho 5 đoạn code, rẻ hơn nhiều so với vài vòng read_file


def _collect_read_files(inspected: dict[str, str] | set[str]) -> set[str]:
    if isinstance(inspected, dict):
        return {
            path
            for path, value in inspected.items()
            if not str(value).startswith("search_code:")
        }
    return set(inspected)


def load_retrieval_snippets(
    jail: PathJail,
    retrieval: RetrievalResult,
    *,
    max_items: int = MAX_RAG_SNIPPETS,
    max_lines: int = MAX_SNIPPET_LINES,
    max_chars: int = MAX_SNIPPET_CHARS,
) -> tuple[str, dict[str, str]]:
    """Đọc lại từ đĩa (qua PathJail) đúng các đoạn RAG tìm được, kèm số dòng.

    Model trích dẫn được ngay mà không phải gọi read_file lại; validate_citations vẫn
    kiểm từng trích dẫn với file thật nên không giảm độ an toàn.
    """
    windows = [
        (hit.chunk.file_path, hit.chunk.start_line, hit.chunk.end_line)
        for hit in retrieval.hits[:max_items]
    ]
    return load_line_windows(
        jail, windows, max_lines=max_lines, max_chars=max_chars, label="rag_code"
    )


def run_codebase_qa(
    question: str,
    *,
    llm: LLMClient,
    jail: PathJail,
    retriever: CodebaseRetriever,
    retrieval: RetrievalResult,
    tracer: Tracer,
    limits: LoopLimits | None = None,
    use_ripgrep: bool = True,
    hint_files: Sequence[str] = (),
    triage_hints: Sequence[str] = (),
    working_set: str = "",
    initial_evidence: dict[str, str] | None = None,
    stop_event: Event | None = None,
    tools: ToolRegistry | None = None,
) -> AgentRun[CodebaseAnswer]:
    """Run the read-only Q&A agent using RAG locator hints + mandatory read_file verification.

    `tools` cho phép thay registry mặc định, ví dụ registry gọi tool qua MCP (UC-11).
    """
    prompts = load_messages("uc02.yaml")
    if tools is None:
        tools = qa_registry(jail, retriever, use_ripgrep=use_ripgrep)
    policy = ToolPolicy(set(tools.names), max_tool_calls=MAX_QA_TOOL_CALLS)

    def validate_output(answer: CodebaseAnswer, inspected: dict[str, str] | set[str]) -> None:
        read_files = _collect_read_files(inspected)
        errors = validate_citations(answer, jail, inspected_files=read_files)
        if errors:
            raise ValueError(
                "Trích dẫn chưa hợp lệ — hãy dùng read_file kiểm chứng lại và sửa:\n- "
                + "\n- ".join(errors)
            )

    snippets, snippet_evidence = load_retrieval_snippets(jail, retrieval)
    evidence = {**snippet_evidence, **(initial_evidence or {})}

    model_name = getattr(llm, "model", None)
    loop = AgentLoop(
        llm=with_output_budget(
            llm,
            initial=QA_OUTPUT_TOKENS,
            retry=CODE_OUTPUT_RETRY_TOKENS,
            tracer=tracer,
            stop=stop_event,
        ),
        tools=tools,
        policy=policy,
        output_model=CodebaseAnswer,
        output_tool_name=OUTPUT_TOOL,
        output_tool_description=(
            "Nộp câu trả lời codebase cuối cùng kèm danh sách trích dẫn đã đọc và kiểm chứng."
        ),
        output_validator=validate_output,
        initial_evidence=evidence,
        tracer=tracer,
        limits=limits or LoopLimits(
            max_steps=MAX_QA_TOOL_CALLS, max_repairs=2, max_tokens=model_loop_budget(model_name),
        ),
        output_limit_retries=1,
        extra_error_steps=1,
        compact_at_tokens=model_compact_limit(model_name),
        max_input_tokens=model_input_limit(model_name, 2 * QA_OUTPUT_TOKENS),
        action_guard=lambda: check_stop(stop_event),
    )

    retriever_meta = f"embedder={retrieval.embedder_name}, reranker={retrieval.reranker_name}"
    rag_hints = redact_secret_values(retrieval.format_hints(max_items=5))
    if triage_hints:
        hints_block = "\n".join(f"- {redact_secret_values(h)}" for h in triage_hints)
        rag_hints = f"Manh mối từ UC1 (cần read_file để kiểm chứng trước khi trích dẫn):\n{hints_block}\n{rag_hints}"
    if hint_files:
        files_line = ", ".join(redact_secret_values(f) for f in hint_files)
        rag_hints = f"File liên quan đã xác nhận từ UC1: {files_line}\n{rag_hints}"
    user_prompt = prompts["user_template"].format(
        question=redact_secret_values(question.strip()),
        retriever_meta=retriever_meta,
        rag_hints=rag_hints,
        rag_code=snippets or "(Không có đoạn code nào được nạp sẵn; hãy tự read_file.)",
    )
    if working_set:
        user_prompt = f"{working_set}\n\n{user_prompt}"
    return loop.run(
        prompts["system_prompt"],
        user_prompt,
        context_sources=ContextSources(
            chat=len(question), files=len(rag_hints) + len(snippets) + len(working_set),
        ),
    )
