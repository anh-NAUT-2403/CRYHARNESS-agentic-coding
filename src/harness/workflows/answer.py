"""UC-02 workflow: Codebase Q&A with incremental Hybrid RAG, query rewrite, Decisions rerank, and citation check.

    sanitize -> rewrite_query -> retrieve -> answer_qa -> validate -> finalize
                                                 |
                                                 +-> fail
"""

from __future__ import annotations

import re
from copy import copy
from dataclasses import dataclass, field
from pathlib import Path
from threading import Event
from typing import Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph

from harness.agents.codebase_qa import run_codebase_qa
from harness.agents.hints import load_working_set
from harness.agents.loop import LoopError, LoopLimits
from harness.cancellation import check_stop, stoppable_client
from harness.llm import LLMClient, LLMError, Message
from harness.llm.fake import FakeLLM
from harness.rag.embedder import Embedder
from harness.rag.reranker import Reranker
from harness.rag.retriever import CodebaseRetriever, RetrievalResult
from harness.safety import PathJail, redact_secret_values, scan
from harness.schemas.qa import CodebaseAnswer, validate_citations
from harness.tracing import Totals, Tracer

AnswerStatus = Literal["success", "error", "stopped"]
MAX_QUESTION_CHARS = 8_000
REWRITE_MAX_TOKENS = 100
_REWRITE_SYSTEM_PROMPT = (
    "Rewrite the developer's question into a concise English code-search query "
    "(5 to 12 keywords or short phrases; return ONLY the query string, no explanation). "
    "Keep all real technical terms: function/class/method/variable names (snake_case, CamelCase), "
    "file paths, error/exception concepts, real CLI flags being asked about, and exact core "
    "error message phrases in double quotes (e.g. \"Did you mean\" without illustrative arguments). "
    "Drop conversational filler, meta question words (file, class, function, flow, how, where, which), "
    "and hypothetical/illustrative example values (e.g. 'for example --cat instead of --count')."
)


def rewrite_search_query(
    question: str, llm: LLMClient, *, stop_event: Event | None = None
) -> str:
    """Rewrite a natural-language question into an English code-search query (best-effort)."""
    client: Any = llm
    if hasattr(llm, "max_tokens"):
        scoped = copy(llm)
        scoped.max_tokens = REWRITE_MAX_TOKENS
        if hasattr(scoped, "reasoning_effort"):
            scoped.reasoning_effort = "none"
        client = stoppable_client(scoped, stop_event)
    try:
        resp = client.complete(
            [Message("system", _REWRITE_SYSTEM_PROMPT), Message("user", question[:1_500])],
            tools=None,
        )
        rewritten = " ".join((resp.message.content or "").split()).strip()
    except Exception:
        return ""
    return rewritten[:400]


@dataclass
class AnswerDeps:
    llm: LLMClient
    jail: PathJail
    tracer: Tracer
    retriever: CodebaseRetriever | None = None
    embedder: Embedder | None = None
    reranker: Reranker | None = None
    db_path: str | Path | None = None
    limits: LoopLimits | None = None
    use_ripgrep: bool = True
    top_k: int = 5
    candidate_k: int = 36
    hint_files: list[str] = field(default_factory=list)
    triage_hints: list[str] = field(default_factory=list)
    working_set_files: list[str] = field(default_factory=list)
    rewrite_query: bool | None = None
    stop_event: Event | None = None
    # UC-11: agent gọi read_file/search_code/list_dir qua MCP server `repo-tools` (scope read)
    use_mcp: bool = False
    mcp_client: Any = None


@dataclass
class AnswerOutcome:
    status: AnswerStatus
    message: str = ""
    answer: CodebaseAnswer | None = None
    retrieval: RetrievalResult | None = None
    valid_citations: bool = False
    citation_errors: list[str] = field(default_factory=list)
    error: str | None = None
    run_id: str = ""
    trace_path: Path | None = None
    totals: Totals = field(default_factory=Totals)


class AnswerState(TypedDict, total=False):
    question: str
    sanitized_question: str
    rewritten_query: str
    injection_rules: list[str]
    retrieval: RetrievalResult
    answer: CodebaseAnswer
    inspected_files: set[str]
    citation_errors: list[str]
    error: str
    outcome: AnswerOutcome


_HINT_LOCATION_RE = re.compile(r"^([^\s:][^:]*):(\d+)\b")


def _parse_hint_locations(hints: list[str]) -> list[tuple[str, int]]:
    locations: list[tuple[str, int]] = []
    for item in hints:
        match = _HINT_LOCATION_RE.match(item.strip())
        if not match:
            continue
        loc = (match.group(1).replace("\\", "/"), int(match.group(2)))
        if loc not in locations:
            locations.append(loc)
    return locations


def build_answer_graph(deps: AnswerDeps, retriever: CodebaseRetriever):
    """Compile the LangGraph workflow for UC-02."""
    tracer = deps.tracer

    def traced(name: str, fn):
        def wrapped(state: AnswerState) -> dict[str, Any]:
            with tracer.span("node", name=name):
                return fn(state)

        return wrapped

    def sanitize(state: AnswerState) -> dict[str, Any]:
        check_stop(deps.stop_event)
        raw = state["question"].strip()
        if len(raw) > MAX_QUESTION_CHARS:
            raw = raw[:MAX_QUESTION_CHARS]
        hits = scan(raw)
        if hits:
            tracer.event("guard.injection_detected", rules=hits)
        return {
            "sanitized_question": redact_secret_values(raw),
            "injection_rules": hits,
        }

    def rewrite_query(state: AnswerState) -> dict[str, Any]:
        check_stop(deps.stop_event)
        enabled = (
            deps.rewrite_query
            if deps.rewrite_query is not None
            else not isinstance(deps.llm, FakeLLM)
        )
        if not enabled:
            return {"rewritten_query": ""}
        original = state["sanitized_question"]
        rewritten = redact_secret_values(
            rewrite_search_query(original, deps.llm, stop_event=deps.stop_event)
        )
        if rewritten:
            tracer.event("rag.query_rewritten", original=original[:200], rewritten=rewritten)
        return {"rewritten_query": rewritten}

    def retrieve(state: AnswerState) -> dict[str, Any]:
        check_stop(deps.stop_event)
        rewritten = state.get("rewritten_query", "")
        result = retriever.retrieve(
            state["sanitized_question"],
            extra_queries=[rewritten] if rewritten else (),
            hint_files=deps.hint_files,
            hint_locations=_parse_hint_locations(deps.triage_hints),
            top_k=deps.top_k,
            candidate_k=deps.candidate_k,
            auto_sync=True,
        )
        if result.sync_stats is not None:
            s = result.sync_stats
            tracer.event(
                "rag.sync",
                added=s.added,
                updated=s.updated,
                removed=s.removed,
                unchanged=s.unchanged,
                total_chunks=s.total_chunks,
                rebuilt=s.rebuilt,
            )
        tracer.event(
            "rag.retrieve",
            embedder=result.embedder_name,
            reranker=result.reranker_name,
            hits=[
                {
                    "path": h.chunk.file_path,
                    "symbol": h.chunk.symbol,
                    "lines": f"L{h.chunk.start_line}-L{h.chunk.end_line}",
                    "rrf": round(h.rrf_score, 5),
                    "rerank": round(h.rerank_score, 4) if h.rerank_score is not None else None,
                }
                for h in result.hits
            ],
            telemetry=result.telemetry,
        )
        return {"retrieval": result}

    def answer_qa(state: AnswerState) -> dict[str, Any]:
        check_stop(deps.stop_event)
        working_set_block, working_set_evidence = load_working_set(
            deps.jail, deps.working_set_files
        )
        try:
            run = run_codebase_qa(
                state["sanitized_question"],
                llm=deps.llm,
                jail=deps.jail,
                retriever=retriever,
                retrieval=state["retrieval"],
                tracer=tracer,
                limits=deps.limits,
                use_ripgrep=deps.use_ripgrep,
                hint_files=deps.hint_files,
                triage_hints=deps.triage_hints,
                working_set=working_set_block,
                initial_evidence=working_set_evidence,
                stop_event=deps.stop_event,
                tools=_mcp_tools(deps, retriever),
            )
        except (LoopError, LLMError) as exc:
            return {"error": f"{type(exc).__name__}: {exc}"}
        inspected = (
            set(run.inspected_files.keys())
            if isinstance(run.inspected_files, dict)
            else set(run.inspected_files)
        )
        return {"answer": run.output, "inspected_files": inspected}

    def validate(state: AnswerState) -> dict[str, Any]:
        answer = state["answer"]
        clean_answer = CodebaseAnswer(
            found=answer.found,
            answer=redact_secret_values(answer.answer),
            citations=answer.citations,
        )
        errors = validate_citations(clean_answer, deps.jail)
        tracer.event(
            "qa.citations_validated",
            found=clean_answer.found,
            valid=not errors,
            citation_count=len(clean_answer.citations),
            citations=[c.ref for c in clean_answer.citations],
            errors=errors,
        )
        if errors:
            return {
                "answer": clean_answer,
                "citation_errors": errors,
                "error": "CitationValidationError: " + "; ".join(errors),
            }
        return {"answer": clean_answer, "citation_errors": []}

    def finalize(state: AnswerState) -> dict[str, Any]:
        answer = state["answer"]
        return {
            "outcome": AnswerOutcome(
                status="success",
                message=answer.format_markdown(),
                answer=answer,
                retrieval=state.get("retrieval"),
                valid_citations=True,
                citation_errors=[],
            )
        }

    def fail(state: AnswerState) -> dict[str, Any]:
        return {
            "outcome": AnswerOutcome(
                status="error",
                message="Không thể trả lời câu hỏi về codebase với trích dẫn hợp lệ.",
                answer=state.get("answer"),
                retrieval=state.get("retrieval"),
                valid_citations=False,
                citation_errors=state.get("citation_errors", []),
                error=state.get("error", "unknown answer error"),
            )
        }

    graph = StateGraph(AnswerState)
    graph.add_node("sanitize", traced("sanitize", sanitize))
    graph.add_node("rewrite_query", traced("rewrite_query", rewrite_query))
    graph.add_node("retrieve", traced("retrieve", retrieve))
    graph.add_node("answer_qa", traced("answer_qa", answer_qa))
    graph.add_node("validate_citations", traced("validate_citations", validate))
    graph.add_node("finalize", traced("finalize", finalize))
    graph.add_node("fail", traced("fail", fail))

    graph.add_edge(START, "sanitize")
    graph.add_edge("sanitize", "rewrite_query")
    graph.add_edge("rewrite_query", "retrieve")
    graph.add_edge("retrieve", "answer_qa")
    graph.add_conditional_edges(
        "answer_qa", lambda s: "fail" if s.get("error") else "validate_citations"
    )
    graph.add_conditional_edges(
        "validate_citations", lambda s: "fail" if s.get("error") else "finalize"
    )
    graph.add_edge("finalize", END)
    graph.add_edge("fail", END)
    return graph.compile()


def _connect_mcp(deps: AnswerDeps):
    from harness.mcp.client import McpRepoClient

    run_id = f"{deps.tracer.run_id}-mcp"
    client = McpRepoClient(deps.jail.root, ["read"], client_label="uc02-agent", run_id=run_id)
    client.start()
    deps.tracer.event(
        "mcp.connect",
        server="repo-tools",
        scopes=["read"],
        tools=[t.name for t in client.tools],
        server_trace=f"runs/mcp/{run_id}.jsonl",
    )
    return client


def _mcp_tools(deps: AnswerDeps, retriever: CodebaseRetriever):
    if deps.mcp_client is None:
        return None
    from harness.mcp.client import qa_registry_via_mcp

    return qa_registry_via_mcp(deps.mcp_client, retriever)


def run_answer(question: str, deps: AnswerDeps) -> AnswerOutcome:
    """Execute the UC-02 Codebase Q&A workflow end-to-end."""
    tracer = deps.tracer
    owns_retriever = deps.retriever is None
    retriever = deps.retriever or CodebaseRetriever(
        deps.jail,
        embedder=deps.embedder,
        reranker=deps.reranker,
        db_path=deps.db_path,
    )
    owns_mcp = deps.use_mcp and deps.mcp_client is None
    try:
        if owns_mcp:
            deps = copy(deps)
            deps.mcp_client = _connect_mcp(deps)
        app = build_answer_graph(deps, retriever)
        tracer.event("run.start", workflow="uc02_answer", question=question[:200])
        final_state = app.invoke({"question": question})
        outcome: AnswerOutcome = final_state["outcome"]
        outcome.run_id = tracer.run_id
        outcome.trace_path = tracer.path
        totals = tracer.totals()
        outcome.totals = totals
        tracer.event(
            "run.end",
            workflow="uc02_answer",
            status=outcome.status,
            found=outcome.answer.found if outcome.answer else False,
            valid_citations=outcome.valid_citations,
            citation_count=len(outcome.answer.citations) if outcome.answer else 0,
            error=outcome.error,
            llm_calls=totals.llm_calls,
            tool_calls=totals.tool_calls,
            input_tokens=totals.input_tokens,
            output_tokens=totals.output_tokens,
            cost_usd=totals.cost_usd,
        )
        return outcome
    finally:
        if owns_mcp and deps.mcp_client is not None:
            deps.mcp_client.close()
        if owns_retriever:
            retriever.close()
