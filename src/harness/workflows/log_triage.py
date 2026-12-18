"""UC-08 LangGraph workflow: CI/test failure log analysis (K2 skills/tools, K3 RAG, K4 context+memory).

    sanitize -> compress_log -> lookup_memory -> retrieve_rag -> analyze -> finalize
"""

from __future__ import annotations

import ast
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from threading import Event
from typing import Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph

from harness.agents.hints import load_line_windows
from harness.agents.loop import AgentLoop, LoopError, LoopLimits
from harness.cancellation import check_stop
from harness.llm import LLMClient, LLMError
from harness.llm.budgets import (
    DIAGNOSE_OUTPUT_TOKENS,
    model_compact_limit,
    model_input_limit,
    model_loop_budget,
)
from harness.llm.context import ContextSources
from harness.prompts import load_messages
from harness.rag.embedder import Embedder
from harness.rag.reranker import Reranker
from harness.rag.retriever import CodebaseRetriever, RetrievalResult
from harness.safety import (
    PathJail,
    PathViolation,
    ToolPolicy,
    redact_secret_values,
    scan,
    wrap_untrusted,
)
from harness.schemas.log_triage import FailureCategory, LogTriageReport, PastIncidentMatch
from harness.skills import load_skill
from harness.state.incident_store import DEFAULT_INCIDENT_DB_PATH, IncidentStore
from harness.state.log_compressor import CompressedLog, compress_ci_log
from harness.tools import qa_registry
from harness.tracing import Totals, Tracer

LogTriageStatus = Literal["success", "error", "stopped"]
_FLAKY_RERUN_TERMS = (
    "rerun", "re-run", "chạy lại", "repeat", "--count", "pytest", "isolate", "cô lập", "retry",
)


@dataclass
class LogTriageDeps:
    llm: LLMClient
    jail: PathJail
    tracer: Tracer
    project_root: str | Path = field(default_factory=lambda: Path(__file__).resolve().parents[3])
    retriever: CodebaseRetriever | None = None
    embedder: Embedder | None = None
    reranker: Reranker | None = None
    rag_db_path: str | Path | None = None
    incident_db_path: str | Path = DEFAULT_INCIDENT_DB_PATH
    limits: LoopLimits | None = None
    use_ripgrep: bool = True
    max_log_chars: int = 6_000
    top_k: int = 5
    save_to_memory: bool = True
    stop_event: Event | None = None


@dataclass
class LogTriageOutcome:
    status: LogTriageStatus
    message: str = ""
    report: LogTriageReport | None = None
    compressed: CompressedLog | None = None
    past_matches: list[PastIncidentMatch] = field(default_factory=list)
    retrieval: RetrievalResult | None = None
    incident_id: int | None = None
    error: str | None = None
    run_id: str = ""
    trace_path: Path | None = None
    totals: Totals = field(default_factory=Totals)


class LogTriageState(TypedDict, total=False):
    raw_log: str
    sanitized_log: str
    injection_rules: list[str]
    compressed: CompressedLog
    past_matches: list[PastIncidentMatch]
    retrieval: RetrievalResult | None
    rag_hints: str
    report: LogTriageReport
    incident_id: int | None
    error: str
    outcome: LogTriageOutcome


def build_log_triage_graph(
    deps: LogTriageDeps,
    retriever: CodebaseRetriever,
    incidents: IncidentStore,
):
    """Compile the LangGraph workflow for UC-08."""
    tracer = deps.tracer

    def traced(name: str, fn):
        def wrapped(state: LogTriageState) -> dict[str, Any]:
            with tracer.span("node", name=f"log_triage.{name}"):
                return fn(state)

        return wrapped

    def sanitize(state: LogTriageState) -> dict[str, Any]:
        check_stop(deps.stop_event)
        raw = state["raw_log"]
        hits = scan(raw[:16_000])
        if hits:
            tracer.event("guard.injection_detected", rules=hits)
        return {
            "sanitized_log": redact_secret_values(raw),
            "injection_rules": hits,
        }

    def compress_log(state: LogTriageState) -> dict[str, Any]:
        check_stop(deps.stop_event)
        compressed = compress_ci_log(state["sanitized_log"], max_chars=deps.max_log_chars)
        tracer.event(
            "log_triage.compressed",
            original_lines=compressed.original_lines,
            kept_lines=compressed.kept_lines,
            original_chars=compressed.original_chars,
            kept_chars=compressed.kept_chars,
            was_truncated=compressed.was_truncated,
            error_signature=compressed.error_signature,
        )
        return {"compressed": compressed}

    def lookup_memory(state: LogTriageState) -> dict[str, Any]:
        check_stop(deps.stop_event)
        comp = state["compressed"]
        matches = incidents.find_similar(
            comp.error_signature, comp.extracted_keywords, limit=3
        )
        tracer.event(
            "log_triage.memory_lookup",
            matches=len(matches),
            error_signature=comp.error_signature,
        )
        return {"past_matches": matches}

    def retrieve_rag(state: LogTriageState) -> dict[str, Any]:
        check_stop(deps.stop_event)
        comp = state["compressed"]
        query = " ".join([
            comp.error_signature,
            *comp.extracted_files[:4],
            *comp.extracted_keywords[:8],
        ]).strip()
        try:
            result = retriever.retrieve(query, top_k=deps.top_k, auto_sync=True)
            hints = result.format_hints(max_items=deps.top_k) if result.hits else ""
            tracer.event("log_triage.rag_retrieve", hits=len(result.hits))
            return {"retrieval": result, "rag_hints": hints}
        except Exception as exc:
            tracer.event("rag.error", stage="log_triage", error=type(exc).__name__)
            return {"retrieval": None, "rag_hints": ""}

    def analyze(state: LogTriageState) -> dict[str, Any]:
        check_stop(deps.stop_event)
        comp = state["compressed"]
        past = state.get("past_matches", [])
        rag_hints = state.get("rag_hints", "")
        prompts = load_messages("uc08.yaml")
        skill = load_skill(deps.project_root, "bug-triage")
        tracer.event("skill.load", name="bug-triage", path="skills/bug-triage/SKILL.md")

        tools = qa_registry(deps.jail, retriever, use_ripgrep=deps.use_ripgrep)
        policy = ToolPolicy(set(tools.names), max_tool_calls=12)

        def validate_report(report: LogTriageReport, inspected: dict[str, str]) -> None:
            unread = unread_affected_files(report, inspected, comp)
            if unread:
                raise ValueError(
                    "affected_files chỉ được nêu tệp đã đọc (read_file/mã nạp sẵn) hoặc có trong "
                    f"log. Chưa đọc: {', '.join(unread)}. Hãy read_file tệp đó trước khi kết luận, "
                    "hoặc bỏ nó khỏi báo cáo."
                )
            _reject_placeholder_report(report, comp.text)
            for rel in [*report.affected_files, *(f for g in report.other_groups for f in g.affected_files)]:
                try:
                    resolved = deps.jail.resolve(rel)
                except PathViolation as exc:
                    raise ValueError(f"Đường dẫn ngoài workspace: {rel}") from exc
                if not resolved.is_file():
                    raise ValueError(f"Tệp không tồn tại trong repo: {rel}")
            if report.category == FailureCategory.FLAKY_TEST:
                combined = f"{report.recommended_action} {report.rerun_command or ''}".casefold()
                if not any(term in combined for term in _FLAKY_RERUN_TERMS):
                    raise ValueError(
                        "Với flaky_test, recommended_action hoặc rerun_command phải đề xuất "
                        "chạy lại có kiểm soát (ví dụ pytest --count / chạy cô lập) thay vì sửa code."
                    )

        # Nạp sẵn mã của các đoạn RAG tìm được (số dòng thật) để model ít phải read_file.
        retrieval = state.get("retrieval")
        windows = source_windows_for_failures(deps.jail, comp.text, retrieval)
        preloaded, preloaded_evidence = ("", {})
        if windows:
            preloaded, preloaded_evidence = load_line_windows(
                deps.jail, windows, max_lines=PRELOAD_MAX_LINES, max_chars=PRELOAD_CODE_CHARS,
                label="source_code",
            )
            if preloaded:
                tracer.event(
                    "log_triage.preloaded_code", chars=len(preloaded),
                    files=sorted({path.split(":", 1)[0] for path in preloaded_evidence}),
                )

        model_name = getattr(deps.llm, "model", None)
        loop = AgentLoop(
            llm=deps.llm,
            tools=tools,
            policy=policy,
            output_model=LogTriageReport,
            output_tool_name="submit_log_triage",
            output_tool_description=prompts["submit_tool"],
            tracer=tracer,
            limits=deps.limits or LoopLimits(
                max_steps=12, max_repairs=2, max_tokens=model_loop_budget(model_name),
            ),
            output_validator=validate_report,
            one_repair_per_turn=True,
            tool_budget_warning=3,
            prompt_overrides={
                key: prompts[key] for key in ("tool_budget_warning", "forced_submission")
            },
            initial_evidence=preloaded_evidence,
            compact_at_tokens=model_compact_limit(model_name),
            max_input_tokens=model_input_limit(model_name, 2 * DIAGNOSE_OUTPUT_TOKENS),
            action_guard=lambda: check_stop(deps.stop_event),
        )

        payload = {
            "error_signature": comp.error_signature,
            "log_stats": {
                "original_lines": comp.original_lines,
                "kept_lines": comp.kept_lines,
                "was_truncated": comp.was_truncated,
            },
            "extracted_files": comp.extracted_files,
            "compressed_log": comp.text,
            "past_matches": [m.model_dump(mode="json") for m in past],
        }
        parts = [wrap_untrusted(json.dumps(payload, ensure_ascii=False), label="ci_log_triage")]
        if rag_hints:
            parts.append(wrap_untrusted(rag_hints, label="rag_hints"))
        if preloaded:
            parts.append(prompts["preloaded_code_intro"])
            parts.append(preloaded)

        system = prompts["system"].format(skill=skill.strip())
        try:
            run = loop.run(
                system,
                "\n".join(parts),
                context_sources=ContextSources(
                    chat=len(comp.text),
                    files=len(rag_hints) + len(preloaded),
                    skill=len(skill.strip()),
                ),
            )
            report = run.output
            if past and not report.past_matches:
                report = report.model_copy(update={"past_matches": past})
            return {"report": report}
        except (LoopError, LLMError, ValueError) as exc:
            return {"error": f"{type(exc).__name__}: {exc}"}

    def finalize(state: LogTriageState) -> dict[str, Any]:
        if state.get("error") or state.get("report") is None:
            err = state.get("error") or "Không tạo được báo cáo phân tích log."
            return {
                "outcome": LogTriageOutcome(
                    status="error",
                    message=err,
                    compressed=state.get("compressed"),
                    past_matches=state.get("past_matches", []),
                    retrieval=state.get("retrieval"),
                    error=err,
                    run_id=tracer.run_id,
                    trace_path=tracer.path,
                    totals=tracer.totals(),
                )
            }
        report = state["report"]
        comp = state["compressed"]
        incident_id = None
        if deps.save_to_memory:
            incident_id = incidents.record(report, comp.extracted_keywords)
            tracer.event("log_triage.memory_saved", incident_id=incident_id)
        return {
            "incident_id": incident_id,
            "outcome": LogTriageOutcome(
                status="success",
                message=f"[{report.category.value}] {report.root_cause}",
                report=report,
                compressed=comp,
                past_matches=state.get("past_matches", []),
                retrieval=state.get("retrieval"),
                incident_id=incident_id,
                run_id=tracer.run_id,
                trace_path=tracer.path,
                totals=tracer.totals(),
            ),
        }

    graph = StateGraph(LogTriageState)
    graph.add_node("sanitize", traced("sanitize", sanitize))
    graph.add_node("compress_log", traced("compress_log", compress_log))
    graph.add_node("lookup_memory", traced("lookup_memory", lookup_memory))
    graph.add_node("retrieve_rag", traced("retrieve_rag", retrieve_rag))
    graph.add_node("analyze", traced("analyze", analyze))
    graph.add_node("finalize", traced("finalize", finalize))
    graph.add_edge(START, "sanitize")
    graph.add_edge("sanitize", "compress_log")
    graph.add_edge("compress_log", "lookup_memory")
    graph.add_edge("lookup_memory", "retrieve_rag")
    graph.add_edge("retrieve_rag", "analyze")
    graph.add_edge("analyze", "finalize")
    graph.add_edge("finalize", END)
    return graph.compile()


PRELOAD_RAG_HITS = 5
PRELOAD_CODE_CHARS = 8_000
PRELOAD_MAX_LINES = 70
PRELOAD_MAX_SYMBOLS = 6
_FAILED_TEST_RE = re.compile(r"(?:FAILED|ERROR)\s+[\w./\\-]+\.py::(?:\w+::)?test_(\w+)")


# Thư mục không chứa mã nguồn của thư viện (test, tài liệu, môi trường ảo, bản build).
_NON_SOURCE_DIRS = {
    "test", "tests", "testing", "docs", "doc", "examples", "example",
    "venv", "env", "build", "dist", "site-packages", "node_modules", "__pycache__",
}


def _is_test_path(path: str) -> bool:
    """File test theo quy ước pytest: tests/ hoặc test/, test_*.py, *_test.py, conftest.py."""
    parts = path.replace("\\", "/").removeprefix("./").split("/")
    name = parts[-1]
    return (
        any(part in {"test", "tests"} for part in parts[:-1])
        or name.startswith("test_")
        or name.endswith("_test.py")
        or name == "conftest.py"
    )


def _source_definitions(jail: PathJail) -> dict[str, list[tuple[str, int, int]]]:
    """Map tên hàm/lớp/method → vị trí định nghĩa trong mã nguồn (không gồm test)."""
    defs: dict[str, list[tuple[str, int, int]]] = {}
    for root_name in ("src", "."):
        root = jail.root / root_name
        if not root.is_dir():
            continue
        # Quét cả cây: package nằm trong src/ (click), ở gốc (flask/) hoặc là một tệp (bottle.py).
        for path in root.rglob("*.py"):
            rel = path.relative_to(jail.root).as_posix()
            parts = rel.split("/")
            if _is_test_path(rel) or any(
                part.startswith(".") or part in _NON_SOURCE_DIRS for part in parts[:-1]
            ):
                continue
            try:
                jail.resolve(rel)
                tree = ast.parse(path.read_text(encoding="utf-8"))
            except (PathViolation, OSError, UnicodeError, SyntaxError, ValueError):
                continue
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    defs.setdefault(node.name.casefold(), []).append(
                        (rel, node.lineno, node.end_lineno or node.lineno)
                    )
        if defs:
            break
    return defs


def unread_affected_files(report: LogTriageReport, inspected: dict[str, str], comp: Any) -> list[str]:
    """Tệp trong báo cáo mà agent chưa đọc thật (search_code không tính) và không xuất hiện trong log."""
    read = {
        path.replace("\\", "/").removeprefix("./")
        for path, entry in inspected.items()
        if not str(entry).startswith("search_code:")
    }
    in_log = {f.replace("\\", "/") for f in getattr(comp, "extracted_files", [])}
    text = getattr(comp, "text", "")
    files = [*report.affected_files, *(f for g in report.other_groups for f in g.affected_files)]
    unread = []
    for raw in dict.fromkeys(files):
        rel = raw.replace("\\", "/").removeprefix("./")
        if rel not in read and rel not in in_log and rel not in text:
            unread.append(rel)
    return unread


def source_windows_for_failures(
    jail: PathJail, compressed_log: str, retrieval: Any = None
) -> list[tuple[str, int, int]]:
    """Vùng mã NGUỒN nên nạp sẵn: hàm trùng tên test fail, rồi kết quả RAG ngoài tests/.

    Log đã chứa nội dung test; thứ model cần là hàm sản phẩm mà test gọi tới
    (vd. `test_make_default_short_help` → `make_default_short_help` trong utils.py).
    """
    windows: list[tuple[str, int, int]] = []
    defs = _source_definitions(jail)
    for name in dict.fromkeys(m.casefold() for m in _FAILED_TEST_RE.findall(compressed_log)):
        candidates = [name]
        parts = name.split("_")
        candidates += ["_".join(parts[:k]) for k in range(len(parts) - 1, 0, -1)]
        for candidate in candidates:
            if len(candidate) >= 4 and candidate in defs:
                windows.extend(defs[candidate][:1])
                break
        if len(windows) >= PRELOAD_MAX_SYMBOLS:
            break
    if retrieval is not None:
        for hit in getattr(retrieval, "hits", [])[:PRELOAD_RAG_HITS]:
            chunk = hit.chunk
            if not _is_test_path(chunk.file_path):
                windows.append((chunk.file_path, chunk.start_line, chunk.end_line))
    return list(dict.fromkeys(windows))
_ENV_MARKERS = re.compile(
    r"ModuleNotFoundError|ImportError|No module named|DistributionNotFound|VersionConflict|"
    r"PackageNotFoundError|command not found|is not recognized|not installed|"
    r"requires? (?:python|version)|incompatible|environment variable|KeyError: '[A-Z0-9_]{3,}'|"
    r"OSError: \[Errno|PermissionError|ConnectionError|SSLError|pip(?:3)? install",
    re.IGNORECASE,
)
_PLACEHOLDER_VALUES = {"x", "xx", "placeholder", "todo", "tbd", "n/a", "na", "none", "...", "-"}
_MIN_TEXT = {"root_cause": 30, "recommended_action": 20, "error_signature": 8}


def _grounded(line: str, normalized_log: str) -> bool:
    snippet = " ".join(line.split())[:80]
    return bool(snippet) and snippet in normalized_log


def _reject_placeholder_report(report: LogTriageReport, compressed_log: str) -> None:
    """Chặn báo cáo điền giá trị giữ chỗ ("x", "placeholder") hoặc bằng chứng không có trong log."""
    problems = []
    for name, minimum in _MIN_TEXT.items():
        value = str(getattr(report, name)).strip()
        if value.casefold() in _PLACEHOLDER_VALUES or len(value) < minimum:
            problems.append(f"`{name}` quá ngắn hoặc là giá trị giữ chỗ ({value!r})")
    log = " ".join(compressed_log.split())
    grounded = [line for line in report.evidence_lines if _grounded(line, log)]
    if not grounded:
        problems.append("`evidence_lines` phải trích nguyên văn ít nhất một dòng lỗi từ `compressed_log`")
    if report.category == FailureCategory.ENVIRONMENT_DEPENDENCY and not _ENV_MARKERS.search(
        compressed_log
    ):
        problems.append(
            "`environment_dependency` cần dấu hiệu môi trường trong log (ModuleNotFoundError, "
            "ImportError, sai phiên bản, thiếu biến môi trường...) nhưng log không có; các "
            "AssertionError trên output là dấu hiệu `code_bug` hoặc `bad_test`"
        )
    if report.category in (FailureCategory.CODE_BUG, FailureCategory.BAD_TEST) and not (
        report.affected_files
    ):
        problems.append("`code_bug`/`bad_test` phải nêu `affected_files` (tệp mã hoặc test liên quan)")
    for index, group in enumerate(report.other_groups, start=1):
        if group.root_cause.strip().casefold() in _PLACEHOLDER_VALUES or len(
            group.root_cause.strip()
        ) < _MIN_TEXT["root_cause"]:
            problems.append(f"`other_groups[{index}].root_cause` quá ngắn hoặc là giá trị giữ chỗ")
        if not any(_grounded(line, log) for line in group.evidence_lines):
            problems.append(f"`other_groups[{index}].evidence_lines` phải trích nguyên văn từ log")
        if group.category == FailureCategory.ENVIRONMENT_DEPENDENCY and not _ENV_MARKERS.search(
            compressed_log
        ):
            problems.append(f"`other_groups[{index}]` chọn `environment_dependency` nhưng log không có dấu hiệu môi trường")
    if problems:
        raise ValueError(
            "Báo cáo chưa hợp lệ: " + "; ".join(problems) + ". Điền phân tích thật dựa trên "
            "log và mã đã đọc: nguyên nhân gốc cụ thể, chữ ký lỗi lấy từ dòng lỗi, đề xuất xử lý."
        )


def run_log_triage(raw_log: str, deps: LogTriageDeps) -> LogTriageOutcome:
    """Execute the UC-08 LangGraph workflow on a CI/pytest failure log."""
    deps.tracer.event("run.start", workflow="log_triage")
    owned_retriever = deps.retriever is None
    retriever = deps.retriever or CodebaseRetriever(
        deps.jail,
        embedder=deps.embedder,
        reranker=deps.reranker,
        db_path=deps.rag_db_path,
    )
    incidents = IncidentStore(deps.jail.root, deps.incident_db_path)
    try:
        graph = build_log_triage_graph(deps, retriever, incidents)
        final_state = graph.invoke({"raw_log": raw_log})
        outcome: LogTriageOutcome = final_state["outcome"]
    finally:
        if owned_retriever:
            retriever.close()
    deps.tracer.event(
        "run.end",
        workflow="log_triage",
        status=outcome.status,
        category=outcome.report.category.value if outcome.report else None,
        incident_id=outcome.incident_id,
    )
    return outcome
