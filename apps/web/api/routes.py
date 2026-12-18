"""UC1 configuration and chat endpoints with streamed, scrubbed traces."""

from __future__ import annotations

import asyncio
import functools
import hashlib
import logging
import os
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from threading import Event
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from fastapi.encoders import jsonable_encoder
from fastapi.responses import Response

from harness.agents import build_triager, build_user_prompt, load_agents_md, repo_overview
from harness.agents.bugfixer import TRIAGE_CODE_PREFIX
from harness.agents.triager import CHAT_SYSTEM_PROMPT
from harness.cancellation import OperationStopped, check_stop, wait_for_result
from harness.llm import LLMClient, LLMConfigError, Message, create_llm_client, llm_configuration
from harness.llm.budgets import model_context_window, model_loop_budget
from harness.llm.context import _serialized_size
from harness.llm.settings import rag_settings
from harness.rag import (
    TYPESAFE_SYSTEMONE_URL,
    LocalHashEmbedder,
    NoopReranker,
    OpenAIDecisionsReranker,
    OpenAIEmbedder,
    TypeSafeJevReranker,
)
from harness.safety import PathJail, PathViolation, wrap_untrusted
from harness.schemas import FailureCategory, IssueInput, IssueTicket, LogTriageReport
from harness.sandbox import RunnerError
from harness.state import looks_like_error_log
from harness.state.incident_store import IncidentStore
from harness.tools.fs import SKIP_DIRS
from harness.tracing import Tracer
from harness.tracing.tracer import JsonlSink, new_run_id
from harness.workflows import (
    AnswerDeps,
    BugfixDeps,
    BugfixLimits,
    LogTriageDeps,
    TriageDeps,
    run_bugfix,
    run_log_triage,
    run_triage,
)

from .context_files import convert_bytes_to_markdown, decode_base64_payload
from .folder_dialog import pick_folder
from .projects import browse_folders, local_folder, project_folder, require_local_host
from .schemas import (
    BugfixDecision,
    BugfixReviewChoice,
    ChatRequest,
    ContextUploadRequest,
    FolderRequest,
    LogTriageRequest,
    ProjectContextFileRequest,
    ReviewRequest,
)
from .streaming import scrub, stream_response
from .task_routes import register_task_routes
from .test_environment import prepare_test_image
from .workflow_review import code_review_payload, resolve_review, review_payload

logger = logging.getLogger(__name__)


_TEXT_FILE_SUFFIXES = frozenset(
    {".py", ".pyi", ".md", ".rst", ".txt", ".toml", ".cfg", ".ini", ".yaml", ".yml", ".json"}
)
_MAX_FILE_READ_CHARS = 24_000


@functools.lru_cache(maxsize=1)
def _static_chat_context_base() -> tuple[int, int, dict[str, int]]:
    jail = PathJail(Path(__file__).resolve().parent)
    triager = build_triager(None, jail, Tracer(), use_ripgrep=False, chat_turn=True)  # type: ignore[arg-type]
    specs = [triager._describe_tool(s) for s in triager.tools.specs()] + [triager._output_spec]
    empty_user = build_user_prompt(wrap_untrusted("Tiêu đề: \n\n", label="issue"), "", [], [])
    tools_chars = _serialized_size([], specs)
    system_chars = _serialized_size(
        [Message("system", CHAT_SYSTEM_PROMPT), Message("user", empty_user)],
        [],
    )
    skills_dir = Path(__file__).resolve().parents[3] / "skills"
    skills_chars: dict[str, int] = {}
    if skills_dir.is_dir():
        for child in skills_dir.iterdir():
            skill_md = child / "SKILL.md"
            if child.is_dir() and skill_md.is_file():
                try:
                    skills_chars[child.name] = len(skill_md.read_text(encoding="utf-8").strip())
                except OSError:
                    continue
    return system_chars, tools_chars, skills_chars


def _project_file_sizes(jail: PathJail, max_files: int = 500) -> dict[str, int]:
    sizes: dict[str, int] = {}

    def walk(directory: Path) -> None:
        if len(sizes) >= max_files:
            return
        try:
            children = sorted(directory.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
        except OSError:
            return
        for child in children:
            if len(sizes) >= max_files:
                return
            if child.name in SKIP_DIRS or child.is_symlink() or jail.is_denied(child):
                continue
            if child.is_dir():
                walk(child)
            elif child.suffix.lower() in _TEXT_FILE_SUFFIXES:
                try:
                    rel = jail.relative(child)
                    sizes[rel] = min(child.stat().st_size, _MAX_FILE_READ_CHARS)
                except OSError:
                    continue

    walk(jail.root)
    return sizes


@functools.lru_cache(maxsize=32)
def _cached_project_hint_chars(project_str: str, excluded: frozenset[str]) -> int:
    jail = PathJail(Path(project_str), excluded_paths=frozenset(Path(p) for p in excluded))
    return len(load_agents_md(jail)) + len(
        repo_overview(jail, max_lines=120, depth=3, include_symbols=True)
    )


def _chat_context_base(
    project: Path | None,
    runtime_paths: frozenset[Path],
    model: str | None = None,
    *,
    include_file_sizes: bool = False,
) -> dict[str, Any]:
    system_chars, tools_chars, skills_chars = _static_chat_context_base()
    files_chars = 0
    file_sizes: dict[str, int] = {}
    if project is not None and project.is_dir():
        try:
            files_chars = _cached_project_hint_chars(
                str(project.resolve()),
                frozenset(str(p) for p in runtime_paths),
            )
            if include_file_sizes:
                jail = PathJail(project, excluded_paths=runtime_paths)
                file_sizes = _project_file_sizes(jail)
        except Exception:
            files_chars = 0
    payload: dict[str, Any] = {
        "system_chars": system_chars,
        "tools_chars": tools_chars,
        "skill_chars": 0,
        "skills_chars": skills_chars,
        "files_chars": files_chars,
        "other_chars": tools_chars,
        "max_chat_chars": 20_000,
        "context_window_tokens": model_context_window(model),
        "loop_token_budget": model_loop_budget(model),
    }
    if include_file_sizes:
        payload["file_sizes"] = file_sizes
    return payload


def _with_triage_hints(
    issue: IssueInput, ticket: IssueTicket, evidence_ranges: list[str] | None = None
) -> IssueInput:
    """Attach verified UC1 file/repro hints so UC3/UC4 do not re-scan from scratch."""
    hints: list[str] = []
    if ticket.affected_files:
        hints.append("File liên quan (UC1): " + ", ".join(ticket.affected_files))
    if ticket.reproduction_steps:
        steps = "\n".join(f"- {step}" for step in ticket.reproduction_steps)
        hints.append(f"Bước tái hiện (UC1):\n{steps}")
    if evidence_ranges:
        hints.append(f"{TRIAGE_CODE_PREFIX} " + ", ".join(evidence_ranges))
    if not hints:
        return issue
    body = f"{issue.body}\n\n" + "\n".join(hints) if issue.body else "\n".join(hints)
    return IssueInput(title=issue.title, body=body)


LOG_DIAGNOSIS_HEADER = "Chẩn đoán log lỗi (UC8, chạy trước UC1):"


def _log_diagnosis_note(report: LogTriageReport) -> str:
    """Tóm tắt chẩn đoán UC8 để gắn vào issue cho UC1 điều phối và UC3 sửa."""
    lines = [
        LOG_DIAGNOSIS_HEADER,
        f"- Loại lỗi: {report.category.value}",
        f"- Nguyên nhân: {report.root_cause}",
    ]
    if report.affected_files:
        lines.append("- File liên quan: " + ", ".join(report.affected_files))
    lines.append("- Dòng lỗi gốc:")
    lines.extend(f"  {line}" for line in report.evidence_lines[:6])
    lines.append(f"- Hướng xử lý đề xuất: {report.recommended_action}")
    return "\n".join(lines)


def _with_note(issue: IssueInput, note: str | None) -> IssueInput:
    if not note:
        return issue
    return IssueInput(title=issue.title, body=f"{issue.body}\n\n{note}")


def create_router(
    *,
    root: Path | None,
    trace_root: Path,
    env_file: Path,
    llm_factory: Callable[[], LLMClient] | None,
    workers: set[asyncio.Task[None]],
    enable_answer: bool | None = None,
) -> APIRouter:
    router = APIRouter(prefix="/api")
    slots = asyncio.Semaphore(4)
    active_stops: dict[str, Event] = {}
    # Auto-run UC-02 on Route.ANSWER in live web runs; keep handoff for scripted factories.
    auto_answer = (llm_factory is None) if enable_answer is None else enable_answer

    @router.post("/runs/{run_id}/stop", status_code=204)
    async def stop_run(run_id: str, request: Request):
        require_local_host(request)
        stop = active_stops.get(run_id)
        if stop is None:
            raise HTTPException(409, "Tác vụ hiện không chạy.")
        stop.set()
        return Response(status_code=204)
    fixes: OrderedDict[str, dict[str, Any]] = OrderedDict()
    feature_tickets: OrderedDict[str, tuple] = OrderedDict()
    trace_root = trace_root.resolve()
    workspace_root = (trace_root.parent / "workspaces").resolve()
    runtime_paths = frozenset({trace_root, workspace_root})
    incident_db = trace_root / "state" / "incidents.sqlite3"

    def _rag_db_for(project: Path) -> Path:
        key_hash = hashlib.sha256(str(project.resolve()).encode("utf-8")).hexdigest()[:12]
        return trace_root.parent / "rag" / f"{key_hash}.sqlite3"

    def _uc2_via_mcp() -> bool:
        """UC-11: bật bằng UC2_VIA_MCP=1 trong .env để agent UC-02 dùng tool qua MCP."""
        value = os.environ.get("UC2_VIA_MCP")
        if env_file is not None and env_file.is_file():
            from dotenv import dotenv_values

            value = dotenv_values(env_file, encoding="utf-8-sig").get("UC2_VIA_MCP", value)
        return (value or "").strip().lower() in {"1", "true", "yes", "on"}

    def _build_rag_components():
        rag_cfg = rag_settings(env_file=env_file)
        if rag_cfg["embedding_provider"] in ("openrouter", "openai"):
            embedder = OpenAIEmbedder(
                rag_cfg["embedding_model"],
                api_key=rag_cfg["embedding_api_key"],
                base_url=rag_cfg["embedding_base_url"],
            )
        else:
            embedder = LocalHashEmbedder()
        if rag_cfg["reranker_provider"] == "typesafe":
            reranker = TypeSafeJevReranker(
                rag_cfg["reranker_model"],
                api_key=rag_cfg["reranker_api_key"],
                url=rag_cfg.get("reranker_base_url") or TYPESAFE_SYSTEMONE_URL,
            )
        elif rag_cfg["reranker_provider"] == "openai":
            reranker = OpenAIDecisionsReranker(
                rag_cfg["reranker_model"], api_key=rag_cfg["reranker_api_key"]
            )
        else:
            reranker = NoopReranker()
        return embedder, reranker

    def remember(run_id, project, issue, offer_bugfix, offer_feature):
        if offer_feature:
            feature_tickets[run_id] = (issue, project)
            if len(feature_tickets) > 64:
                feature_tickets.popitem(last=False)
        if not offer_bugfix:
            return
        fixes[run_id] = {
            "issue": issue,
            "project": project,
            "state": "ready",
            "trace": [],
            "result": None,
        }
        while len(fixes) > 64:
            oldest = next(
                key for key, item in fixes.items() if item["state"] in {"ready", "complete"}
            )
            del fixes[oldest]

    def new_client():
        try:
            return (
                llm_factory() if llm_factory else create_llm_client(timeout=30, env_file=env_file)
            )
        except LLMConfigError:
            provider = llm_configuration(env_file=env_file)["provider"]
            if provider == "invalid":
                detail = "LLM_PROVIDER phải là openai hoặc openrouter trong .env."
            else:
                prefix = provider.upper()
                detail = f"Cần cấu hình {prefix}_API_KEY và {prefix}_MODEL trước khi gửi."
            raise HTTPException(503, detail) from None

    @router.get("/config")
    def configuration():
        settings = llm_configuration(env_file=env_file)
        return {
            **settings,
            "ready": llm_factory is not None or settings["ready"],
            "repository": root.name if root else None,
            "bugfix_limits": asdict(BugfixLimits.for_model(settings["model"])),
            "context_base": _chat_context_base(root, runtime_paths, settings["model"]),
        }

    @router.post("/project-context")
    def project_context(payload: FolderRequest, request: Request):
        require_local_host(request)
        if payload.path is None:
            raise HTTPException(400, "Hãy chọn thư mục dự án.")
        project = project_folder(payload.path, runtime_paths)
        settings = llm_configuration(env_file=env_file)
        return _chat_context_base(
            project, runtime_paths, settings["model"], include_file_sizes=True
        )

    @router.post("/context/upload")
    def upload_context_file(payload: ContextUploadRequest, request: Request):
        require_local_host(request)
        raw = decode_base64_payload(payload.content_base64)
        return convert_bytes_to_markdown(payload.filename, raw)

    @router.post("/context/project-file")
    def attach_project_file(payload: ProjectContextFileRequest, request: Request):
        require_local_host(request)
        project = project_folder(payload.project_path, runtime_paths)
        jail = PathJail(project, excluded_paths=runtime_paths)
        try:
            target = jail.resolve(payload.file_path)
        except PathViolation as exc:
            raise HTTPException(400, str(exc)) from exc
        if not target.is_file():
            raise HTTPException(400, "Tệp không tồn tại trong dự án.")
        try:
            raw = target.read_bytes()
        except OSError as exc:
            raise HTTPException(400, "Không đọc được tệp đã chọn.") from exc
        rel = jail.relative(target)
        result = convert_bytes_to_markdown(target.name, raw)
        result["name"] = rel
        result["key"] = rel.casefold()
        return result

    @router.post("/project-folders")
    def folders(payload: FolderRequest, request: Request):
        require_local_host(request)
        folder = local_folder(payload.path) if payload.path is not None else Path.cwd()
        return browse_folders(folder)

    @router.post("/projects")
    def open_project(payload: FolderRequest, request: Request):
        require_local_host(request)
        if payload.path is None:
            raise HTTPException(400, "Hãy chọn thư mục dự án.")
        project = project_folder(payload.path, runtime_paths)
        return {"name": project.name, "path": str(project)}

    @router.post("/projects/pick")
    def pick_project(payload: FolderRequest, request: Request):
        require_local_host(request)
        initial = Path.home()
        if payload.path is not None:
            try:
                initial = local_folder(payload.path)
            except HTTPException:
                pass  # A saved project may have been moved since the last visit.
        selected = pick_folder(initial)
        if selected is None:
            return Response(status_code=204)
        project = project_folder(selected, runtime_paths)
        return {"name": project.name, "path": str(project)}

    @router.post("/chat")
    async def chat(payload: ChatRequest, request: Request):
        project = root
        if payload.project_path is not None:
            require_local_host(request)
            project = await asyncio.to_thread(project_folder, payload.project_path, runtime_paths)
        if project is None:
            raise HTTPException(400, "Hãy mở một thư mục dự án trước khi gửi.")
        client = new_client()
        if slots.locked():
            raise HTTPException(429, "Đang có nhiều phiên xử lý. Hãy thử lại sau.")
        await slots.acquire()
        loop = asyncio.get_running_loop()
        events: asyncio.Queue = asyncio.Queue()
        run_id = new_run_id()
        stop = active_stops[run_id] = Event()

        class StreamSink:
            def write(self, event):
                loop.call_soon_threadsafe(events.put_nowait, ("trace", scrub(event)))

        def work():
            try:
                file_sink = JsonlSink(trace_root / f"{run_id}.jsonl")

                class SafeFileSink:
                    def write(self, event):
                        file_sink.write(scrub(event))

                tracer = Tracer(run_id=run_id, sinks=[StreamSink(), SafeFileSink()])
                jail = PathJail(project, excluded_paths=runtime_paths)
                answer_deps = None
                if auto_answer:
                    embedder, reranker = _build_rag_components()
                    rag_db = _rag_db_for(project)
                    answer_deps = AnswerDeps(
                        llm=client,
                        jail=jail,
                        tracer=tracer,
                        embedder=embedder,
                        reranker=reranker,
                        db_path=rag_db,
                        stop_event=stop,
                        use_mcp=_uc2_via_mcp(),
                    )
                deps = TriageDeps(
                    client,
                    jail,
                    tracer,
                    answer_deps=answer_deps,
                    working_set_files=list(payload.working_set_files),
                    chat_turn=True,
                    clarification_answered=payload.clarification_answered(),
                    stop_event=stop,
                )
                # UC8 trước UC1: harness tự nhận ra tin nhắn có log lỗi (không gọi LLM).
                log_report = None
                log_result = None
                if looks_like_error_log(payload.message):
                    tracer.event("chat.log_detected", chars=len(payload.message))
                    log_outcome = run_log_triage(
                        payload.message,
                        LogTriageDeps(
                            llm=client,
                            jail=jail,
                            tracer=tracer,
                            embedder=answer_deps.embedder if answer_deps else None,
                            reranker=answer_deps.reranker if answer_deps else None,
                            rag_db_path=answer_deps.db_path if answer_deps else None,
                            incident_db_path=incident_db,
                            stop_event=stop,
                        ),
                    )
                    check_stop(stop)
                    log_report = log_outcome.report
                    log_result = {
                        "status": log_outcome.status,
                        "report": log_report.model_dump(mode="json") if log_report else None,
                        "compressed": (
                            asdict(log_outcome.compressed) if log_outcome.compressed else None
                        ),
                        "past_matches": [
                            m.model_dump(mode="json") for m in log_outcome.past_matches
                        ],
                        "incident_id": log_outcome.incident_id,
                        "error": log_outcome.error,
                    }
                note = _log_diagnosis_note(log_report) if log_report else None
                issue = _with_note(payload.issue(), note)
                outcome = run_triage(issue, deps)
                check_stop(stop)
                # Chỉ lỗi code mới sửa bằng UC3; test sai, test chập chờn, thiếu thư viện thì không.
                log_allows_fix = (
                    log_report is None or log_report.category == FailureCategory.CODE_BUG
                )
                if log_report is not None:
                    tracer.event(
                        "chat.log_route",
                        category=log_report.category.value,
                        uc1_route=outcome.route,
                        fix_allowed=log_allows_fix,
                    )
                offer_bugfix = bool(
                    outcome.ticket
                    and outcome.route == "fix"
                    and not outcome.injection_detected
                    and log_allows_fix
                )
                offer_feature = bool(
                    outcome.ticket and outcome.route == "implement" and not outcome.injection_detected
                )
                if offer_bugfix or offer_feature:
                    loop.call_soon_threadsafe(
                        remember,
                        run_id,
                        project,
                        _with_triage_hints(
                            _with_note(payload.action_issue(), note),
                            outcome.ticket,
                            outcome.evidence_ranges,
                        ),
                        offer_bugfix,
                        offer_feature,
                    )
                error = None
                if outcome.error:
                    if outcome.error.startswith("SchemaRepairExhausted:"):
                        error = "Ticket UC1 vẫn sai schema sau hai lần sửa. Xem trace."
                    else:
                        error = "Chưa phân loại được issue. Xem trace và thử lại."
                result = {
                    "run_id": outcome.run_id,
                    "message": payload.message,
                    "status": outcome.status,
                    "route": outcome.route,
                    "bugfix_offered": offer_bugfix,
                    "feature_offered": offer_feature,
                    "ticket": outcome.ticket.model_dump() if outcome.ticket else None,
                    "questions": outcome.questions,
                    "totals": asdict(outcome.totals),
                    "error": error,
                    "log_triage": log_result,
                }
                if outcome.answer is not None:
                    result["answer"] = (
                        outcome.answer.answer.model_dump() if outcome.answer.answer else None
                    )
                    result["answer_text"] = outcome.answer.message
                    result["valid_citations"] = outcome.answer.valid_citations
                if outcome.status == "reply":
                    result["reply"] = outcome.message
                loop.call_soon_threadsafe(events.put_nowait, ("result", scrub(result)))
            except OperationStopped:
                tracer.event("chat.stopped")
                loop.call_soon_threadsafe(events.put_nowait, ("result", {
                    "status": "stopped", "run_id": run_id, "message": "Đã dừng theo yêu cầu.",
                }))
            except Exception as exc:
                logger.error("UC1 chat failed: %s", type(exc).__name__)
                loop.call_soon_threadsafe(
                    events.put_nowait,
                    (
                        "error",
                        {"message": "Không thể hoàn tất phân loại. Kiểm tra cấu hình và thử lại."},
                    ),
                )
            finally:
                loop.call_soon_threadsafe(active_stops.pop, run_id, None)
                loop.call_soon_threadsafe(events.put_nowait, None)
                loop.call_soon_threadsafe(slots.release)

        task = asyncio.create_task(asyncio.to_thread(work))
        workers.add(task)
        task.add_done_callback(workers.discard)

        return stream_response(events, run_id=run_id)

    def get_fix(triage_run_id):
        record = fixes.get(triage_run_id)
        if record is None:
            raise HTTPException(
                404, "Ticket không còn trong phiên máy chủ. Hãy phân loại lại issue."
            )
        return record

    @router.get("/bugfix/{triage_run_id}")
    async def fix_status(triage_run_id: str):
        record = get_fix(triage_run_id)
        return {key: record[key] for key in ("state", "trace", "result", "run_id", "limits")
                if key in record}

    @router.post("/bugfix")
    async def fix(payload: BugfixDecision):
        record = get_fix(payload.triage_run_id)
        if record["state"] != "ready":
            raise HTTPException(409, "Yêu cầu này đã được xử lý. Hãy kiểm tra kết quả.")
        if payload.decision == "reject":
            run_id = new_run_id()
            tracer = Tracer(run_id=run_id, sinks=[JsonlSink(trace_root / f"{run_id}.jsonl")])
            tracer.event("bugfix.permission", decision="reject")
            result = {
                "status": "declined",
                "message": "Bạn đã từ chối chạy UC3.",
                "triage_run_id": payload.triage_run_id,
                "run_id": run_id,
                "trace_file": f"{run_id}.jsonl",
            }
            record.update(state="complete", run_id=run_id, trace=tracer.events, result=result)
            events: asyncio.Queue = asyncio.Queue()
            events.put_nowait(("trace", tracer.events[0]))
            events.put_nowait(("result", result))
            events.put_nowait(None)
            return stream_response(events, run_id=record.get("run_id"))
        return await drive_fix(record, payload.triage_run_id)

    @router.post("/bugfix/{triage_run_id}/review")
    async def review_fix(triage_run_id: str, payload: ReviewRequest, request: Request):
        require_local_host(request)
        record = get_fix(triage_run_id)
        if record["state"] != "awaiting_approval":
            raise HTTPException(409, "Lượt sửa này không chờ duyệt.")
        return await drive_fix(record, triage_run_id, review=payload)

    @router.post("/bugfix/{triage_run_id}/review-decision")
    async def decide_fix_review(triage_run_id: str, payload: BugfixReviewChoice, request: Request):
        """UC6 hết 2 vòng sửa: người dùng nhận hoặc bỏ bản vá đã qua test."""
        require_local_host(request)
        record = get_fix(triage_run_id)
        previous = record.get("outcome")
        if record["state"] != "awaiting_review_decision" or previous is None:
            raise HTTPException(409, "Lượt sửa này không chờ quyết định review.")
        if payload.choice == "accept":
            return await drive_fix(record, triage_run_id, accept=True)
        record["tracer"].event("review.user_decision", choice="reject")
        result = {
            **record["result"], "status": "declined",
            "message": "Bạn đã không nhận bản vá sau review. Repo gốc không bị thay đổi.",
        }
        record.update(state="complete", outcome=None, result=result)
        events: asyncio.Queue = asyncio.Queue()
        events.put_nowait(("result", result))
        events.put_nowait(None)
        return stream_response(events, run_id=record.get("run_id"))

    async def drive_fix(record, triage_run_id, *, review=None, accept=False):
        if slots.locked():
            raise HTTPException(429, "Đang có nhiều phiên xử lý. Hãy thử lại sau.")
        previous = record.get("outcome") if review is not None or accept else None
        if previous is None:
            client = new_client()
            limits = BugfixLimits.for_model(getattr(client, "model", None))
            record["limits"] = asdict(limits)
        elif not accept:
            resolve_review(previous.approval, review)
        await slots.acquire()
        record["state"] = "running"
        record["result"] = None
        run_id = record.setdefault("run_id", new_run_id())
        stop = record.setdefault("stop_event", Event())
        active_stops[run_id] = stop
        events: asyncio.Queue = asyncio.Queue()
        record["events"] = events
        loop = asyncio.get_running_loop()

        def emit(kind, data):
            if kind == "trace":
                record["trace"].append(data)
            elif kind == "result":
                waiting = {"awaiting_approval", "awaiting_review_decision"}
                status = data["status"] if data["status"] in waiting else "complete"
                record.update(state=status, result=data)
            record["events"].put_nowait((kind, data))

        class SafeSink:
            def __init__(self):
                self.file = JsonlSink(trace_root / f"{run_id}.jsonl")

            def write(self, event):
                event = scrub(event)
                self.file.write(event)
                loop.call_soon_threadsafe(emit, "trace", event)

        def work():
            started = time.monotonic()
            outcome = None
            tracer = record.get("tracer")
            try:
                project = record["project"]
                if not project.is_dir() or project.resolve() != project:
                    raise RunnerError(
                        "Thư mục của ticket đã thay đổi. Hãy mở lại dự án và phân loại."
                    )
                if accept:
                    tracer = record["tracer"]
                    outcome = previous.accept_review()
                elif previous is not None:
                    tracer = previous.approval.tracer
                    outcome = previous.resume()
                else:
                    tracer = Tracer(run_id=run_id, sinks=[SafeSink()])
                    tracer.event("bugfix.permission", decision="approve")
                    wait_for_result(lambda: prepare_test_image(tracer), stop)
                    rag_embedder, rag_reranker = (
                        _build_rag_components() if auto_answer else (None, None)
                    )
                    outcome = run_bugfix(
                        record["issue"],
                        BugfixDeps(
                            client,
                            project,
                            tracer,
                            workspace_dir=workspace_root,
                            limits=limits,
                            excluded_paths=runtime_paths,
                            stop_event=stop,
                            rag_enabled=auto_answer,
                            rag_embedder=rag_embedder,
                            rag_reranker=rag_reranker,
                            rag_seed_db_path=_rag_db_for(project) if auto_answer else None,
                        ),
                    )
                result = jsonable_encoder(outcome)
                result["review"] = code_review_payload(outcome.review)
                handle = outcome.approval or (previous.approval if previous else None)
                if handle:
                    result.update(review_payload(handle.db_path, handle.request.run_id))
                result.update(
                    triage_run_id=triage_run_id,
                    limits=record["limits"],
                    duration_seconds=round(time.monotonic() - started, 3),
                    trace_file=f"{run_id}.jsonl",
                    target_tests=next(
                        (
                            event["result"]["failing_tests"]
                            for event in tracer.events
                            if event["kind"] == "bugfix.observation"
                            and isinstance(event.get("result"), dict)
                            and "failing_tests" in event["result"]
                        ),
                        [],
                    ),
                )
            except OperationStopped:
                tracer.event("bugfix.stopped")
                result = {
                    "run_id": run_id, "triage_run_id": triage_run_id, "status": "stopped",
                    "message": "Đã dừng theo yêu cầu.", "diff": "", "attempts": [],
                }
            except Exception as exc:
                logger.error("UC3 web failed: %s", type(exc).__name__)
                result = {
                    "run_id": run_id,
                    "triage_run_id": triage_run_id,
                    "status": "error",
                    "message": str(exc)
                    if isinstance(exc, RunnerError)
                    else "Không thể hoàn tất UC3. Kiểm tra trace và môi trường test.",
                    "diff": "",
                    "attempts": [],
                    "next_steps": ["Kiểm tra cấu hình LLM, Git và Docker test runner."],
                }
            finally:
                handle = (
                    outcome if outcome and (outcome.approval or outcome.accept_review) else None
                )
                loop.call_soon_threadsafe(record.update, {"outcome": handle, "tracer": tracer})
                loop.call_soon_threadsafe(emit, "result", scrub(result))
                loop.call_soon_threadsafe(active_stops.pop, run_id, None)
                loop.call_soon_threadsafe(events.put_nowait, None)
                loop.call_soon_threadsafe(slots.release)

        task = asyncio.create_task(asyncio.to_thread(work))
        workers.add(task)
        task.add_done_callback(workers.discard)
        return stream_response(events, run_id=run_id)

    @router.post("/log-triage")
    async def log_triage(payload: LogTriageRequest, request: Request):
        require_local_host(request)
        project = project_folder(payload.project_path, runtime_paths)
        client = new_client()
        run_id = new_run_id()
        stop = Event()
        active_stops[run_id] = stop
        events: asyncio.Queue = asyncio.Queue()
        loop = asyncio.get_running_loop()

        class StreamSink:
            def write(self, event):
                loop.call_soon_threadsafe(events.put_nowait, ("trace", scrub(event)))

        await slots.acquire()

        def work():
            try:
                file_sink = JsonlSink(trace_root / f"{run_id}.jsonl")

                class SafeFileSink:
                    def write(self, event):
                        file_sink.write(scrub(event))

                tracer = Tracer(run_id=run_id, sinks=[StreamSink(), SafeFileSink()])
                jail = PathJail(project, excluded_paths=runtime_paths)
                embedder, reranker = _build_rag_components() if auto_answer else (None, None)
                rag_db = _rag_db_for(project)
                outcome = run_log_triage(
                    payload.log_text,
                    LogTriageDeps(
                        llm=client,
                        jail=jail,
                        tracer=tracer,
                        embedder=embedder,
                        reranker=reranker,
                        rag_db_path=rag_db,
                        incident_db_path=incident_db,
                        stop_event=stop,
                    ),
                )
                result = {
                    "run_id": outcome.run_id,
                    "status": outcome.status,
                    "message": outcome.message,
                    "report": outcome.report.model_dump(mode="json") if outcome.report else None,
                    "compressed": asdict(outcome.compressed) if outcome.compressed else None,
                    "past_matches": [m.model_dump(mode="json") for m in outcome.past_matches],
                    "incident_id": outcome.incident_id,
                    "totals": asdict(outcome.totals),
                    "trace_file": f"{run_id}.jsonl",
                    "error": outcome.error,
                }
                loop.call_soon_threadsafe(events.put_nowait, ("result", scrub(result)))
            except OperationStopped:
                loop.call_soon_threadsafe(
                    events.put_nowait,
                    ("result", {"status": "stopped", "run_id": run_id, "message": "Đã dừng."}),
                )
            except Exception as exc:
                logger.error("UC8 log triage failed: %s", type(exc).__name__)
                loop.call_soon_threadsafe(
                    events.put_nowait,
                    ("error", {"message": "Không thể hoàn tất phân tích log. Kiểm tra trace."}),
                )
            finally:
                loop.call_soon_threadsafe(active_stops.pop, run_id, None)
                loop.call_soon_threadsafe(events.put_nowait, None)
                loop.call_soon_threadsafe(slots.release)

        task = asyncio.create_task(asyncio.to_thread(work))
        workers.add(task)
        task.add_done_callback(workers.discard)
        return stream_response(events, run_id=run_id)

    @router.get("/log-triage/incidents")
    def list_log_triage_incidents(project_path: str, request: Request):
        require_local_host(request)
        project = project_folder(project_path, runtime_paths)
        return {"incidents": IncidentStore(project, incident_db).list()}

    register_task_routes(
        router, trace_root=trace_root, workspace_root=workspace_root, slots=slots,
        workers=workers, new_client=new_client, runtime_paths=runtime_paths,
        feature_tickets=feature_tickets, active_stops=active_stops,
        rag_factory=_build_rag_components if auto_answer else None,
        rag_db_for=_rag_db_for if auto_answer else None,
    )
    return router
