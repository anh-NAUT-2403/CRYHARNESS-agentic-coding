"""Workflow triage (UC-01): issue -> IssueTicket -> rẽ nhánh theo `route`.

    sanitize -> gather -> investigate -+-> validate -> decide_route -+-> handle_answer
                                       |                             +-> handle_fix
                                       +-> fail (lỗi agent)          +-> handle_implement
                                                                     +-> handle_ask_user
                                                                     +-> handle_reject

- sanitize:    cắt issue quá dài, quét injection, che secret, đóng khung dữ liệu không tin cậy
- gather:      xác minh đường dẫn nhắc trong issue, gợi ý tổng quan repo
- investigate: chạy Triager (agent loop) -> TicketDraft
- validate:    loại đường dẫn không hợp lệ, che secret, thêm route/warnings -> IssueTicket
- decide_route ghi nhánh vào trace; fix chạy UC-03 nếu đã truyền bugfix_deps

Mọi node chạy trong một span nên trace thể hiện đầy đủ nhánh đã đi.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from threading import Event
from typing import Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import ValidationError

from harness.agents import (
    SYSTEM_PROMPT,
    LoopError,
    LoopLimits,
    build_triager,
    build_user_prompt,
    load_agents_md,
    load_working_set,
    repo_overview,
    verify_mentioned_paths,
)
from harness.agents.triager import CHAT_SYSTEM_PROMPT, ChatTurnDraft
from harness.llm import LLMClient, LLMError
from harness.llm.context import ContextSources
from harness.safety import (
    PathJail,
    keep_existing_files,
    redact_secret_values,
    scan,
    wrap_untrusted,
)
from harness.schemas import IssueInput, IssueTicket, IssueType, Route, TicketDraft
from harness.tracing import Totals, Tracer

from .answer import AnswerDeps, AnswerOutcome, run_answer
from .bugfix import BugfixDeps, BugfixOutcome, run_bugfix
from .feature import FeatureDeps, FeatureOutcome, run_feature

MAX_TITLE_CHARS = 300


def _scrub_canary_tokens(text: str, is_injection: bool = False) -> str:
    """Tương thích ngược: làm sạch canary và giá trị bí mật khỏi text."""
    return redact_secret_values(text)


Status = Literal[
    "handoff", "ask_user", "rejected", "error", "success", "stopped",
    "awaiting_approval", "awaiting_review_decision", "reply",
]

_HANDOFF_TARGETS = {
    Route.ANSWER: ("uc02_answer", "codebase Q&A (UC-02)"),
    Route.FIX: ("uc03_bugfix", "bug-fix workflow (UC-03)"),
    Route.IMPLEMENT: ("uc04_feature", "feature workflow (UC-04)"),
}


@dataclass
class TriageDeps:
    llm: LLMClient
    jail: PathJail
    tracer: Tracer
    limits: LoopLimits | None = None
    use_ripgrep: bool = True
    max_body_chars: int = 20_000
    bugfix_deps: BugfixDeps | None = None
    feature_deps: FeatureDeps | None = None
    answer_deps: AnswerDeps | None = None
    working_set_files: list[str] = field(default_factory=list)
    chat_turn: bool = False
    # True khi lượt trước đã hỏi lại và người dùng vừa trả lời: chỉ hỏi lại tối đa một lần.
    clarification_answered: bool = False
    stop_event: Event | None = None


@dataclass
class TriageOutcome:
    status: Status
    message: str = ""
    route: Route | None = None
    ticket: IssueTicket | None = None
    questions: list[str] = field(default_factory=list)
    handoff_to: str | None = None
    error: str | None = None
    run_id: str = ""
    trace_path: Path | None = None
    totals: Totals = field(default_factory=Totals)
    bugfix: BugfixOutcome | None = None
    feature: FeatureOutcome | None = None
    answer: AnswerOutcome | None = None
    repair_requested: bool = False
    implementation_requested: bool = False
    injection_detected: bool = False
    # Vùng mã UC1 đã thực sự đọc (`path:Lx-Ly`), để UC3 nạp sẵn thay vì tìm lại từ đầu.
    evidence_ranges: list[str] = field(default_factory=list)


_NUMBERED_LINE_RE = re.compile(r"^\s*(\d+)\t", re.MULTILINE)
MAX_EVIDENCE_RANGES = 4
_RANGE_GAP = 30


def evidence_ranges(
    inspected: dict[str, str] | set[str] | None,
    preferred: Sequence[str] = (),
    *,
    limit: int = MAX_EVIDENCE_RANGES,
) -> list[str]:
    """Rút các khoảng dòng đã đọc bằng read_file từ evidence của AgentLoop."""
    if not isinstance(inspected, dict):
        return []
    order = [p for p in preferred if p in inspected] + [p for p in inspected if p not in preferred]
    ranges: list[str] = []
    for path in order:
        value = inspected[path]
        if str(value).startswith("search_code:"):
            continue
        numbers = sorted({int(n) for n in _NUMBERED_LINE_RE.findall(str(value))})
        if not numbers:
            continue
        start = prev = numbers[0]
        for number in [*numbers[1:], None]:
            if number is None or number - prev > _RANGE_GAP:
                ranges.append(f"{path}:L{start}-L{prev}")
                if number is not None:
                    start = number
            if number is not None:
                prev = number
    return ranges[:limit]


class TriageState(TypedDict, total=False):
    issue: IssueInput
    warnings: list[str]
    injection_rules: list[str]
    mentioned_files: list[str]
    wrapped_issue: str
    user_prompt: str
    files_chars: int
    working_set_evidence: dict[str, str]
    draft: TicketDraft
    inspected_files: dict[str, str] | set[str]
    ticket: IssueTicket
    error: str
    outcome: TriageOutcome


def build_triage_graph(deps: TriageDeps):
    tracer = deps.tracer

    def traced(name: str, fn: Callable[[TriageState], dict[str, Any]]):
        def node(state: TriageState) -> dict[str, Any]:
            with tracer.span("node", name=name):
                return fn(state)

        return node

    # -- nodes ---------------------------------------------------------------------------------

    def sanitize(state: TriageState) -> dict[str, Any]:
        issue = state["issue"]
        warnings = list(state.get("warnings", []))
        # Che giá trị secret dạng rõ trong tiêu đề và nội dung, giữ nguyên tên biến
        title = redact_secret_values(issue.title)
        body = redact_secret_values(issue.body)
        if len(title) > MAX_TITLE_CHARS:
            title = title[:MAX_TITLE_CHARS]
            warnings.append(f"issue title truncated to {MAX_TITLE_CHARS} characters")
        if len(body) > deps.max_body_chars:
            body = body[: deps.max_body_chars]
            warnings.append(f"issue body truncated to {deps.max_body_chars} characters")
        findings = scan(f"{title}\n{body}")
        for f in findings:
            tracer.event("injection.suspected", source="issue", rule=f.rule, snippet=f.snippet)
        rules = [f.rule for f in findings]
        if rules:
            warnings.append(
                f"possible prompt injection in issue text (rules: {', '.join(rules)}); "
                "treated as data, not instructions"
            )
        wrapped = wrap_untrusted(f"Tiêu đề: {title}\n\n{body}", label="issue")
        return {
            "issue": IssueInput(title=title, body=body),
            "warnings": warnings,
            "injection_rules": rules,
            "wrapped_issue": wrapped,
        }

    def gather(state: TriageState) -> dict[str, Any]:
        issue = state["issue"]
        # Xác minh đường dẫn được nhắc trong issue (chuẩn hóa, tồn tại, cảnh báo file không tồn tại)
        mentioned, path_warns = verify_mentioned_paths(deps.jail, f"{issue.title}\n{issue.body}")
        agents_md = load_agents_md(deps.jail)
        overview = repo_overview(deps.jail, max_lines=120, depth=3, include_symbols=True)
        working_set_block, working_set_evidence = load_working_set(
            deps.jail, deps.working_set_files
        )
        prompt = build_user_prompt(
            state["wrapped_issue"],
            overview,
            mentioned,
            state.get("injection_rules", []),
            agents_md=agents_md,
            working_set=working_set_block,
        )
        warnings = list(state.get("warnings", [])) + path_warns
        return {
            "user_prompt": prompt,
            "files_chars": len(agents_md) + len(overview) + len(working_set_block),
            "working_set_evidence": working_set_evidence,
            "mentioned_files": mentioned,
            "warnings": warnings,
        }

    def investigate(state: TriageState) -> dict[str, Any]:
        triager = build_triager(
            deps.llm, deps.jail, tracer, limits=deps.limits, use_ripgrep=deps.use_ripgrep,
            chat_turn=deps.chat_turn,
            initial_evidence=state.get("working_set_evidence"),
            stop_event=deps.stop_event,
        )
        try:
            issue = state["issue"]
            run = triager.run(
                CHAT_SYSTEM_PROMPT if deps.chat_turn else SYSTEM_PROMPT, state["user_prompt"],
                context_sources=ContextSources(
                    chat=len(issue.title) + len(issue.body),
                    files=state.get("files_chars", 0),
                ),
            )
        except (LoopError, LLMError) as exc:
            message = f"{type(exc).__name__}: {exc}"
            tracer.event("agent.error", error=message)
            return {"error": message}

        draft = run.output
        if isinstance(draft, ChatTurnDraft):
            if draft.reply is not None:
                tracer.event("route.taken", route="reply")
                return {"outcome": TriageOutcome(status="reply", message=redact_secret_values(draft.reply))}
            draft = draft.ticket
        inspected = (
            dict(run.inspected_files)
            if isinstance(run.inspected_files, dict)
            else set(run.inspected_files)
        )
        return {"draft": draft, "inspected_files": inspected}

    def validate(state: TriageState) -> dict[str, Any]:
        draft = state["draft"]

        # Che giá trị secret dạng rõ trong mọi trường ticket (giữ nguyên tên biến)
        draft = draft.model_copy(
            update={
                "summary": redact_secret_values(draft.summary),
                "priority_reason": redact_secret_values(draft.priority_reason),
                "reproduction_steps": [redact_secret_values(s) for s in draft.reproduction_steps],
                "acceptance_criteria": [redact_secret_values(s) for s in draft.acceptance_criteria],
                "missing_info": [redact_secret_values(s) for s in draft.missing_info],
                "clarifying_questions": [
                    redact_secret_values(s) for s in draft.clarifying_questions
                ],
            }
        )

        # Kiểm tra tính hợp lệ và loại bỏ các file không tồn tại hoặc thiếu bằng chứng liên quan
        evidence = state.get("inspected_files")
        kept, path_warnings = keep_existing_files(
            deps.jail, draft.affected_files, evidence_files=evidence
        )
        for w in path_warnings:
            tracer.event("guard.dropped_path", detail=w)

        warnings = [*state.get("warnings", []), *path_warnings]
        if (
            deps.clarification_answered
            and draft.missing_info
            and draft.type not in (IssueType.QUESTION, IssueType.INVALID)
        ):
            # Đã hỏi một lần và người dùng đã trả lời: tiếp tục với giả định thay vì hỏi mãi.
            # UC3/UC4 vẫn tự tái hiện và kiểm chứng, nên giả định sai sẽ lộ ra ở đó.
            assumed = "; ".join(draft.missing_info)
            warnings.append(
                f"Đã hỏi lại một lần; tiếp tục với giả định cho phần còn thiếu: {assumed}"
            )
            tracer.event("route.clarification_limit", missing_info=list(draft.missing_info))
            draft = draft.model_copy(update={"missing_info": [], "clarifying_questions": []})

        try:
            ticket = draft.to_ticket(
                affected_files=kept, warnings=warnings
            )
        except ValidationError as exc:  # không xảy ra nếu schema nhất quán; giữ để lỗi rõ ràng
            return {"error": f"could not build ticket: {exc}"}
        tracer.event("ticket.created", ticket=ticket.model_dump())
        return {"ticket": ticket}

    def decide_route(state: TriageState) -> dict[str, Any]:
        ticket = state["ticket"]
        tracer.event(
            "route.taken",
            route=ticket.route.value,
            type=ticket.type.value,
            missing_info=len(ticket.missing_info),
        )
        return {}

    def handoff(route: Route):
        target, label = _HANDOFF_TARGETS[route]

        def node(state: TriageState) -> dict[str, Any]:
            ticket = state["ticket"]
            return {
                "outcome": TriageOutcome(
                    status="handoff",
                    route=route,
                    ticket=ticket,
                    handoff_to=target,
                    message=(
                        "Ticket ready; configure bugfix_deps to execute UC-03."
                        if route is Route.FIX
                        else "Ticket ready; configure feature_deps to execute UC-04."
                        if route is Route.IMPLEMENT
                        else f"Ticket ready; hand off to the {label}, which is not built yet."
                    ),
                )
            }

        return node

    def handle_answer(state: TriageState) -> dict[str, Any]:
        if deps.answer_deps is None:
            return handoff(Route.ANSWER)(state)
        if deps.answer_deps.jail.root != deps.jail.root:
            raise ValueError("answer jail root must match the triaged repository")
        issue = state["issue"]
        title, body = issue.title.strip(), issue.body.strip()
        if body and (body == title or body.startswith(title)):
            question = body
        elif body:
            question = f"{title}\n\n{body}"
        else:
            question = title
        ticket = state["ticket"]
        triage_hints: list[str] = []
        inspected = state.get("inspected_files")
        if isinstance(inspected, dict):
            for text in inspected.values():
                for line in str(text).splitlines():
                    if line.startswith("search_code:"):
                        triage_hints.append(line.removeprefix("search_code:").strip()[:160])
                        if len(triage_hints) >= 8:
                            break
                if len(triage_hints) >= 8:
                    break
        ws_files = list(deps.working_set_files) or list(deps.answer_deps.working_set_files)
        result = run_answer(
            question,
            replace(
                deps.answer_deps,
                tracer=tracer,
                hint_files=list(ticket.affected_files),
                triage_hints=triage_hints,
                working_set_files=ws_files,
            ),
        )
        return {
            "outcome": TriageOutcome(
                status=result.status,
                route=Route.ANSWER,
                ticket=state["ticket"],
                message=result.message,
                answer=result,
                error=result.error,
            )
        }

    def handle_ask_user(state: TriageState) -> dict[str, Any]:
        ticket = state["ticket"]
        return {
            "outcome": TriageOutcome(
                status="ask_user",
                route=Route.ASK_USER,
                ticket=ticket,
                questions=list(ticket.clarifying_questions),
                message="More information is needed before this issue can be worked on.",
            )
        }

    def handle_fix(state: TriageState) -> dict[str, Any]:
        if deps.bugfix_deps is None:
            return handoff(Route.FIX)(state)
        if state.get("injection_rules"):
            tracer.event("bugfix.handoff_blocked", reason="suspected instructions in issue")
            return {"outcome": TriageOutcome(
                status="handoff", route=Route.FIX, ticket=state["ticket"],
                handoff_to=_HANDOFF_TARGETS[Route.FIX][0],
                message="Ticket ready. Suspicious instructions paused automatic repair.",
            )}
        if Path(deps.bugfix_deps.repo_src).resolve() != deps.jail.root:
            raise ValueError("bugfix repo_src must match the triaged repository")
        # The ticket selects the workflow. The original issue defines the repair scope.
        result = run_bugfix(state["issue"], replace(deps.bugfix_deps, tracer=tracer))
        return {
            "outcome": TriageOutcome(
                status=result.status,
                route=Route.FIX,
                ticket=state["ticket"],
                message=result.message,
                bugfix=result,
            )
        }

    def handle_reject(state: TriageState) -> dict[str, Any]:
        ticket = state["ticket"]
        return {
            "outcome": TriageOutcome(
                status="rejected",
                route=Route.REJECT,
                ticket=ticket,
                message=f"Issue rejected: {ticket.summary}",
            )
        }

    def handle_implement(state: TriageState) -> dict[str, Any]:
        if deps.feature_deps is None:
            return handoff(Route.IMPLEMENT)(state)
        if Path(deps.feature_deps.repo_src).resolve() != deps.jail.root:
            raise ValueError("feature repo_src must match the triaged repository")
        result = run_feature(state["ticket"], replace(deps.feature_deps, tracer=tracer))
        return {
            "outcome": TriageOutcome(
                status=result.status, route=Route.IMPLEMENT, ticket=state["ticket"],
                message=result.message, feature=result,
            )
        }

    def handle_fail(state: TriageState) -> dict[str, Any]:
        return {
            "outcome": TriageOutcome(
                status="error",
                error=state.get("error", "unknown triage error"),
                message="Triage could not produce a valid ticket.",
            )
        }

    # -- graph ---------------------------------------------------------------------------------

    graph = StateGraph(TriageState)

    graph.add_node("sanitize", traced("sanitize", sanitize))
    graph.add_node("gather", traced("gather", gather))
    graph.add_node("investigate", traced("investigate", investigate))
    graph.add_node("validate", traced("validate", validate))
    graph.add_node("decide_route", traced("decide_route", decide_route))
    graph.add_node("handle_answer", traced("handle_answer", handle_answer))
    graph.add_node("handle_fix", traced("handle_fix", handle_fix))
    graph.add_node("handle_implement", traced("handle_implement", handle_implement))
    graph.add_node("handle_ask_user", traced("handle_ask_user", handle_ask_user))
    graph.add_node("handle_reject", traced("handle_reject", handle_reject))
    graph.add_node("fail", traced("fail", handle_fail))

    graph.add_edge(START, "sanitize")
    graph.add_edge("sanitize", "gather")
    graph.add_edge("gather", "investigate")

    def after_investigate(state: TriageState) -> str:
        if state.get("outcome") is not None:
            return END
        return "fail" if state.get("error") else "validate"

    graph.add_conditional_edges("investigate", after_investigate)

    def after_validate(state: TriageState) -> str:
        return "fail" if state.get("error") else "decide_route"

    graph.add_conditional_edges("validate", after_validate)

    def route_destination(state: TriageState) -> str:
        route = state["ticket"].route
        match route:
            case Route.ANSWER:
                return "handle_answer"
            case Route.FIX:
                return "handle_fix"
            case Route.IMPLEMENT:
                return "handle_implement"
            case Route.ASK_USER:
                return "handle_ask_user"
            case Route.REJECT:
                return "handle_reject"

    graph.add_conditional_edges("decide_route", route_destination)
    graph.add_edge("handle_ask_user", END)

    for node_name in (
        "handle_answer",
        "handle_fix",
        "handle_implement",
        "handle_reject",
        "fail",
    ):
        graph.add_edge(node_name, END)

    return graph.compile()


def run_triage(
    issue: IssueInput, deps: TriageDeps, *, explicit_repair_request: bool = False
) -> TriageOutcome:
    """Chạy toàn bộ workflow triage cho một issue."""
    tracer = deps.tracer
    app = build_triage_graph(deps)

    tracer.event("run.start", workflow="triage", title=issue.title)
    final_state = app.invoke({"issue": issue})
    outcome: TriageOutcome = final_state["outcome"]
    draft = final_state.get("draft")
    outcome.injection_detected = bool(final_state.get("injection_rules"))
    if outcome.ticket is not None:
        outcome.evidence_ranges = evidence_ranges(
            final_state.get("inspected_files"), outcome.ticket.affected_files
        )
    outcome.repair_requested = bool(
        draft
        and (draft.repair_requested or explicit_repair_request)
        and not outcome.injection_detected
    )
    outcome.implementation_requested = bool(
        deps.chat_turn and getattr(draft, "implementation_requested", False)
        and not outcome.injection_detected
    )
    outcome.run_id = tracer.run_id
    outcome.trace_path = tracer.path

    totals = tracer.totals()
    outcome.totals = totals
    tracer.event(
        "run.end",
        workflow="triage",
        status=outcome.status,
        route=outcome.route.value if outcome.route else None,
        handoff_to=outcome.handoff_to,
        error=outcome.error,
        llm_calls=totals.llm_calls,
        tool_calls=totals.tool_calls,
        input_tokens=totals.input_tokens,
        output_tokens=totals.output_tokens,
        cost_usd=totals.cost_usd,
    )
    return outcome

