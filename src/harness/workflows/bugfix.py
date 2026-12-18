"""UC-03: bounded repair graph on an isolated workspace, with verified test evidence."""

from __future__ import annotations

import copy
import hashlib
import json
import re
import time
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from threading import Event, Lock, Thread
from typing import ClassVar, Literal, TypedDict

from langgraph.graph import END, START, StateGraph

from harness.agents import LoopError, LoopLimits, load_agents_md, repo_overview, run_bugfix_agent
from harness.agents.bugfixer import BugfixStagePaused
from harness.agents.loop import StepLimitExceeded, TokenBudgetExceeded, estimate_tokens
from harness.cancellation import OperationStopped, check_stop
from harness.llm import LLMClient, LLMError, Usage
from harness.llm.base import LLMTimeoutError, OutputLimitError, ToolArgumentsError
from harness.llm.context import context_contents
from harness.llm.budgets import (
    CODE_OUTPUT_RETRY_TOKENS,
    CODE_OUTPUT_TOKENS,
    DIAGNOSE_OUTPUT_TOKENS,
    model_context_window,
    model_input_limit,
    model_loop_budget,
)
from harness.rag.embedder import Embedder
from harness.rag.reranker import Reranker
from harness.rag.retriever import CodebaseRetriever
from harness.safety import ToolPolicy, redact_secret_values
from harness.safety.path_jail import PathViolation
from harness.sandbox import Workspace
from harness.sandbox.runner import RunnerError, TestReport, run_pytest
from harness.sandbox.workspace import WorkspaceError
from harness.schemas import IssueInput, IssueTicket, ReproduceResult, Route
from harness.schemas.approval import ApprovalStatus
from harness.schemas.bugfix import DiagnoseResult
from harness.state import ApprovalStore
from harness.tools import ApplyPatch, ReadFile, SearchCode
from harness.tools.patch import ApplyPatchArgs
from harness.tracing import Totals, Tracer

from .approval import WorkflowApproval, approval_database
from .reproduction_archive import recent_tests, save_tests
from .review import (
    ReviewDeps,
    ReviewOutcome,
    ReviewRevisionBlocked,
    propose_review_revision,
    run_review,
)

LLM_REQUEST_TIMEOUT_SECONDS = 60.0


class BugfixBudgetExceeded(LoopError):
    def __init__(self, message: str, kind: str = "tokens") -> None:
        super().__init__(message)
        self.kind = kind


def _complete_before_deadline(llm, messages, tools, deadline, stop_event=None):
    """Bound the caller's wait even for an uncooperative synchronous LLM client.

    Only completion runs in the worker: no tools, tracing or workflow-state updates.
    A late result is discarded. Daemon threads do not hold up interpreter shutdown;
    do not use an executor context manager, whose shutdown would wait for a hung call.
    Timeout-aware adapters also receive the remaining transport budget, without retries.
    """
    completed = Event()
    result = []

    def invoke():
        try:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise LLMTimeoutError("LLM request deadline reached")
            bounded_complete = getattr(llm, "complete_with_timeout", None)
            cancellable = getattr(llm, "complete_cancellable", None)
            response = (
                cancellable(messages, tools, stop=stop_event, timeout_seconds=remaining)
                if stop_event is not None and cancellable is not None
                else bounded_complete(messages, tools, timeout_seconds=remaining)
                if bounded_complete is not None
                else llm.complete(messages, tools)
            )
            result.append((response, None))
        except BaseException as exc:
            result.append((None, exc))
        finally:
            completed.set()

    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise LLMTimeoutError("LLM request deadline reached before sending")
    Thread(target=invoke, name="bugfix-llm", daemon=True).start()
    if stop_event is None:
        if not completed.wait(max(0.0, deadline - time.monotonic())):
            raise LLMTimeoutError("LLM request deadline reached")
    else:
        while not completed.wait(max(0.0, min(0.05, deadline - time.monotonic()))):
            check_stop(stop_event)
            if time.monotonic() >= deadline:
                raise LLMTimeoutError("LLM request deadline reached")
        check_stop(stop_event)
    if time.monotonic() >= deadline:
        raise LLMTimeoutError("LLM request deadline reached")
    response, error = result[0]
    if error is not None:
        raise error
    return response


@dataclass(frozen=True)
class BugfixLimits:
    max_iterations: int = 5
    max_tokens: int | None = 500_000  # Shared threshold for starting another repair round.
    timeout_seconds: float = 600.0
    context_window_tokens: int | None = None

    @classmethod
    def for_model(cls, model: str | None) -> BugfixLimits:
        return cls(
            max_tokens=model_loop_budget(model),
            context_window_tokens=model_context_window(model),
        )

    def __post_init__(self):
        if type(self.max_iterations) is not int or not 1 <= self.max_iterations <= 5:
            raise ValueError("max_iterations must be between 1 and 5")
        if self.max_tokens is not None and (type(self.max_tokens) is not int or self.max_tokens <= 0):
            raise ValueError("token budget must be a positive integer or None")
        if not 0 < self.timeout_seconds < float("inf"):
            raise ValueError("time budget must be positive and finite")
        if self.context_window_tokens is not None and (
            type(self.context_window_tokens) is not int or self.context_window_tokens < 2
        ):
            raise ValueError("context window must leave room for input and output")
        if self.max_tokens is None and self.context_window_tokens is None:
            raise ValueError("a token budget or context window is required")


@dataclass
class ConfirmedBaseline:
    reproduction: ReproduceResult
    assertions: dict[str, str]


@dataclass
class BugfixDeps:
    llm: LLMClient
    repo_src: str | Path
    tracer: Tracer
    project_root: str | Path = field(default_factory=lambda: Path(__file__).resolve().parents[3])
    workspace_dir: str | Path = ".workspaces"
    limits: BugfixLimits | None = None
    agent_limits: LoopLimits | None = None
    use_ripgrep: bool = True
    runner_fn: Callable[..., TestReport] = run_pytest
    confirmed_baseline: ConfirmedBaseline | None = None
    excluded_paths: frozenset[Path] = frozenset()
    stop_event: Event | None = None
    rag_enabled: bool = False
    rag_retriever: CodebaseRetriever | None = None
    rag_embedder: Embedder | None = None
    rag_reranker: Reranker | None = None
    rag_seed_db_path: str | Path | None = None
    review_llm: LLMClient | None = None


@dataclass
class BugfixAttempt:
    iteration: int
    hypothesis: str = ""
    steps: list[str] = field(default_factory=list)
    patch_summary: str = ""
    test_summary: str = ""
    rejected_reason: str | None = None
    status: Literal["unverified", "rejected", "verified"] = "unverified"
    stop_reason: str | None = None


@dataclass
class BudgetFailureReport:
    limit: str
    tried: list[str]
    rejected_hypotheses: list[str]
    next_steps: list[str]


@dataclass
class BugfixOutcome:
    status: Literal["success", "stopped", "error", "awaiting_approval", "awaiting_review_decision"]
    message: str
    attempts: list[BugfixAttempt] = field(default_factory=list)
    rejected_hypotheses: list[str] = field(default_factory=list)
    next_steps: list[str] = field(default_factory=list)
    diff: str = ""
    workspace_path: Path | None = None
    baseline: TestReport | None = None
    final_report: TestReport | None = None
    run_id: str = ""
    trace_path: Path | None = None
    totals: Totals = field(default_factory=Totals)
    test_diff: str = ""
    # {"agent_written": [...], "repo_existing": [...]}: test đỏ dùng làm bằng chứng tái hiện.
    reproduction_tests: dict[str, list[str]] = field(default_factory=dict)
    test_archive_path: Path | None = None
    failure_report: BudgetFailureReport | None = None
    review: ReviewOutcome | None = None
    # Process-local review handles are excluded from serialized workflow results.
    approval: ClassVar[WorkflowApproval | None] = None
    _resume: ClassVar[Callable[[], BugfixOutcome] | None] = None
    # UC-06 hết 2 vòng: người dùng có thể nhận bản vá đã qua test (chỉ trong tiến trình này).
    accept_review: ClassVar[Callable[[], BugfixOutcome] | None] = None

    def resume(self) -> BugfixOutcome:
        if self._resume is None:
            raise ValueError("This bugfix is not waiting for an approval")
        return self._resume()


class BugfixState(TypedDict, total=False):
    issue: IssueInput | IssueTicket
    workspace: Workspace
    baseline: TestReport
    reproduction: dict
    targets: list[str]
    context: dict
    attempts: list[BugfixAttempt]
    iteration: int
    checkpoint: str
    report: TestReport
    review: ReviewOutcome
    status: str
    reason: str
    budget_stop: str
    stopped_stage: str
    stopped_actions: list[str]
    outcome: BugfixOutcome
    pause: BugfixStagePaused | None
    paused_node: str | None
    paused_at: float
    agents_md: str
    repo_overview: str
    retriever: CodebaseRetriever | None


def _statuses(report: TestReport) -> dict[str, str]:
    # A teardown error overrides an earlier passing call with the same node id.
    statuses: dict[str, str] = {}
    for case in report.tests:
        if statuses.get(case.node_id) not in {"failed", "error"}:
            statuses[case.node_id] = case.status
    return statuses


def _usable(report: TestReport) -> bool:
    return (
        not report.timed_out
        and not report.error_message
        and report.cleanup_success
        and not report.cleanup_error
        and report.exit_code in (0, 1)
        and any(s in {"passed", "failed"} for s in _statuses(report).values())
    )


def collect_baseline_failures(report: TestReport) -> dict[str, str]:
    errored = {case.node_id for case in report.tests if case.status == "error"}
    failures = {}
    for case in report.tests:
        if case.status != "failed" or "::" not in case.node_id or case.node_id in errored:
            continue
        lines = case.message.splitlines()
        # Pytest's explanation lines can include addresses and wall-clock timestamps.
        assertion = "\n".join(
            line for line in lines
            if line.startswith((">", "E ")) and not re.match(r"^E\s+\+", line)
        )
        failures[case.node_id] = redact_secret_values(assertion or case.message)[-800:]
        # shortcut: limit baseline prompt size; run targeted tests for other failures.
        if len(failures) == 8:
            break
    return failures


def _summary(report: TestReport) -> str:
    return redact_secret_values(
        json.dumps(
            {
                "passed": report.passed,
                "failed": report.failed,
                "error": report.error,
                "timed_out": report.timed_out,
                "exit_code": report.exit_code,
                "error_message": report.error_message,
                "cleanup_error": report.cleanup_error,
                "tests": [asdict(t) for t in report.tests if t.status != "passed"],
            },
            ensure_ascii=False,
        )
    )


REVIEW_ISSUE_CHARS = 1_500


def _review_brief(
    issue: IssueInput | IssueTicket,
    attempt: BugfixAttempt,
    report: TestReport,
    targets: Iterable[str],
) -> str:
    """Ngữ cảnh gọn cho reviewer: tóm tắt issue, chẩn đoán và kết quả test mục tiêu.

    Không gửi lại toàn bộ báo cáo test (hàng chục lỗi baseline kèm thông báo) vì reviewer
    chỉ cần biết bản vá có qua test mục tiêu và không gây hồi quy hay không.
    """
    if isinstance(issue, IssueInput):
        issue_data = {"title": issue.title, "body": issue.body[:REVIEW_ISSUE_CHARS]}
    else:
        issue_data = {
            "summary": issue.summary,
            "acceptance_criteria": issue.acceptance_criteria,
            "reproduction_steps": issue.reproduction_steps,
        }
    statuses = _statuses(report)
    return json.dumps(
        {
            "issue": issue_data,
            "coder": {
                "hypothesis": attempt.hypothesis,
                "steps": attempt.steps,
                "patch_summary": attempt.patch_summary,
            },
            "tests": {
                "passed": report.passed,
                "failed": report.failed,
                "targets": {name: statuses.get(name, "not_run") for name in targets},
                "note": "Các test còn thất bại đều đã thất bại từ baseline.",
            },
        },
        ensure_ascii=False,
    )


def _build_rag_query(issue: IssueInput | IssueTicket, signals: list[str]) -> str:
    """Combine user issue text with real failure signals (failing tests, assertions) for RAG."""
    parts: list[str] = []
    if isinstance(issue, IssueInput):
        parts.append(issue.title)
        if issue.body:
            parts.append(issue.body[:300])
    else:
        parts.append(issue.summary)
        if issue.affected_files:
            parts.append(" ".join(issue.affected_files[:5]))
    for signal in signals:
        text = signal.strip()
        if text:
            parts.append(text[:200])
    return "\n".join(parts)[:800]


def _fetch_rag_hints(
    retriever: CodebaseRetriever | None,
    query: str,
    tracer: Tracer,
    stage: str,
    *,
    top_k: int = 5,
) -> str | None:
    if retriever is None or not query.strip():
        return None
    try:
        result = retriever.retrieve(query, top_k=top_k, auto_sync=True)
    except Exception as exc:
        tracer.event("rag.error", stage=stage, error=type(exc).__name__)
        return None
    tracer.event("rag.hints", stage=stage, hits=len(result.hits))
    return result.format_hints(max_items=top_k) if result.hits else None


def build_bugfix_graph(deps: BugfixDeps):
    """Compile a graph for one invocation; budgets start when its prepare node runs."""
    tracer = deps.tracer
    deadline = 0.0
    usage = Usage()
    model = getattr(deps.llm, "model", None)
    model_limits = BugfixLimits.for_model(model)
    limits = deps.limits or model_limits
    model_window = model_limits.context_window_tokens
    context_window = limits.context_window_tokens or model_window
    if model_window is not None and context_window is not None:
        context_window = min(model_window, context_window)
    prompt_limit = model_input_limit(model, CODE_OUTPUT_RETRY_TOKENS)
    evidence: dict[str, tuple[str, str]] = {}
    reproduction_paths: set[str] = set()
    reproduced_files: dict[str, bytes] = {}
    # Nguồn của test tái hiện: do agent viết trong lượt này hay có sẵn trong repo.
    test_provenance: dict[str, list[str]] = {"agent_written": [], "repo_existing": []}

    def guard():
        check_stop(deps.stop_event)
        if time.monotonic() >= deadline:
            raise BugfixBudgetExceeded("Workflow time budget exhausted", "time")

    class BudgetedLLM:
        def __init__(self, name, client=None):
            self.stage = name
            self.client = client if client is not None else deps.llm
            self.used = 0
            self.last_input = 0
            self.diagnose = name == "diagnose"
            self.cap = deps.agent_limits.max_tokens if deps.agent_limits is not None else None
            self.max_output = (
                DIAGNOSE_OUTPUT_TOKENS if self.diagnose and model_window is None else CODE_OUTPUT_TOKENS
            )
            self.retry_output = (
                CODE_OUTPUT_TOKENS if self.max_output == DIAGNOSE_OUTPUT_TOKENS else CODE_OUTPUT_RETRY_TOKENS
            )

        def remaining(self):
            available = []
            if context_window is not None:
                available.append(context_window)
            if self.cap is not None:
                available.append(self.cap - self.used)
            return min(available, default=float("inf"))

        def needs_submission(self, messages, tools):
            if self.cap is None:
                return False
            # A high output ceiling is not a prediction of the tokens this turn will spend.
            output_estimate = min(self.max_output, 4_096)
            projected = max(estimate_tokens(messages, tools), self.last_input) + output_estimate
            # shortcut: allow for prompt growth; calibrate with provider tokenization if needed.
            # Reserve two turns for apply + submit or submit + one correction.
            return self.remaining() < 3 * projected + 1500

        def request(self, client, messages, tools, max_output):
            for attempt in (1, 2):
                guard()
                started = time.monotonic()
                call_deadline = min(deadline, started + LLM_REQUEST_TIMEOUT_SECONDS)
                tracer.event(
                    "llm.request", stage=self.stage, attempt=attempt, max_tokens=max_output,
                    timeout_seconds=round(call_deadline - started, 3),
                )
                try:
                    return _complete_before_deadline(client, messages, tools, call_deadline, deps.stop_event)
                except LLMTimeoutError:
                    remaining = max(0.0, deadline - time.monotonic())
                    retry = attempt == 1 and call_deadline < deadline and remaining > 0
                    tracer.event(
                        "llm.timeout", stage=self.stage, attempt=attempt,
                        remaining_seconds=remaining, retry=retry,
                    )
                    if retry:
                        continue
                    if call_deadline == deadline or remaining == 0:
                        raise BugfixBudgetExceeded(
                            "Workflow time budget exhausted during LLM call", "time"
                        ) from None
                    raise BugfixBudgetExceeded(
                        f"LLM timed out in {self.stage} after {attempt} attempts. "
                        "Check the model connection before retrying UC3.",
                        "model_timeout",
                    ) from None

        def complete(self, messages, tools=None):
            nonlocal usage
            guard()
            input_estimate = estimate_tokens(messages, tools)
            if prompt_limit is not None and input_estimate > prompt_limit:
                raise BugfixBudgetExceeded(
                    "Đầu vào vượt giới hạn ngữ cảnh của model "
                    f"({input_estimate} > {prompt_limit})",
                    "context",
                )
            remaining = self.remaining()
            max_output = self.max_output
            if context_window is not None or self.cap is not None:
                max_output = min(max_output, remaining - input_estimate)
            estimated = input_estimate + max(1, max_output)
            if estimated > remaining:
                kind = "context" if remaining == context_window else "tokens"
                raise BugfixBudgetExceeded(
                    f"token budget insufficient before LLM call: stage_used={self.used}, "
                    f"stage_limit={self.cap}, estimated_call={estimated}, "
                    f"remaining={remaining}, workflow_used={usage.total}",
                    kind,
                )
            client = self.client
            if hasattr(client, "max_tokens"):
                client = copy.copy(client)
                client.max_tokens = max_output
            try:
                response = self.request(client, messages, tools, max_output)
            except ToolArgumentsError as exc:
                response = exc
                if isinstance(exc, OutputLimitError) and self.max_output < self.retry_output:
                    tracer.event(
                        "llm.output_budget_retry", stage=self.stage,
                        previous_limit=self.max_output, next_limit=self.retry_output,
                    )
                    self.max_output = self.retry_output
            usage += response.usage
            self.used += response.usage.total
            self.last_input = response.usage.input_tokens
            try:
                # Do not execute tool calls from an over-budget response.
                if context_window is not None and response.usage.total > context_window:
                    raise BugfixBudgetExceeded(
                        "LLM request exceeded the model context window", "context"
                    )
                if self.cap is not None and self.used > self.cap:
                    raise BugfixBudgetExceeded("Stage token budget exhausted")
                if time.monotonic() >= deadline:
                    raise BugfixBudgetExceeded("Workflow time budget exhausted", "time")
            except BugfixBudgetExceeded:
                tracer.event(
                    "llm.call",
                    input_tokens=response.usage.input_tokens,
                    output_tokens=response.usage.output_tokens,
                    context_contents=context_contents(messages, tools),
                    cost_usd=response.cost_usd,
                    discarded=True,
                )
                raise
            if isinstance(response, ToolArgumentsError):
                raise response
            return response

    def runner(**kwargs):
        guard()
        kwargs["timeout_seconds"] = min(
            kwargs.get("timeout_seconds", 120.0), 120.0, deadline - time.monotonic()
        )
        if deps.stop_event is not None and deps.runner_fn is run_pytest:
            kwargs["stop_event"] = deps.stop_event
        return deps.runner_fn(**kwargs)

    def start_stage(state, name):
        guard()
        jail = state["workspace"].jail
        current = {}
        for path, (digest, snippet) in evidence.items():
            try:
                if hashlib.sha256(jail.resolve(path).read_bytes()).hexdigest() == digest:
                    current[path] = snippet
            except OSError:
                continue
        context = {
            **state.get("context", {}),
            "observed_code": current,
            "previous_attempts": [asdict(a) for a in state.get("attempts", [])[:-1]],
        }
        saved_tests = {}
        if name == "reproduce":
            try:
                catalog, saved_tests = recent_tests(state["workspace"])
                if catalog:
                    context["recent_reproduction_tests"] = catalog
            except (OSError, ValueError, RuntimeError) as exc:
                tracer.event("bugfix.test_archive_error", action="read", error=type(exc).__name__)
        llm = BudgetedLLM(name)
        agent_limits = deps.agent_limits or LoopLimits(max_tokens=None)
        targets = set(state.get("targets", ()))
        baseline_failures = collect_baseline_failures(state["baseline"]) if name == "patch" else {}
        mixed_evidence = bool(targets.intersection(baseline_failures)) and bool(
            targets.difference(baseline_failures)
        )
        return run_bugfix_agent(
            name,
            state["issue"],
            llm=llm,
            jail=state["workspace"].jail,
            tracer=tracer,
            project_root=deps.project_root,
            context=json.dumps(context, ensure_ascii=False),
            limits=agent_limits,
            use_ripgrep=deps.use_ripgrep,
            runner_fn=runner,
            action_guard=guard,
            max_patch_retries=2,
            initial_evidence=current,
            baseline_failures=state["context"].get("baseline_failures"),
            restrict_reproduction=True,
            recent_tests=saved_tests,
            submit_when=llm.needs_submission,
            approval_db=approval_database(state["workspace"]),
            patch_plan=DiagnoseResult.model_validate(context["plan"]) if name == "patch" else None,
            recover_reproduction=name == "reproduce",
            verify_after_patch=name == "patch",
            finish_after_edit=not mixed_evidence,
            context_window_tokens=context_window,
            output_limit_retries=1,
            agents_md=state.get("agents_md"),
            overview=state.get("repo_overview"),
            retriever=state.get("retriever"),
            baseline_root=state["workspace"].repo_src,
            rejected_hypotheses=[
                a.hypothesis
                for a in state.get("attempts", [])
                if a.status == "rejected" and a.hypothesis
            ],
        )

    def stage(state, name):
        pause = state.get("pause")
        result = pause.resume() if pause is not None else start_stage(state, name)
        guard()
        jail = state["workspace"].jail
        output = result.output.model_dump(mode="json")
        if name == "reproduce" and output["status"] == "completed":
            reproduction_paths.update(result.changed_files)
            target_paths = {node.split("::", 1)[0] for node in output["failing_tests"]}
            reproduced_files.update(
                (path, jail.resolve(path).read_bytes())
                for path in result.changed_files & target_paths
            )
            written = [
                node for node in output["failing_tests"]
                if node.split("::", 1)[0] in result.changed_files
            ]
            test_provenance["agent_written"] = written
            test_provenance["repo_existing"] = [
                node for node in output["failing_tests"] if node not in written
            ]
            tracer.event("bugfix.test_provenance", **test_provenance)
        remaining = 5250  # approximately 1,500 tokens shared across all observed snippets
        for path, snippet in result.inspected_files.items():
            if remaining <= 0:
                break
            snippet = snippet[: min(2400, remaining)]
            try:
                digest = hashlib.sha256(jail.resolve(path).read_bytes()).hexdigest()
            except OSError:
                continue
            if path in result.file_hashes and digest != result.file_hashes[path]:
                continue
            evidence[path] = (digest, snippet)
            remaining -= len(snippet)
        # Bound the complete handoff, including evidence inherited from earlier stages.
        bounded = {}
        remaining = 5250
        for path, value in reversed(list(evidence.items())):
            if remaining <= 0:
                break
            bounded[path] = (value[0], value[1][:remaining])
            remaining -= len(bounded[path][1])
        evidence.clear()
        evidence.update(bounded)
        return output

    def prepare(state):
        nonlocal deadline, usage
        deadline = time.monotonic() + limits.timeout_seconds
        usage = Usage()
        workspace = Workspace(
            deps.repo_src,
            tracer.run_id,
            deps.workspace_dir,
            overwrite=False,
            excluded_paths=deps.excluded_paths,
        )
        state["workspace"] = workspace
        baseline = runner(root=workspace.path, targets=None, raise_on_target_error=False)
        state["baseline"] = baseline
        tracer.event("bugfix.baseline", result=_summary(baseline))
        guard()
        failures = collect_baseline_failures(baseline)
        hints = []
        for case in baseline.tests:
            if case.status not in ("failed", "error"):
                continue
            hints.append((case.node_id.split("::")[0], 1))
            hints.extend(
                (path, int(line))
                for path, line in re.findall(r"([\w/.-]+\.py):(\d+)", case.message)
            )
        search = SearchCode(workspace.jail, use_ripgrep=deps.use_ripgrep)
        title = getattr(state["issue"], "title", None) or state["issue"].summary
        symbols = re.findall(r"\b([A-Za-z_]\w*)\s*\(", title)[:6]
        words = symbols or re.findall(r"[A-Za-z_]\w{3,}", title)[:6]
        if words:
            pattern = "|".join(re.escape(w) for w in words)
            if symbols:
                pattern = rf"^\s*def\s+({pattern})\s*\("
            found = search.run(search.input_model(pattern=pattern))
            if found.ok:
                matches = [
                    (path, int(line))
                    for path, line in re.findall(r"(?m)^([^:\n]+):(\d+):", found.content)
                ]
                hints = matches + hints if symbols else hints + matches
        reader = ReadFile(workspace.jail)
        left = 5250
        for path, line in hints[:8]:
            if path in evidence or left <= 0:
                continue
            try:
                read = reader.run(
                    reader.input_model(path=path, start_line=max(1, line - 4), end_line=line + 16)
                )
                if read.ok and left > 0:
                    snippet = read.content[: min(1800, left)]
                    evidence[path] = (
                        hashlib.sha256(workspace.jail.resolve(path).read_bytes()).hexdigest(),
                        snippet,
                    )
                    left -= len(snippet)
            except (OSError, ValueError):
                continue
        retriever: CodebaseRetriever | None = deps.rag_retriever
        if retriever is None and deps.rag_enabled:
            rag_db = workspace.path.parent / f".rag-{tracer.run_id}.sqlite3"
            retriever = CodebaseRetriever(
                workspace.jail,
                embedder=deps.rag_embedder,
                reranker=deps.rag_reranker,
                db_path=rag_db,
                seed_db_path=deps.rag_seed_db_path,
            )
        initial_signals = [
            f"{node} {msg[:120]}" for node, msg in list(failures.items())[:4]
        ]
        rag_hints = _fetch_rag_hints(
            retriever, _build_rag_query(state["issue"], initial_signals), tracer, "prepare"
        )
        initial_context: dict[str, object] = {"baseline_failures": failures}
        if rag_hints:
            initial_context["rag_hints"] = rag_hints
        result = {
            "workspace": workspace,
            "baseline": baseline,
            "attempts": [],
            "iteration": 0,
            "retriever": retriever,
            "agents_md": load_agents_md(workspace.jail),
            "repo_overview": repo_overview(
                workspace.jail, max_lines=120, depth=3, include_symbols=True
            ),
            "context": initial_context,
        }
        empty_suite = (
            baseline.exit_code == 5
            and not baseline.tests
            and not baseline.total
            and not baseline.error
            and not baseline.timed_out
            and baseline.cleanup_success
            and not baseline.cleanup_error
            and baseline.error_message in (None, "No tests were collected by pytest")
        )
        runner_error = next(
            (case.message or case.node_id for case in baseline.tests if case.status == "error"),
            None,
        )
        if not empty_suite and (runner_error or not _usable(baseline)):
            detail = (
                baseline.cleanup_error
                or baseline.error_message
                or runner_error
                or ("timed out" if baseline.timed_out else f"pytest exit code {baseline.exit_code}")
            )
            result.update(
                status="stopped", reason=f"Baseline tests could not run reliably: {detail}"
            )
            if baseline.timed_out:
                result["budget_stop"] = "test_timeout"
        return result

    def reproduce(state):
        if state.get("pause") is None:
            state["workspace"].checkpoint("before-reproduce")
        confirmed = deps.confirmed_baseline
        failures = state["context"]["baseline_failures"]
        if confirmed and confirmed.assertions and all(
            assertion and failures.get(node) == assertion
            for node, assertion in confirmed.assertions.items()
        ) and set(confirmed.reproduction.failing_tests) == confirmed.assertions.keys():
            reproduction = confirmed.reproduction.model_dump(mode="json")
            tracer.event(
                "bugfix.reproduction_evidence",
                source="uc1_baseline",
                targets=reproduction["failing_tests"],
            )
        else:
            if confirmed:
                tracer.event("bugfix.reproduction_evidence_changed", source="uc1_baseline")
            reproduction = stage(state, "reproduce")
        if reproduction["status"] == "blocked":
            state["workspace"].restore("before-reproduce")
            return {"status": "stopped", "reason": reproduction["blocked_reason"]}
        targets = reproduction["failing_tests"]
        if not targets:
            state["workspace"].restore("before-reproduce")
            return {"status": "stopped", "reason": "The reported bug was not reproduced"}
        return {
            "reproduction": reproduction,
            "targets": targets,
            "context": {"reproduction": reproduction},
        }

    def localize(state):
        if state.get("pause") is None:
            iteration = state["iteration"] + 1
            checkpoint = f"iteration-{iteration}"
            state["workspace"].checkpoint(checkpoint)
            # Record the active checkpoint before an agent can fail.
            state.update(
                iteration=iteration,
                checkpoint=checkpoint,
                attempts=[*state["attempts"], BugfixAttempt(iteration)],
            )
            tracer.event(
                "bugfix.observation",
                iteration=iteration,
                result=state.get("context", {}).get("test_result", state["reproduction"]),
            )
            signals = list(state.get("targets", []))[:4]
            if test_summary := state.get("context", {}).get("test_result"):
                signals.append(str(test_summary)[:300])
            rag_hints = _fetch_rag_hints(
                state.get("retriever"),
                _build_rag_query(state["issue"], signals),
                tracer,
                f"localize-{iteration}",
            )
            if rag_hints:
                state["context"] = {**state.get("context", {}), "rag_hints": rag_hints}
        localized = stage(state, "diagnose")
        attempt = state["attempts"][-1]
        attempt.hypothesis = localized["hypothesis"]
        attempt.steps = localized["steps"]
        tracer.event("bugfix.reasoning", iteration=state["iteration"], plan=localized)
        return {
            "iteration": state["iteration"],
            "checkpoint": state["checkpoint"],
            "attempts": state["attempts"],
            "context": {**state["context"], "plan": localized},
        }

    def patch(state):
        patched = stage(state, "patch")
        state["attempts"][-1].patch_summary = patched["summary"]
        tracer.event("bugfix.action", iteration=state["iteration"], result=patched)
        return {}

    def reproduction_still_red(state) -> bool:
        """Test tái hiện agent tự viết rồi sửa lại vẫn phải đỏ trên code chưa sửa.

        Agent được sửa test của chính nó (ví dụ kỳ vọng sai), nhưng không được biến nó
        thành test luôn đúng: chạy bản test mới trên code ở checkpoint đầu vòng sửa.
        """
        workspace = state["workspace"]
        edited: dict[str, bytes | None] = {}
        for path, original in reproduced_files.items():
            file = workspace.jail.resolve(path)
            current = file.read_bytes() if file.is_file() else None
            if current != original:
                edited[path] = current
        if not edited:
            return True
        targets = [node for node in state["targets"] if node.split("::", 1)[0] in edited]
        if not targets or None in edited.values():
            tracer.event("bugfix.reproduction_recheck", tests=targets, still_red=False)
            return False
        snapshot = f"recheck-{len(workspace.list_checkpoints())}"
        workspace.checkpoint(snapshot)
        try:
            workspace.restore(state["checkpoint"], preserve_deps=True)
            for path, content in edited.items():
                workspace.jail.resolve(path).write_bytes(content)
            report = runner(root=workspace.path, targets=targets, raise_on_target_error=False)
        finally:
            workspace.restore(snapshot, preserve_deps=True)
        statuses = _statuses(report)
        red = all(statuses.get(node) == "failed" for node in targets)
        tracer.event("bugfix.reproduction_recheck", tests=targets, still_red=red)
        return red

    def test(state):
        report = runner(root=state["workspace"].path, targets=None, raise_on_target_error=False)
        state["report"] = report
        summary = _summary(report)
        state["attempts"][-1].test_summary = summary
        tracer.event("bugfix.test_result", iteration=state["iteration"], result=summary)
        guard()
        baseline = _statuses(state["baseline"])
        statuses = _statuses(report)
        previously_passing = {node for node, value in baseline.items() if value == "passed"}
        required = set(state["targets"]) | previously_passing
        failing = {node for node, value in statuses.items() if value == "failed"}
        usable = _usable(report)
        success = (
            usable
            and not report.error
            and "error" not in statuses.values()
            and report.exit_code == int(bool(failing))
            and report.failed == sum(case.status == "failed" for case in report.tests)
            and all(baseline.get(node) == "failed" for node in failing)
            and all(statuses.get(node) == "passed" for node in required)
        )
        reason = "" if success else "Target tests failed, disappeared, skipped or caused regression"
        if success and not reproduction_still_red(state):
            success = False
            reason = (
                "Test tái hiện đã bị sửa và không còn đỏ trên code chưa sửa, "
                "nên không còn chứng minh được lỗi"
            )
        if not usable:
            reason = "Test runner did not complete reliably"
        if success:
            state["attempts"][-1].status = "verified"
            if failing:
                reason = (
                    "Test mục tiêu đạt và các test vốn đạt vẫn đạt. "
                    f"Còn {len(failing)} test đã thất bại từ baseline."
                )
        return {
            "report": report,
            "status": "success" if success else "retry",
            "reason": reason,
            "context": {**state["context"], "test_result": summary},
        }

    def rollback(state):
        attempt = state["attempts"][-1]
        if _usable(state["report"]):
            attempt.rejected_reason = state["reason"]
            attempt.status = "rejected"
        else:
            attempt.stop_reason = state["reason"]
        state["workspace"].restore(state["checkpoint"])
        tracer.event("bugfix.rollback", iteration=state["iteration"], reason=state["reason"])
        guard()
        if state["iteration"] >= limits.max_iterations:
            return {
                "status": "stopped", "reason": "Maximum repair iterations reached",
                "budget_stop": "rounds",
            }
        if not _usable(state["report"]):
            if state["report"].timed_out:
                return {"status": "stopped", "budget_stop": "test_timeout"}
            return {"status": "stopped"}
        if limits.max_tokens is not None and usage.total >= limits.max_tokens:
            tracer.event(
                "bugfix.token_budget", iteration=state["iteration"],
                input_tokens=usage.input_tokens, output_tokens=usage.output_tokens,
                max_tokens=limits.max_tokens,
            )
            return {
                "status": "stopped",
                "budget_stop": "tokens",
                "reason": f"Workflow token budget reached after repair round {state['iteration']} "
                f"({usage.total:,}/{limits.max_tokens:,} tokens).",
            }
        return {"status": "retry"}

    def failure_report(state, attempts, rejected):
        kind = state["budget_stop"]
        tried = []
        baseline = state.get("baseline")
        if baseline is not None:
            tried.append(
                "Bộ test trước khi sửa đã chạy tới giới hạn thời gian."
                if baseline.timed_out else "Đã chạy bộ test trước khi sửa."
            )
        targets = state.get("targets", [])
        if targets:
            tried.append(f"Đã xác nhận lỗi bằng {len(targets)} test mục tiêu.")
        for attempt in attempts:
            parts = [attempt.patch_summary]
            if attempt.status == "rejected":
                parts.append("Bản sửa không qua kiểm thử và đã được hoàn tác.")
            elif attempt.hypothesis:
                parts.append("Đã chẩn đoán nguyên nhân.")
            if attempt.test_summary and attempt.status == "unverified":
                parts.append("Đã chạy lại bộ test. Kết quả lượt sửa chưa được xác nhận.")
            if any(parts):
                tried.append(f"Vòng {attempt.iteration}. " + " ".join(filter(None, parts)))
        stage = {
            "prepare": "chạy bộ test trước khi sửa",
            "reproduce": "tái hiện lỗi",
            "localize": "định vị nguyên nhân",
            "patch": "chuẩn bị hoặc áp dụng bản vá",
            "test": "chạy lại bộ test",
        }.get(state.get("stopped_stage"))
        if stage:
            stop = f"Dừng ở bước {stage}."
            if actions := state.get("stopped_actions"):
                stop += " Đã thử " + ", ".join(actions) + "."
            tried.append(stop)
        if kind == "model_timeout":
            next_step = "Kiểm tra kết nối tới model rồi chạy lại."
        elif kind == "test_timeout":
            next_step = "Chạy riêng các test liên quan để xác định test nào bị chậm."
        elif kind == "context":
            next_step = "Thu hẹp phạm vi cần đọc vào các tệp và test liên quan trực tiếp đến lỗi."
        elif rejected:
            next_step = "Xem test mục tiêu còn lỗi và thử hướng sửa khác dựa trên kết quả kiểm thử."
        elif targets:
            next_step = "Dùng test mục tiêu để tiếp tục kiểm chứng hướng sửa."
        else:
            next_step = "Cung cấp lệnh tái hiện và kết quả mong đợi để chạy lại với phạm vi rõ hơn."
        return BudgetFailureReport(
            limit=kind, tried=tried, rejected_hypotheses=rejected, next_steps=[next_step],
        )

    cache = ":(exclude,glob)**/.pytest_cache/**"

    def review(state):
        workspace = state["workspace"]
        issue = state["issue"]
        title = issue.title if isinstance(issue, IssueInput) else issue.summary
        context = _review_brief(
            issue, state["attempts"][-1], state["report"], state.get("targets", ())
        )
        last_report = state["report"]

        def candidate():
            return workspace.diff(pathspecs=(cache,))

        def revise(report, index):
            nonlocal last_report
            previous = candidate()
            execution = propose_review_revision(
                workspace, previous, report, context,
                ReviewDeps(
                    BudgetedLLM("review-coder"), tracer, limits=deps.agent_limits, guard=guard,
                ),
            )
            args = ApplyPatchArgs(
                patch=execution.result.patch, explanation=execution.result.explanation,
            )
            decision = ToolPolicy({"apply_patch"}, workspace_root=workspace.path).check(
                "apply_patch", args.model_dump()
            )
            if not decision.allowed:
                raise ReviewRevisionBlocked(decision.reason)
            checkpoint = workspace.checkpoint(f"review-before-{index}")
            verified = False
            try:
                guard()
                applied = ApplyPatch(workspace.jail, baseline_root=workspace.repo_src).run(args)
                if not applied.ok:
                    raise ReviewRevisionBlocked(applied.content)
                revised = candidate()
                if revised == previous:
                    raise ReviewRevisionBlocked("Coder chưa tạo được diff mới.")
                checked = test({**state})
                if checked["status"] != "success" or candidate() != revised:
                    raise ReviewRevisionBlocked("Bản sửa review chưa qua kiểm tra hồi quy.")
                last_report = checked["report"]
                verified = True
                return revised, json.dumps(
                    {"task": context, "revision": execution.result.summary,
                     "tests": _summary(last_report)}, ensure_ascii=False,
                )
            finally:
                if not verified:
                    workspace.restore(checkpoint, preserve_deps=True)

        outcome = run_review(
            workspace, candidate(), context,
            ReviewDeps(
                BudgetedLLM("reviewer", deps.review_llm), tracer, project_root=deps.project_root,
                limits=deps.agent_limits, use_ripgrep=deps.use_ripgrep, guard=guard,
            ),
            title=title, revise=revise,
        )
        if outcome.status == "approved" and candidate() != outcome.diff:
            raise ValueError("Workspace changed since code review")
        return {
            "review": outcome, "report": last_report,
            "status": "success" if outcome.status == "approved" else outcome.status,
            "reason": state["reason"] if outcome.status == "approved" else outcome.message,
        }

    def finish(state):
        if deps.rag_retriever is None and state.get("retriever") is not None:
            try:
                state["retriever"].close()
            except Exception:
                pass
        success = state.get("status") == "success"
        attempts = state.get("attempts", [])
        diff = test_diff = ""
        if success:
            workspace = state["workspace"]
            paths = sorted(reproduction_paths)
            diff = workspace.diff(
                pathspecs=(cache, *(f":(exclude,literal){path}" for path in paths))
            )
            if paths:
                test_diff = workspace.diff(
                    pathspecs=(cache, *(f":(literal){path}" for path in paths))
                )
        rejected = [a.hypothesis for a in attempts if a.status == "rejected" and a.hypothesis]
        outcome = BugfixOutcome(
            status="success" if success else state.get("status", "error"),
            message=redact_secret_values(state.get("reason") or "Repair verified by full tests"),
            attempts=attempts,
            rejected_hypotheses=rejected,
            next_steps=[]
            if success
            else [
                "Inspect the failing test evidence and rejected hypotheses.",
                "Verify test environment and supply a new hypothesis or additional reproduction.",
            ],
            diff=diff,
            test_diff=test_diff,
            reproduction_tests={k: list(v) for k, v in test_provenance.items()},
            workspace_path=state["workspace"].path if "workspace" in state else None,
            baseline=state.get("baseline"),
            final_report=state.get("report"),
            run_id=tracer.run_id,
            trace_path=tracer.path,
            totals=tracer.totals(),
            failure_report=(
                failure_report(state, attempts, rejected) if state.get("budget_stop") else None
            ),
            review=state.get("review"),
        )
        if success and reproduced_files:
            try:
                issue = state["issue"]
                title = issue.title if isinstance(issue, IssueInput) else issue.summary
                saved = save_tests(state["workspace"], title, reproduced_files, state["targets"])
                if saved:
                    outcome.test_archive_path, files = saved
                    tracer.event("bugfix.test_archive_saved", files=files)
            except (OSError, PathViolation, ValueError, RuntimeError) as exc:
                tracer.event("bugfix.test_archive_error", action="save", error=type(exc).__name__)
        return {"outcome": outcome}

    def traced(name, fn):
        def node(state):
            nonlocal deadline
            if state.get("pause") is not None:
                deadline += time.monotonic() - state["paused_at"]
            first_event = len(tracer.events)
            try:
                with tracer.span("node", name=f"bugfix.{name}"):
                    return {**fn(state), "pause": None, "paused_node": None}
            except BugfixStagePaused as pause:
                return {
                    **state, "pause": pause, "paused_node": name, "paused_at": time.monotonic()
                }
            except (
                OperationStopped,
                LoopError,
                LLMError,
                RunnerError,
                OSError,
                ValueError,
                RuntimeError,
                WorkspaceError,
            ) as exc:
                # No candidate edits survive a controlled failure, including partial writes.
                workspace = state.get("workspace")
                if workspace:
                    checkpoint = state.get("checkpoint", "before-reproduce")
                    if checkpoint not in workspace.list_checkpoints():
                        checkpoint = "base"
                    if checkpoint in workspace.list_checkpoints():
                        workspace.restore(checkpoint)
                        tracer.event("bugfix.rollback", checkpoint=checkpoint)
                reason = redact_secret_values(f"{type(exc).__name__}: {exc}")
                if isinstance(exc, OperationStopped):
                    reason = "Đã dừng theo yêu cầu."
                events = tracer.events[first_event:]
                actions = [e["name"] for e in events if e["kind"] == "tool.call"]
                reason += f". Stage {name}; tools used: {', '.join(actions) or 'none'}."
                rejected = next(
                    (
                        e
                        for e in reversed(events)
                        if e["kind"] in ("submit.invalid", "guard.block")
                        or (e["kind"] == "tool.call" and not e["ok"])
                    ),
                    None,
                )
                if rejected:
                    detail = (
                        rejected.get("errors")
                        or rejected.get("reason")
                        or rejected.get("result", "")
                    )
                    if detail and detail not in reason:
                        reason += " Last reported error: " + redact_secret_values(detail[:500])
                if state.get("attempts"):
                    attempt = state["attempts"][-1]
                    attempt.stop_reason = reason
                    if name == "patch" and not attempt.patch_summary:
                        edited = sorted({
                            event["arguments"]["path"] for event in events
                            if event["kind"] == "tool.call" and event.get("name") == "apply_patch"
                            and event.get("ok") and event.get("arguments", {}).get("path")
                        })
                        if edited:
                            attempt.patch_summary = (
                                "Đã áp diff trước khi dừng và hoàn tác ở " + ", ".join(edited) + "."
                            )
                budget = None
                if isinstance(exc, BugfixBudgetExceeded):
                    budget = exc.kind
                elif isinstance(exc, TokenBudgetExceeded):
                    budget = "tokens"
                elif isinstance(exc, StepLimitExceeded):
                    budget = "steps"
                action_labels = {
                    "read_file": "đọc tệp",
                    "search_code": "tìm trong mã nguồn",
                    "run_tests": "chạy test",
                }
                return {
                    **state,
                    "pause": None,
                    "paused_node": None,
                    "status": "stopped" if isinstance(exc, (LoopError, OperationStopped)) else "error",
                    "reason": reason,
                    **({
                        "budget_stop": budget,
                        "stopped_stage": name,
                        "stopped_actions": list(dict.fromkeys(
                            action_labels[action] for action in actions if action in action_labels
                        )),
                    } if budget else {}),
                }

        return node

    graph = StateGraph(BugfixState)
    nodes = {
        "prepare": prepare,
        "reproduce": reproduce,
        "localize": localize,
        "patch": patch,
        "test": test,
        "rollback": rollback,
        "review": review,
        "finish": finish,
    }
    for name, fn in nodes.items():
        graph.add_node(name, traced(name, fn) if name != "finish" else fn)
    graph.add_conditional_edges(START, lambda state: state.get("paused_node") or "prepare")

    def next_node(state, following):
        if state.get("pause") is not None:
            return END
        return "finish" if state.get("status") in {"stopped", "error"} else following

    for current, following in [
        ("prepare", "reproduce"),
        ("reproduce", "localize"),
        ("localize", "patch"),
        ("patch", "test"),
    ]:
        graph.add_conditional_edges(
            current, lambda state, following=following: next_node(state, following)
        )
    graph.add_conditional_edges(
        "test", lambda s: {"retry": "rollback", "success": "review"}.get(s["status"], "finish")
    )
    graph.add_conditional_edges(
        "rollback", lambda s: "localize" if s["status"] == "retry" else "finish"
    )
    graph.add_edge("finish", END)
    graph.add_edge("review", "finish")
    return graph.compile()


def run_bugfix(issue: IssueInput | IssueTicket, deps: BugfixDeps) -> BugfixOutcome:
    if isinstance(issue, IssueTicket) and issue.route is not Route.FIX:
        raise ValueError("bugfix requires route=fix")
    deps.tracer.event("run.start", workflow="bugfix")
    graph = build_bugfix_graph(deps)

    def drive(initial: BugfixState) -> BugfixOutcome:
        state = graph.invoke(initial, {"recursion_limit": 100})
        pause = state.get("pause")
        if pause is not None:
            workspace = state["workspace"]
            approval = WorkflowApproval(
                pause.request, approval_database(workspace), workspace.path, deps.tracer
            )
            # shortcut: the active UC-03 graph lives in-process until a durable graph store exists.
            lock = Lock()
            resumed = False

            def resume() -> BugfixOutcome:
                nonlocal resumed
                with lock:
                    if resumed:
                        raise ValueError("This bugfix approval was already resumed")
                    with ApprovalStore(approval.db_path) as store:
                        request = store.get_request(approval.request.request_id)
                    if request.status == ApprovalStatus.PENDING:
                        return outcome
                    Workspace.reopen(workspace.repo_src, workspace.run_id, workspace.base_dir)
                    resumed = True
                    return drive(state)

            outcome = BugfixOutcome(
                status="awaiting_approval",
                message=str(pause),
                attempts=state["attempts"],
                workspace_path=workspace.path,
                baseline=state["baseline"],
                run_id=deps.tracer.run_id,
                trace_path=deps.tracer.path,
                totals=deps.tracer.totals(),
            )
            outcome.approval = approval
            outcome._resume = resume
            return outcome
        outcome = state["outcome"]
        deps.tracer.event(
            "run.end",
            workflow="bugfix",
            status=outcome.status,
            message=outcome.message,
            iterations=len(outcome.attempts),
        )
        if outcome.status == "awaiting_review_decision":
            outcome.accept_review = _accept_once(state)
        return outcome

    def _accept_once(state: BugfixState) -> Callable[[], BugfixOutcome]:
        """Người dùng nhận bản vá: bản vá đã qua toàn bộ test, chỉ còn finding của reviewer."""
        lock = Lock()
        accepted = False

        def accept() -> BugfixOutcome:
            nonlocal accepted
            with lock:
                if accepted:
                    raise ValueError("This review decision was already made")
                accepted = True
            workspace = state["workspace"]
            Workspace.reopen(workspace.repo_src, workspace.run_id, workspace.base_dir)
            deps.tracer.event("review.user_decision", choice="accept")
            return drive({
                **state, "status": "success", "paused_node": "finish",
                "reason": "Người dùng chấp nhận bản vá đã qua test; finding của reviewer "
                          "được giữ lại để tham khảo.",
            })

        return accept

    return drive({"issue": issue})
