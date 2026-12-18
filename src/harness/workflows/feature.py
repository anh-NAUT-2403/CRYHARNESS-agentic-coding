"""UC-04: durable, sequential implementation with write-ahead patches and resume."""

from __future__ import annotations

import hashlib
import json
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from threading import Event
from typing import Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph

from harness.agents.feature_implementer import (
    file_hash,
    plan_feature,
    prepare_step,
    run_feature_step,
)
from harness.agents.hints import load_agents_md, repo_overview
from harness.agents.loop import LoopLimits, OutputLimitRetriesExhausted, SchemaRepairExhausted
from harness.cancellation import OperationStopped, stoppable_client
from harness.llm import LLMClient
from harness.rag.embedder import Embedder
from harness.rag.reranker import Reranker
from harness.rag.retriever import CodebaseRetriever
from harness.safety import ApprovalGate, ToolPolicy, redact_secret_values
from harness.safety.unified_diff import NO_NEWLINE, parse_unified_diff
from harness.sandbox import Workspace
from harness.sandbox.runner import TestReport, run_pytest
from harness.schemas import IssueInput, IssueTicket, Route
from harness.schemas.approval import ApprovalStatus, PolicyEffect
from harness.schemas.feature import (
    FeatureReviewState,
    FeatureTask,
    PlanStep,
    StepExecution,
    StepStatus,
    TaskStatus,
)
from harness.schemas.review import ReviewUserDecision
from harness.state import ApprovalStore, FeatureStore, TaskNotFoundError
from harness.state.compaction import CompactionPolicy, compact_task
from harness.state.memory_store import DEFAULT_MEMORY_DB_PATH, RepoMemory
from harness.tools import (
    DEFAULT_COMMAND_ALLOWLIST,
    ApplyPatch,
    RunCommand,
    RunCommandArgs,
    RunTests,
)
from harness.tools.patch import ApplyPatchArgs
from harness.tools.test_runner import RunTestsArgs
from harness.tracing import Tracer

from .approval import WorkflowApproval, approval_database
from .review import (
    ReviewDeps,
    ReviewOutcome,
    ReviewRevisionBlocked,
    diff_digest,
    propose_review_revision,
    run_review,
)


@dataclass
class FeatureDeps:
    llm: LLMClient
    repo_src: str | Path
    tracer: Tracer
    store: FeatureStore
    workspace_dir: str | Path = ".workspaces"
    agent_limits: LoopLimits | None = None
    use_ripgrep: bool = True
    runner_fn: Callable[..., TestReport] = run_pytest
    compaction_policy: CompactionPolicy = field(default_factory=CompactionPolicy)
    memory_db_path: str | Path = DEFAULT_MEMORY_DB_PATH
    compact_at_tokens: int | None = None
    excluded_paths: frozenset[Path] = frozenset()
    pause_requested: Callable[[], bool] | None = None
    stop_event: Event | None = None
    prepare_tests: Callable[[], None] | None = None
    max_test_retries: int = 0
    command_runner_fn: Callable[..., Any] | None = None
    rag_enabled: bool = False
    rag_retriever: CodebaseRetriever | None = None
    rag_embedder: Embedder | None = None
    rag_reranker: Reranker | None = None
    rag_seed_db_path: str | Path | None = None
    review_llm: LLMClient | None = None


@dataclass
class FeatureOutcome:
    status: Literal["success", "stopped", "error", "awaiting_approval", "awaiting_review_decision"]
    message: str
    task_id: str
    task: FeatureTask | None = None
    workspace_path: Path | None = None
    diff: str = ""
    approval: WorkflowApproval | None = None
    review: ReviewOutcome | None = None


class _PatchRejected(ValueError):
    pass


def _pending_patch(workspace: Workspace, execution: StepExecution) -> str:
    """Skip exact post-images; refuse drift; resume a partially applied multi-file patch."""
    pending = []
    for patch in (
        parse_unified_diff(execution.result.patch) if execution.result.patch.strip() else []
    ):
        path = workspace.jail.resolve(patch.path)
        name = workspace.jail.relative(path)
        current = file_hash(workspace.jail, name)
        if current == execution.after[name]:
            continue
        if current != execution.before[name]:
            raise ValueError(f"Workspace drift at {name}; refusing to overwrite unexpected content")
        old = json.dumps("a/" + patch.old_path) if patch.old_path is not None else "/dev/null"
        new = json.dumps("b/" + patch.new_path) if patch.new_path is not None else "/dev/null"
        pending.append(f"--- {old}\n+++ {new}\n")
        for hunk in patch.hunks:
            pending.append(
                f"@@ -{hunk.old_start},{hunk.old_count} +{hunk.new_start},{hunk.new_count} @@\n"
            )
            pending.extend(
                line if line.endswith("\n") else line + "\n" + NO_NEWLINE + "\n"
                for line in hunk.lines
            )
    return "".join(pending)


def _clean_workspace_diff(workspace: Workspace, *, redact: bool = True) -> str:
    """Return workspace diff against base without transient test or cache artifacts."""
    chunks: list[str] = []
    skip = False
    for line in workspace.diff("base").splitlines(keepends=True):
        if line.startswith("diff --git "):
            skip = any(
                tag in line
                for tag in (
                    "/.pytest_cache/",
                    "/__pycache__/",
                    "/.mypy_cache/",
                    "/.ruff_cache/",
                    "/.deps/",
                )
            )
        if not skip:
            chunks.append(line)
    diff = "".join(chunks)
    return redact_secret_values(diff) if redact else diff


def _apply_step_patch(
    workspace: Workspace,
    deps: FeatureDeps,
    task_id: str,
    index: int,
    execution: StepExecution,
    *,
    save_fn: Callable[[StepExecution], object] | None = None,
) -> tuple[StepExecution, WorkflowApproval | None]:
    proposal = ApplyPatchArgs(
        patch=execution.result.patch, explanation=execution.result.explanation
    )

    def apply(_name, arguments, _checkpoint):
        nonlocal execution
        approved = ApplyPatchArgs.model_validate(arguments)
        if approved != proposal:
            if any(
                file_hash(workspace.jail, name) != digest
                for name, digest in execution.before.items()
            ):
                raise ValueError("Workspace changed since the original patch was proposed")
            amended = execution.result.model_copy(update=approved.model_dump())
            execution = prepare_step(amended, workspace.jail, baseline_root=workspace.repo_src)
            if save_fn is not None:
                save_fn(execution)
            else:
                deps.store.save_step_execution(task_id, index, execution)
        pending = _pending_patch(workspace, execution)
        if pending:
            result = ApplyPatch(
                workspace.jail, baseline_root=workspace.repo_src
            ).run(approved.model_copy(update={"patch": pending}))
            if not result.ok:
                raise _PatchRejected(result.content)
        return {"ok": True}

    db_path = approval_database(workspace)
    policy = ToolPolicy({"apply_patch"}, workspace_root=workspace.path)
    with ApprovalStore(db_path) as store:
        gate = ApprovalGate(policy, store, deps.tracer)
        # The step index identifies the saved review after a restart.
        request = next(
            (
                request
                for request in reversed(store.list_requests(run_id=workspace.run_id))
                if request.tool_name == "apply_patch"
                and request.checkpoint is not None
                and request.checkpoint.step == index
                and (
                    request.status not in {ApprovalStatus.EXECUTED, ApprovalStatus.REJECTED}
                    or ApplyPatchArgs.model_validate(
                        request.edited_arguments
                        if request.edited_arguments is not None
                        else request.arguments
                    )
                    == proposal
                )
            ),
            None,
        )
        if request is None:
            decision = gate.evaluate_action(
                workspace.run_id, index, "apply_patch", proposal.model_dump(), executor=apply
            )
            if decision.effect == PolicyEffect.ALLOW:
                return execution, None
            request = decision.request
            if request is None:
                raise _PatchRejected("Patch was previously rejected")
        if request.status in {ApprovalStatus.APPROVED, ApprovalStatus.EDITED_AND_APPROVED}:
            request = gate.resume(request.request_id, apply).request
        if request.status == ApprovalStatus.EXECUTED:
            return execution, None
        reviewed_arguments = (
            request.edited_arguments
            if request.edited_arguments is not None
            else request.arguments
        )
        if (
            request.status == ApprovalStatus.BLOCKED
            and store.get_audit_logs(request_id=request.request_id)[-1].action == "execution_claimed"
            and ApplyPatchArgs.model_validate(reviewed_arguments) == proposal
            and execution.after
            and all(
                file_hash(workspace.jail, name) == digest
                for name, digest in execution.after.items()
            )
        ):
            # A prior attempt wrote the journaled patch before exiting; do not write it again.
            store.complete_execution(request.request_id, {"ok": True, "recovered": True})
            deps.tracer.event("feature.patch_recovered", request_id=request.request_id)
            return execution, None
        return execution, WorkflowApproval(request, db_path, workspace.path, deps.tracer)


_TRANSIENT_DIFF_PARTS = frozenset({".pytest_cache", "__pycache__", ".mypy_cache", ".ruff_cache", ".deps"})


def _sync_step_hashes(workspace: Workspace, execution: StepExecution) -> None:
    """Sync execution.after with current workspace file hashes after a command succeeds."""
    touched: set[str] = set(execution.after)
    for line in workspace.diff("base").splitlines():
        if line.startswith("diff --git "):
            parts = line.split(" b/", 1)
            if len(parts) == 2:
                rel = parts[1].strip()
                if not any(seg in _TRANSIENT_DIFF_PARTS for seg in Path(rel).parts):
                    touched.add(rel)
    for rel in touched:
        try:
            execution.after[rel] = file_hash(workspace.jail, rel)
        except Exception:
            continue


def _run_step_commands(
    workspace: Workspace,
    deps: FeatureDeps,
    task_id: str,
    index: int,
    execution: StepExecution,
    *,
    save_fn: Callable[[StepExecution], object] | None = None,
) -> tuple[StepExecution, WorkflowApproval | None, str | None]:
    """Run step CLI commands in Docker sandbox via UC-05 ApprovalGate with Git rollback."""
    def save() -> None:
        if save_fn is not None:
            save_fn(execution)
        else:
            deps.store.save_step_execution(task_id, index, execution)

    # Recover cleanly if a previous command was interrupted before completing.
    if execution.command_checkpoint is not None:
        workspace.restore(execution.command_checkpoint, preserve_deps=True)
        deps.tracer.event(
            "feature.command.rollback",
            task_id=task_id,
            step_index=index,
            checkpoint=execution.command_checkpoint,
            reason="interrupted",
        )
        execution.command_checkpoint = None
        save()

    commands = execution.result.commands
    if not commands or execution.commands_done >= len(commands):
        return execution, None, None

    db_path = approval_database(workspace)
    policy = ToolPolicy(
        {"run_command"},
        workspace_root=workspace.path,
        command_allowlist=DEFAULT_COMMAND_ALLOWLIST,
    )
    tool = RunCommand(workspace.jail, runner_fn=deps.command_runner_fn)

    for cmd_idx in range(execution.commands_done, len(commands)):
        cmd_text = commands[cmd_idx]
        step_key = f"{index}:cmd:{cmd_idx}"
        proposal = RunCommandArgs(command=cmd_text)

        def execute_cmd(_name, arguments, _checkpoint):
            validated = RunCommandArgs.model_validate(arguments)
            pre_ckpt = workspace.checkpoint(f"pre-cmd-{index}-{cmd_idx}-{uuid.uuid4().hex[:8]}")
            execution.command_checkpoint = pre_ckpt
            save()
            deps.tracer.event(
                "feature.command.start",
                task_id=task_id,
                step_index=index,
                command_index=cmd_idx,
                command=validated.command,
                checkpoint=pre_ckpt,
            )
            try:
                res = tool.run(validated)
            except BaseException:
                workspace.restore(pre_ckpt, preserve_deps=True)
                execution.command_checkpoint = None
                save()
                deps.tracer.event(
                    "feature.command.rollback",
                    task_id=task_id,
                    step_index=index,
                    command_index=cmd_idx,
                    checkpoint=pre_ckpt,
                    reason="exception",
                )
                raise

            if not res.ok:
                workspace.restore(pre_ckpt, preserve_deps=True)
                execution.command_checkpoint = None
                save()
                deps.tracer.event(
                    "feature.command.rollback",
                    task_id=task_id,
                    step_index=index,
                    command_index=cmd_idx,
                    checkpoint=pre_ckpt,
                    reason="failed",
                    detail=redact_secret_values(res.content)[:500],
                )
                return {"ok": False, "content": res.content}

            execution.command_checkpoint = None
            execution.commands_done = cmd_idx + 1
            _sync_step_hashes(workspace, execution)
            save()
            deps.tracer.event(
                "feature.command.done",
                task_id=task_id,
                step_index=index,
                command_index=cmd_idx,
                command=validated.command,
            )
            return {"ok": True, "content": res.content}

        with ApprovalStore(db_path) as store:
            gate = ApprovalGate(policy, store, deps.tracer)
            request = next(
                (
                    item
                    for item in reversed(store.list_requests(run_id=workspace.run_id))
                    if item.tool_name == "run_command"
                    and item.checkpoint is not None
                    and item.checkpoint.step == step_key
                    and (
                        item.status not in {ApprovalStatus.EXECUTED, ApprovalStatus.REJECTED}
                        or RunCommandArgs.model_validate(
                            item.edited_arguments
                            if item.edited_arguments is not None
                            else item.arguments
                        )
                        == proposal
                    )
                ),
                None,
            )
            if request is None:
                decision = gate.evaluate_action(
                    workspace.run_id,
                    step_key,
                    "run_command",
                    proposal.model_dump(),
                    executor=execute_cmd,
                )
                if decision.effect == PolicyEffect.ALLOW:
                    res_data = decision.execution_result
                    if isinstance(res_data, dict) and not res_data.get("ok", True):
                        return execution, None, str(res_data.get("content", "Command failed"))
                    continue
                request = decision.request
                if request is None:
                    raise _PatchRejected("Command was previously rejected")
            if request.status in {ApprovalStatus.APPROVED, ApprovalStatus.EDITED_AND_APPROVED}:
                resumed = gate.resume(request.request_id, execute_cmd)
                request = resumed.request
                res_data = resumed.execution_result
                if isinstance(res_data, dict) and not res_data.get("ok", True):
                    return execution, None, str(res_data.get("content", "Command failed"))
            if request.status == ApprovalStatus.EXECUTED:
                res_data = request.execution_result
                if isinstance(res_data, dict) and not res_data.get("ok", True):
                    return execution, None, str(res_data.get("content", "Command failed"))
                if execution.commands_done <= cmd_idx:
                    execution.commands_done = cmd_idx + 1
                    _sync_step_hashes(workspace, execution)
                    save()
                continue
            return execution, WorkflowApproval(request, db_path, workspace.path, deps.tracer), None

    return execution, None, None


def _run_checks(
    workspace: Workspace,
    deps: FeatureDeps,
    targets: list[str],
    *,
    stage: str,
) -> tuple[bool, str]:
    if deps.prepare_tests is not None:
        deps.prepare_tests()
    reports = []

    def runner(**kwargs):
        if deps.stop_event is not None and deps.stop_event.is_set():
            raise OperationStopped()
        if deps.stop_event is not None and deps.runner_fn is run_pytest:
            kwargs["stop_event"] = deps.stop_event
        report = deps.runner_fn(**kwargs)
        reports.append(report)
        return report

    tool = RunTests(workspace.path, runner_fn=runner)
    outputs = []
    for target in targets or [None]:
        result = tool.run(RunTestsArgs(target=target))
        if deps.stop_event is not None and deps.stop_event.is_set():
            raise OperationStopped()
        outputs.append(redact_secret_values(result.content))
        report = reports[-1] if reports else None
        passed = bool(
            result.ok
            and report is not None
            and any(t.status == "passed" for t in report.tests)
        )
        deps.tracer.event(
            "feature.tests",
            stage=stage,
            target=target or "all",
            passed=passed,
            total=report.total if report else 0,
            passed_count=report.passed if report else 0,
            failed=report.failed if report else 0,
            errors=report.error if report else 0,
            skipped=report.skipped if report else 0,
            exit_code=report.exit_code if report else None,
        )
        if not passed:
            return False, "\n".join(outputs)
        reports.clear()
    return True, "\n".join(outputs)


def _refresh_summary(task: FeatureTask, deps: FeatureDeps) -> FeatureTask:
    summary = compact_task(task, deps.store.get_progress_log(task.task_id), deps.compaction_policy)
    if summary == task.context_summary:
        return task
    updated = deps.store.update_task(task.model_copy(update={"context_summary": summary}))
    deps.tracer.event("context.compacted", task_id=task.task_id, steps=len(task.steps))
    return updated


def _feature_rag_hints(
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
        result = retriever.retrieve(query[:800], top_k=top_k, auto_sync=True)
    except Exception as exc:
        tracer.event("rag.error", stage=stage, error=type(exc).__name__)
        return None
    tracer.event("rag.hints", stage=stage, hits=len(result.hits))
    return result.format_hints(max_items=top_k) if result.hits else None


class FeatureGraphState(TypedDict, total=False):
    request: IssueInput | IssueTicket | None
    request_json: str
    source: Path
    expected_path: Path
    unstarted: bool
    task: FeatureTask | None
    workspace: Workspace | None
    retriever: CodebaseRetriever | None
    agent_args: dict[str, Any]
    expected: dict[str, str | None]
    step_index: int | None
    last_execution: StepExecution | None
    go_review: bool
    outcome: FeatureOutcome | None


def _review_feature(
    workspace: Workspace, task: FeatureTask, deps: FeatureDeps, guard: Callable[[], None],
) -> tuple[ReviewOutcome, WorkflowApproval | None]:
    def candidate() -> str:
        return _clean_workspace_diff(workspace, redact=False)

    diff = candidate()
    progress = task.review or FeatureReviewState(diff_digest=diff_digest(diff))
    pending = progress.revisions[-1] if progress.revisions else None
    if progress.decision_message is not None:
        return ReviewOutcome(
            "awaiting_review_decision", progress.decision_message, report=progress.report,
        ), None
    if (pending is None or pending.tests_passed) and diff_digest(diff) != progress.diff_digest:
        raise ValueError("Feature workspace changed since review was saved")

    def save() -> None:
        deps.store.update_task(task.model_copy(update={"review": progress}))

    def save_report(report):
        progress.report = report
        save()

    context = {
        "request": json.loads(task.request_json) if task.request_json else task.title,
        "objective": task.objective,
        "acceptance_criteria": task.acceptance_criteria,
        "implemented": [step.execution.result.summary for step in task.steps if step.execution],
        "regression": "passed",
    }
    if progress.user_decision is not None:
        context["user_decision"] = {
            "choice": progress.user_decision.value,
            "meaning": (
                "Người dùng chấp nhận giữ theo yêu cầu dù trái AGENTS.md; không báo lại."
                if progress.user_decision == ReviewUserDecision.KEEP_REQUEST
                else "Người dùng yêu cầu sửa theo review/AGENTS.md thay cho yêu cầu ban đầu."
            ),
            "note": progress.user_note,
        }

    def coder_result():
        return json.dumps({
            **context, "review_revisions": [
                item.result.summary for item in progress.revisions if item.tests_passed
            ],
        }, ensure_ascii=False)

    approval = None

    def revise(report, revision):
        nonlocal approval
        guard()
        if len(progress.revisions) == revision - 1:
            execution = propose_review_revision(
                workspace, candidate(), report, coder_result(),
                ReviewDeps(
                    stoppable_client(deps.llm, deps.stop_event), deps.tracer,
                    limits=deps.agent_limits, use_ripgrep=deps.use_ripgrep,
                    guard=guard,
                ),
            )
            progress.revisions.append(execution)
            save()

        def save_execution(execution):
            progress.revisions[revision - 1] = execution
            save()

        review_checkpoint = workspace.checkpoint(f"review-before-{revision}-{uuid.uuid4().hex}")
        try:
            try:
                execution, approval = _apply_step_patch(
                    workspace, deps, task.task_id, len(task.steps) + revision,
                    progress.revisions[revision - 1], save_fn=save_execution,
                )
            except _PatchRejected as exc:
                raise ReviewRevisionBlocked(str(exc)) from exc
            if approval is not None:
                raise ReviewRevisionBlocked(
                    str(approval.request.reason or approval.request.status)
                )
            revised = candidate()
            if diff_digest(revised) == progress.diff_digest or any(
                file_hash(workspace.jail, name) != digest
                for name, digest in execution.after.items()
            ):
                raise ReviewRevisionBlocked("Bản sửa review không khớp với nội dung đã lưu.")
            passed, execution.test_output = _run_checks(workspace, deps, [], stage="review")
            guard()
            if not passed or candidate() != revised:
                save_execution(execution)
                raise ReviewRevisionBlocked("Bản sửa review chưa qua kiểm tra hồi quy.")
            execution.tests_passed = True
            progress.diff_digest = diff_digest(revised)
            progress.report = None
            save_execution(execution)
            return revised, coder_result()
        except ReviewRevisionBlocked:
            if approval is None:
                workspace.restore(review_checkpoint, preserve_deps=True)
                deps.tracer.event(
                    "feature.review.rollback",
                    task_id=task.task_id,
                    revision=revision,
                    checkpoint=review_checkpoint,
                )
            raise

    reviewer = deps.review_llm if deps.review_llm is not None else deps.llm
    review = run_review(
        workspace, diff, coder_result(),
        ReviewDeps(
            stoppable_client(reviewer, deps.stop_event), deps.tracer,
            limits=deps.agent_limits, use_ripgrep=deps.use_ripgrep, guard=guard,
        ),
        title=task.title, revise=revise if task.status != TaskStatus.DONE else None,
        completed_revisions=sum(item.tests_passed for item in progress.revisions),
        previous_report=progress.report, previous_diff_digest=progress.diff_digest,
        save_report=save_report, user_decision=progress.user_decision,
    )
    if review.status == "awaiting_review_decision" and approval is None:
        progress.decision_message = review.message
        save()
    if review.status == "approved" and candidate() != review.diff:
        raise ValueError("Workspace changed since code review")
    return replace(review, diff=redact_secret_values(review.diff)), approval


def run_feature(
    request: IssueInput | IssueTicket | None,
    deps: FeatureDeps,
    *,
    task_id: str | None = None,
) -> FeatureOutcome:
    """Create a feature task or resume by ID via LangGraph + durable FeatureStore.

    FeatureStore (write-ahead patches + file hash verification) remains the sole
    durability authority; LangGraph orchestrates plan -> execute_step -> checkpoint
    -> compact -> verify transitions without replacing FeatureStore.
    shortcut: one caller per task; add a cross-process task lock before parallel workers.
    """
    task_id = str(uuid.uuid4()) if task_id is None else task_id
    shared: dict[str, Any] = {"task": None, "workspace": None, "retriever": None}

    def guard():
        if deps.stop_event is not None and deps.stop_event.is_set():
            raise OperationStopped()

    def make_outcome(status, message, approval=None, review=None):
        current = deps.store.get_task(task_id) if shared["task"] is not None else None
        if status == "stopped" and current is not None:
            current = _refresh_summary(current, deps)
        ws = shared["workspace"]
        return FeatureOutcome(
            status,
            message,
            task_id,
            current,
            ws.path if ws else None,
            review.diff if review is not None else "",
            approval,
            review,
        )

    def review_node(state: FeatureGraphState) -> FeatureGraphState:
        workspace = state["workspace"]
        task = deps.store.get_task(task_id)
        shared["task"] = task
        review, approval = _review_feature(workspace, task, deps, guard)
        if approval is not None:
            status = (
                "awaiting_approval"
                if approval.request.status == ApprovalStatus.PENDING
                else "stopped"
            )
            return {"outcome": make_outcome(status, review.message, approval, review)}
        if review.status != "approved":
            return {"outcome": make_outcome(review.status, review.message, review=review)}
        if task.status != TaskStatus.DONE:
            task = deps.store.get_task(task_id)
            task.checkpoint = workspace.checkpoint(f"complete-{uuid.uuid4().hex}")
            deps.store.update_task(task)
            deps.store.checkpoint(task_id)
            deps.tracer.event(
                "feature.checkpoint", task_id=task_id, stage="complete",
                checkpoint=task.checkpoint, saved=True,
            )
            shared["task"] = _refresh_summary(
                deps.store.set_task_status(task_id, TaskStatus.DONE), deps
            )
        return {
            "outcome": make_outcome(
                "success", "Tính năng đã hoàn tất. Kiểm thử và review đều đạt.", review=review,
            )
        }

    def traced(name: str, fn):
        def wrapped(state: FeatureGraphState) -> FeatureGraphState:
            with deps.tracer.span("node", name=f"feature.{name}"):
                return fn(state)

        return wrapped

    def prepare(state: FeatureGraphState) -> FeatureGraphState:
        req = state.get("request")
        if not isinstance(task_id, str) or not task_id.strip() or len(task_id) > 200:
            raise ValueError("task_id must be a nonempty string of at most 200 characters")
        if isinstance(req, IssueTicket) and req.route != Route.IMPLEMENT:
            raise ValueError("Feature workflow requires route=implement")
        if req is not None:
            req = type(req).model_validate_json(redact_secret_values(req.model_dump_json()))
        req_json = (
            redact_secret_values(json.dumps(req.model_dump(mode="json"), sort_keys=True))
            if req is not None
            else ""
        )
        source = Path(deps.repo_src).resolve()
        run_id = "feature-" + hashlib.sha256(task_id.encode()).hexdigest()
        expected_path = Path(deps.workspace_dir).resolve() / run_id
        task = None
        try:
            task = deps.store.get_task(task_id)
        except TaskNotFoundError:
            if req is None:
                raise ValueError("A new task requires a feature request") from None
        shared["task"] = task
        unstarted = (
            task is not None
            and task.repo_src is None
            and task.workspace_path is None
            and task.status == TaskStatus.TODO
            and all(s.status == StepStatus.TODO and s.execution is None for s in task.steps)
        )
        if unstarted and req is None:
            raise ValueError("An uninitialized task requires a feature request")
        if task is not None and not unstarted:
            if task.repo_src != str(source) or task.workspace_path != str(expected_path):
                raise ValueError("Task source or workspace does not match its persisted identity")
            if req_json and task.request_json != req_json:
                raise ValueError("task_id belongs to a different feature request")
            if not expected_path.exists():
                raise ValueError(
                    "Task workspace is missing; refusing to recreate and lose progress"
                )
        memory_store = RepoMemory(source, deps.memory_db_path)
        memory = memory_store.list()
        deps.tracer.event("memory.loaded", task_id=task_id, entries=len(memory))
        runtime_files = frozenset(
            path.with_name(path.name + suffix)
            for db in (deps.store.db_path, memory_store.db_path)
            if str(db) != ":memory:"
            for path in (db.absolute(), db.resolve())
            for suffix in ("", "-wal", "-shm", "-journal")
        )
        workspace = (
            Workspace.reopen(source, run_id, deps.workspace_dir)
            if expected_path.exists()
            else Workspace(
                source, run_id, deps.workspace_dir, overwrite=False,
                excluded_paths=runtime_files | deps.excluded_paths,
            )
        )
        shared["workspace"] = workspace
        retriever: CodebaseRetriever | None = deps.rag_retriever
        if retriever is None and deps.rag_enabled:
            rag_db = workspace.path.parent / f".rag-{run_id}.sqlite3"
            retriever = CodebaseRetriever(
                workspace.jail,
                embedder=deps.rag_embedder,
                reranker=deps.rag_reranker,
                db_path=rag_db,
                seed_db_path=deps.rag_seed_db_path,
            )
        shared["retriever"] = retriever
        if task is not None and not unstarted:
            completed = [i for i, step in enumerate(task.steps) if step.status == StepStatus.DONE]
            next_step = next(
                (i for i, step in enumerate(task.steps) if step.status != StepStatus.DONE), None
            )
            deps.tracer.event(
                "feature.resume",
                task_id=task_id,
                completed_steps=completed,
                next_step=next_step,
                task_status=task.status.value,
            )
        else:
            deps.tracer.event("feature.run.start", task_id=task_id)
        agent_args = dict(
            llm=deps.llm,
            jail=workspace.jail,
            tracer=deps.tracer,
            limits=deps.agent_limits,
            use_ripgrep=deps.use_ripgrep,
            memory=memory,
            compact_at_tokens=deps.compact_at_tokens,
            stop_event=deps.stop_event,
            agents_md=load_agents_md(workspace.jail),
            overview=repo_overview(workspace.jail, max_lines=120, depth=3, include_symbols=True),
            retriever=retriever,
        )
        return {
            "request": req,
            "request_json": req_json,
            "source": source,
            "expected_path": expected_path,
            "unstarted": unstarted,
            "task": task,
            "workspace": workspace,
            "retriever": retriever,
            "agent_args": agent_args,
        }

    def plan_node(state: FeatureGraphState) -> FeatureGraphState:
        task = state.get("task")
        workspace = state["workspace"]
        req = state.get("request")
        req_json = state.get("request_json", "")
        source = state["source"]
        expected_path = state["expected_path"]
        unstarted = state.get("unstarted", False)
        agent_args = state["agent_args"]
        if task is None or unstarted or not task.steps:
            if workspace.diff("base"):
                raise ValueError("Unclaimed workspace has changes; refusing to overwrite it")
            if req is None:
                saved = json.loads(task.request_json)
                req = (IssueTicket if "route" in saved else IssueInput).model_validate(saved)
                req_json = task.request_json
            title = req.title if isinstance(req, IssueInput) else (req.summary or "Yêu cầu tính năng")
            if task is None and deps.stop_event is not None:
                task = deps.store.create_task(FeatureTask(
                    task_id=task_id, title=title, objective=title, repo_src=str(source),
                    workspace_path=str(expected_path), request_json=req_json,
                ))
                shared["task"] = task
            guard()
            if task is not None and task.steps:
                plan = task
            else:
                plan_query = (
                    f"{req.title}\n{req.body[:400]}"
                    if isinstance(req, IssueInput)
                    else f"{req.summary}\n{' '.join(req.affected_files[:5])}"
                )
                rag_hints = _feature_rag_hints(
                    state.get("retriever"), plan_query, deps.tracer, "plan"
                )
                plan = plan_feature(req, rag_hints=rag_hints, **agent_args).output
            guard()
            if not 1 <= len(plan.steps) <= 20:
                raise ValueError("Feature plans require 1-20 steps")
            criteria = list(plan.acceptance_criteria)
            if isinstance(req, IssueTicket):
                criteria = list(dict.fromkeys([*req.acceptance_criteria, *criteria]))
            initialized = FeatureTask(
                task_id=task_id,
                title=title,
                objective=plan.objective,
                constraints=plan.constraints,
                acceptance_criteria=criteria,
                steps=[
                    s if isinstance(s, PlanStep)
                    else PlanStep(name=s.name, description=s.description, files=list(s.files))
                    for s in plan.steps
                ],
                repo_src=str(source),
                workspace_path=str(expected_path),
                request_json=req_json,
            )
            if task is None:
                task = deps.store.create_task(initialized)
            else:
                initialized.created_at = task.created_at
                task = deps.store.update_task(initialized)
            shared["task"] = task
        if task.status == TaskStatus.DONE:
            if not task.checkpoint or workspace.diff(task.checkpoint):
                raise ValueError("Completed workspace differs from its saved checkpoint")
            _refresh_summary(task, deps)
            return {"task": task, "go_review": True}
        if task.status == TaskStatus.FAILED:
            raise ValueError("Reset failed task status before retrying")
        if task.status == TaskStatus.TODO:
            task = deps.store.set_task_status(task_id, TaskStatus.DOING)
            shared["task"] = task
        deps.tracer.event(
            "feature.plan.ready", task_id=task_id,
            steps=[{"name": step.name, "status": step.status.value} for step in task.steps],
        )
        expected = {
            name: digest
            for step in task.steps
            if step.status == StepStatus.DONE and step.execution
            for name, digest in step.execution.after.items()
        }
        if task.regression_repair and task.regression_repair.tests_passed:
            expected.update(task.regression_repair.after)
        doing = next(
            (step.execution for step in task.steps if step.status == StepStatus.DOING), None
        ) or (
            task.regression_repair
            if task.regression_repair and not task.regression_repair.tests_passed
            else None
        )
        if task.review is not None:
            for revision in task.review.revisions:
                if revision.tests_passed:
                    expected.update(revision.after)
                else:
                    doing = revision
        for name, digest in expected.items():
            allowed = {digest}
            if doing and name in doing.after:
                allowed = {doing.before[name], doing.after[name]}
            if file_hash(workspace.jail, name) not in allowed:
                raise ValueError(f"Completed step content changed at {name}; refusing to resume")
        if task.review is not None:
            return {"task": task, "expected": expected, "go_review": True}
        next_idx = next(
            (i for i, step in enumerate(task.steps) if step.status != StepStatus.DONE), None
        )
        return {"task": task, "expected": expected, "step_index": next_idx}

    def execute_step(state: FeatureGraphState) -> FeatureGraphState:
        guard()
        workspace = state["workspace"]
        agent_args = state["agent_args"]
        index = state["step_index"]
        task = deps.store.get_task(task_id)
        shared["task"] = task
        step = task.steps[index]
        if step.status == StepStatus.FAILED:
            raise ValueError(f"Reset failed step {index} before retrying")
        if step.status == StepStatus.TODO:
            task = deps.store.advance_step(task_id, index, StepStatus.DOING)
            shared["task"] = task
        deps.tracer.event("feature.step.started", task_id=task_id, step_index=index)
        execution = task.steps[index].execution
        prior_before: dict[str, str | None] = {}
        prior_after: dict[str, str | None] = {}
        retry_failure: str | None = None
        test_retries = 0
        # Resuming after a recorded test failure must let the agent fix the failing code
        # instead of re-running the same failing tests forever.
        if execution is not None and not execution.tests_passed and execution.test_output:
            prior_before.update(execution.before)
            prior_after.update(execution.after)
            retry_failure = execution.test_output
            execution = None
        while True:
            if execution is None:
                task = _refresh_summary(task, deps)
                shared["task"] = task
                step_query = f"{task.objective}\n{step.name}: {step.description}"
                if retry_failure:
                    step_query += f"\n{retry_failure[:300]}"
                rag_hints = _feature_rag_hints(
                    state.get("retriever"), step_query, deps.tracer, f"step-{index}"
                )
                result = run_feature_step(
                    task,
                    index,
                    previous_test_output=retry_failure,
                    workspace_diff=_clean_workspace_diff(workspace) if retry_failure else None,
                    earlier_diff=_clean_workspace_diff(workspace, redact=False),
                    rag_hints=rag_hints,
                    baseline_root=workspace.repo_src,
                    **agent_args,
                ).output
                guard()
                execution = prepare_step(result, workspace.jail, baseline_root=workspace.repo_src)
                deps.store.save_step_execution(task_id, index, execution)
            if execution.tests_passed and execution.checkpoint:
                if workspace.diff(execution.checkpoint):
                    raise ValueError(f"Verified step {index} differs from its checkpoint")
                break
            if execution.command_checkpoint is not None:
                workspace.restore(execution.command_checkpoint, preserve_deps=True)
                deps.tracer.event(
                    "feature.command.rollback",
                    task_id=task_id,
                    step_index=index,
                    checkpoint=execution.command_checkpoint,
                    reason="interrupted",
                )
                execution.command_checkpoint = None
                deps.store.save_step_execution(task_id, index, execution)
            if execution.result.patch.strip():
                guard()
                try:
                    execution, approval = _apply_step_patch(
                        workspace, deps, task_id, index, execution
                    )
                except _PatchRejected as exc:
                    return {"outcome": make_outcome("stopped", str(exc))}
                if approval is not None:
                    review = approval.request
                    status = (
                        "awaiting_approval"
                        if review.status == ApprovalStatus.PENDING
                        else "stopped"
                    )
                    return {
                        "outcome": make_outcome(
                            status, f"Bước {index + 1}: {review.reason or review.status}", approval
                        )
                    }
            if execution.result.commands or execution.command_checkpoint is not None:
                guard()
                try:
                    execution, approval, cmd_error = _run_step_commands(
                        workspace, deps, task_id, index, execution
                    )
                except _PatchRejected as exc:
                    return {"outcome": make_outcome("stopped", str(exc))}
                if approval is not None:
                    review = approval.request
                    status = (
                        "awaiting_approval"
                        if review.status == ApprovalStatus.PENDING
                        else "stopped"
                    )
                    return {
                        "outcome": make_outcome(
                            status, f"Bước {index + 1}: {review.reason or review.status}", approval
                        )
                    }
                if cmd_error is not None:
                    execution.test_output = cmd_error
                    deps.store.save_step_execution(task_id, index, execution)
                    return {
                        "outcome": make_outcome(
                            "stopped",
                            f"Dừng ở bước {index + 1} vì lệnh shell thất bại (đã hoàn tác về mốc Git).\n"
                            f"{cmd_error}",
                        )
                    }
            if any(
                file_hash(workspace.jail, name) != digest
                for name, digest in execution.after.items()
            ):
                raise ValueError("Applied files do not match the saved proposal")
            passed, output = _run_checks(
                workspace, deps, execution.result.test_targets, stage="step"
            )
            guard()
            execution.test_output = output
            if not passed:
                for name, digest in prior_before.items():
                    execution.before.setdefault(name, digest)
                for name, digest in prior_after.items():
                    execution.after.setdefault(name, digest)
                deps.store.save_step_execution(task_id, index, execution)
                if test_retries < deps.max_test_retries:
                    test_retries += 1
                    deps.tracer.event(
                        "feature.step.retry",
                        task_id=task_id,
                        step_index=index,
                        attempt=test_retries,
                    )
                    prior_before = dict(execution.before)
                    prior_after = dict(execution.after)
                    retry_failure = output
                    execution = None
                    continue
                return {
                    "outcome": make_outcome(
                        "stopped",
                        f"Dừng ở bước {index + 1} vì phép kiểm tra không thể chạy hoặc thất bại.\n"
                        f"{output}",
                    )
                }
            if any(
                file_hash(workspace.jail, name) != digest
                for name, digest in execution.after.items()
            ):
                raise ValueError("Tests changed proposed files; refusing to mark step done")
            for name, digest in prior_before.items():
                execution.before.setdefault(name, digest)
            for name, digest in prior_after.items():
                execution.after.setdefault(name, digest)
            break
        return {"task": task, "last_execution": execution}

    def checkpoint_node(state: FeatureGraphState) -> FeatureGraphState:
        workspace = state["workspace"]
        index = state["step_index"]
        execution = state["last_execution"]
        expected = dict(state.get("expected", {}))
        if not (execution.tests_passed and execution.checkpoint):
            execution.checkpoint = workspace.checkpoint(f"step-{index}-{uuid.uuid4().hex}")
            execution.tests_passed = True
            deps.store.save_step_execution(task_id, index, execution)
            deps.tracer.event(
                "feature.checkpoint",
                task_id=task_id,
                step_index=index,
                checkpoint=execution.checkpoint,
                saved=True,
            )
        deps.store.checkpoint(task_id)
        task = deps.store.complete_step(task_id, index)
        shared["task"] = task
        expected.update(execution.after)
        if state.get("retriever") is not None:
            try:
                state["retriever"].sync()
            except Exception as exc:
                deps.tracer.event("rag.error", stage=f"checkpoint-{index}", error=type(exc).__name__)
        deps.tracer.event("feature.step.done", task_id=task_id, step_index=index)
        return {"task": task, "expected": expected, "last_execution": None}

    def compact_node(state: FeatureGraphState) -> FeatureGraphState:
        index = state["step_index"]
        task = _refresh_summary(state["task"], deps)
        shared["task"] = task
        if deps.pause_requested and deps.pause_requested():
            deps.tracer.event("feature.paused", task_id=task_id, step_index=index)
            return {
                "task": task,
                "outcome": make_outcome("stopped", f"Đã tạm dừng sau checkpoint bước {index + 1}."),
            }
        next_idx = next(
            (i for i, step in enumerate(task.steps) if step.status != StepStatus.DONE), None
        )
        return {"task": task, "step_index": next_idx}

    def verify_node(state: FeatureGraphState) -> FeatureGraphState:
        workspace = state["workspace"]
        agent_args = state["agent_args"]
        expected = dict(state.get("expected", {}))
        task = deps.store.get_task(task_id)
        shared["task"] = task

        def _save_regression_repair(repair: StepExecution) -> FeatureTask:
            current = deps.store.get_task(task_id)
            return deps.store.update_task(current.model_copy(update={"regression_repair": repair}))

        reg_index = len(task.steps)
        reg_retries = 0
        reg_prior_before: dict[str, str | None] = {}
        reg_prior_after: dict[str, str | None] = {}
        reg_exec = task.regression_repair
        if reg_exec is not None and not reg_exec.tests_passed and reg_exec.test_output:
            reg_prior_before.update(reg_exec.before)
            reg_prior_after.update(reg_exec.after)
            reg_exec = None
        while True:
            if reg_exec is not None and not reg_exec.tests_passed:
                if reg_exec.result.patch.strip():
                    guard()
                    try:
                        reg_exec, approval = _apply_step_patch(
                            workspace,
                            deps,
                            task_id,
                            reg_index,
                            reg_exec,
                            save_fn=_save_regression_repair,
                        )
                    except _PatchRejected as exc:
                        return {"outcome": make_outcome("stopped", str(exc))}
                    if approval is not None:
                        review = approval.request
                        status = (
                            "awaiting_approval"
                            if review.status == ApprovalStatus.PENDING
                            else "stopped"
                        )
                        return {
                            "outcome": make_outcome(
                                status, f"Hồi quy: {review.reason or review.status}", approval
                            )
                        }
                if any(
                    file_hash(workspace.jail, name) != digest
                    for name, digest in reg_exec.after.items()
                ):
                    raise ValueError("Applied files do not match the saved proposal")
            guard()
            passed, output = _run_checks(workspace, deps, [], stage="regression")
            guard()
            if passed:
                if reg_exec is not None and not reg_exec.tests_passed:
                    for name, digest in reg_prior_before.items():
                        reg_exec.before.setdefault(name, digest)
                    for name, digest in reg_prior_after.items():
                        reg_exec.after.setdefault(name, digest)
                    reg_exec.test_output = output
                    reg_exec.tests_passed = True
                    _save_regression_repair(reg_exec)
                    expected.update(reg_exec.after)
                break
            if reg_exec is not None:
                for name, digest in reg_prior_before.items():
                    reg_exec.before.setdefault(name, digest)
                for name, digest in reg_prior_after.items():
                    reg_exec.after.setdefault(name, digest)
                reg_exec.test_output = output
                _save_regression_repair(reg_exec)
                reg_prior_before = dict(reg_exec.before)
                reg_prior_after = dict(reg_exec.after)
            if reg_retries >= deps.max_test_retries:
                return {
                    "outcome": make_outcome(
                        "stopped", f"Kiểm tra hồi quy không thể chạy hoặc thất bại.\n{output}"
                    )
                }
            reg_retries += 1
            deps.tracer.event("feature.regression.retry", task_id=task_id, attempt=reg_retries)
            task = _refresh_summary(deps.store.get_task(task_id), deps)
            shared["task"] = task
            rag_hints = _feature_rag_hints(
                state.get("retriever"),
                f"{task.objective}\n{output[:400]}",
                deps.tracer,
                f"regression-{reg_retries}",
            )
            fix_result = run_feature_step(
                task,
                None,
                previous_test_output=output,
                workspace_diff=_clean_workspace_diff(workspace),
                rag_hints=rag_hints,
                baseline_root=workspace.repo_src,
                **agent_args,
            ).output
            guard()
            reg_exec = prepare_step(fix_result, workspace.jail, baseline_root=workspace.repo_src)
            _save_regression_repair(reg_exec)
        if any(file_hash(workspace.jail, name) != digest for name, digest in expected.items()):
            raise ValueError("Regression tests changed implemented files; refusing task completion")
        return {"task": deps.store.get_task(task_id), "expected": expected}

    graph = StateGraph(FeatureGraphState)
    graph.add_node("prepare", traced("prepare", prepare))
    graph.add_node("plan", traced("plan", plan_node))
    graph.add_node("execute_step", traced("execute_step", execute_step))
    graph.add_node("checkpoint", traced("checkpoint", checkpoint_node))
    graph.add_node("compact", traced("compact", compact_node))
    graph.add_node("verify", traced("verify", verify_node))
    graph.add_node("review", traced("review", review_node))
    graph.add_edge(START, "prepare")
    graph.add_edge("prepare", "plan")
    graph.add_conditional_edges(
        "plan",
        lambda s: END if s.get("outcome") is not None else (
            "review" if s.get("go_review") else (
                "execute_step" if s.get("step_index") is not None else "verify"
            )
        ),
    )
    graph.add_conditional_edges(
        "execute_step",
        lambda s: END if s.get("outcome") is not None else "checkpoint",
    )
    graph.add_edge("checkpoint", "compact")
    graph.add_conditional_edges(
        "compact",
        lambda s: END if s.get("outcome") is not None else (
            "execute_step" if s.get("step_index") is not None else "verify"
        ),
    )
    graph.add_conditional_edges(
        "verify",
        lambda s: END if s.get("outcome") is not None else "review",
    )
    graph.add_edge("review", END)
    compiled = graph.compile()

    try:
        final_state = compiled.invoke({"request": request}, {"recursion_limit": 200})
        return final_state["outcome"]
    except OperationStopped:
        deps.tracer.event("feature.stopped", task_id=task_id)
        return make_outcome("stopped", "Đã dừng. Bạn có thể tiếp tục từ tiến độ đã lưu.")
    except (OutputLimitRetriesExhausted, SchemaRepairExhausted) as exc:
        detail = exc.errors[-1] if isinstance(exc, SchemaRepairExhausted) else str(exc)
        detail = redact_secret_values(detail)
        current = deps.store.get_task(task_id) if shared["task"] is not None else None
        index = next(
            (i for i, step in enumerate(current.steps) if step.status != StepStatus.DONE), None,
        ) if current is not None else None
        stage = (
            f"Bước {index + 1}"
            if index is not None
            else ("Sửa hồi quy" if current and current.steps else "Lập kế hoạch")
        )
        message = f"{stage} chưa hoàn tất sau các lần thử lại. {detail}"
        if current is not None:
            deps.store.log_progress(task_id, message, step_index=index)
        deps.tracer.event("feature.stopped", task_id=task_id, step_index=index, detail=detail)
        return make_outcome("stopped", message)
    except Exception as exc:
        message = redact_secret_values(f"{type(exc).__name__}: {exc}")
        deps.tracer.event("feature.error", task_id=task_id, error=message)
        # A failed read must not hide the original storage or execution error.
        task = shared["task"]
        if task is not None:
            try:
                task = deps.store.get_task(task_id)
            except Exception:
                pass
        ws = shared["workspace"]
        return FeatureOutcome(
            "error",
            f"Không thể tiếp tục triển khai tính năng.\n{message}",
            task_id,
            task,
            ws.path if ws else None,
        )
    finally:
        if deps.rag_retriever is None and shared["retriever"] is not None:
            try:
                shared["retriever"].close()
            except Exception:
                pass

