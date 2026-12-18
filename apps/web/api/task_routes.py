"""Durable feature tasks and test generation for the selected local project."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from dataclasses import asdict
from pathlib import Path
from threading import Event
from typing import Annotated

from fastapi import HTTPException, Request, Response
from fastapi import Path as PathParam
from fastapi.encoders import jsonable_encoder

from harness.cancellation import OperationStopped, wait_for_result
from harness.prompts import load_messages
from harness.safety import PathJail, PathViolation
from harness.sandbox import RunnerError
from harness.schemas.approval import ApprovalStatus
from harness.schemas.feature import TaskStatus
from harness.state import ApprovalStore, FeatureStore, TaskNotFoundError
from harness.tracing import Tracer
from harness.tracing.tracer import JsonlSink, new_run_id
from harness.workflows import (
    FeatureDeps,
    UnitTestDeps,
    UnitTestRequest,
    WorkflowApproval,
    run_feature,
    run_unit_test_generation,
)
from harness.workflows.review import user_questions

from .folder_dialog import pick_python_file
from .projects import project_folder, require_local_host
from .schemas import (
    BugfixRequest,
    FolderRequest,
    ReviewDecisionRequest,
    ReviewRequest,
    UnitTestsRequest,
)
from .streaming import scrub, stream_response
from .test_environment import prepare_test_image
from .workflow_review import code_review_payload, resolve_review, review_payload

RunID = Annotated[str, PathParam(pattern=r"^\d{8}-\d{6}-[0-9a-f]{6}$")]
logger = logging.getLogger(__name__)


def register_task_routes(router, *, trace_root, workspace_root, slots, workers, new_client,
                         runtime_paths, feature_tickets, active_stops,
                         rag_factory=None, rag_db_for=None):
    state_root = trace_root / "state"
    feature_db = state_root / "features.sqlite3"
    memory_db = state_root / "memory.sqlite3"
    running_features: dict[str, Event] = {}
    running_tests: set[str] = set()

    def read_result(kind, key):
        path = state_root / f"{kind}-{key}.json"
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
        return None

    def load_task(task_id):
        if not feature_db.is_file():
            return None
        with FeatureStore(feature_db) as store:
            try:
                return store.get_task(task_id)
            except TaskNotFoundError:
                return None

    def feature_review_location(task_id):
        workspace_id = "feature-" + hashlib.sha256(task_id.encode()).hexdigest()
        db_path = workspace_root / ".harness" / f"{workspace_id}.approvals.sqlite3"
        return workspace_id, db_path

    def feature_snapshot(task):
        if task is None:
            return None
        with FeatureStore(feature_db) as store:
            progress = store.get_progress_log(task.task_id)
        return {
            **task.model_dump(mode="json", include={
                "title", "objective", "constraints", "acceptance_criteria", "status",
                "checkpoint", "context_summary", "steps",
            }, exclude={"steps": {"__all__": {"execution"}}}),
            "progress": progress,
        }

    def require_slot():
        if slots.locked():
            raise HTTPException(429, "Đang có nhiều phiên xử lý. Hãy thử lại sau.")

    async def launch(kind, key, work, on_done, *, run_id):
        await slots.acquire()
        loop = asyncio.get_running_loop()
        events: asyncio.Queue = asyncio.Queue()

        class Sink(JsonlSink):
            def write(self, event):
                safe = scrub(event)
                super().write(safe)
                loop.call_soon_threadsafe(events.put_nowait, ("trace", safe))

        def drive():
            try:
                tracer = Tracer(run_id=run_id, sinks=[Sink(trace_root / f"{run_id}.jsonl")])
                tracer.event("run.start", workflow=kind)
                result = work(tracer)
                tracer.event("run.end", workflow=kind, status=result["status"])
                result["totals"] = asdict(tracer.totals())
            except OperationStopped:
                tracer.event("run.end", workflow=kind, status="stopped")
                result = {"status": "stopped", "message": "Đã dừng theo yêu cầu."}
            except Exception as exc:
                logger.error("%s failed: %s", kind, type(exc).__name__)
                result = {
                    "status": "error",
                    "message": str(exc) if isinstance(exc, RunnerError)
                    else "Không thể hoàn tất tác vụ. Xem trace và kiểm tra môi trường test.",
                }
            result = scrub({
                **result, "run_id": run_id, "trace_file": f"{run_id}.jsonl",
                "task_id": key, "workflow": kind,
            })
            try:
                state_root.mkdir(parents=True, exist_ok=True)
                path = state_root / f"{kind}-{key}.json"
                pending = path.with_suffix(".tmp")
                pending.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
                pending.replace(path)
            except OSError:
                result["storage_error"] = "Không lưu được kết quả. Kiểm tra thư mục runs."
            finally:
                loop.call_soon_threadsafe(events.put_nowait, ("result", result))
                loop.call_soon_threadsafe(on_done)
                loop.call_soon_threadsafe(active_stops.pop, run_id, None)
                loop.call_soon_threadsafe(events.put_nowait, None)
                loop.call_soon_threadsafe(slots.release)

        worker = asyncio.create_task(asyncio.to_thread(drive))
        workers.add(worker)
        worker.add_done_callback(workers.discard)
        return stream_response(events, run_id=run_id)

    async def drive_feature(task_id, project, issue, *, review=None):
        if task_id in running_features:
            raise HTTPException(409, "UC4 đang chạy trên cùng tác vụ.")
        require_slot()
        client = new_client()
        run_id = new_run_id()
        pause = Event()
        workspace_id, approval_db = feature_review_location(task_id)
        # Record the decision server-side before launching the checkpoint continuation.
        if review is not None:
            with ApprovalStore(approval_db) as store:
                pending = store.list_requests(run_id=workspace_id, status=ApprovalStatus.PENDING)
            handle = WorkflowApproval(
                pending[-1], approval_db, workspace_root / workspace_id,
                Tracer(),
            ) if pending else None
            resolve_review(handle, review)
            # When the user rejects with an alternative instruction, feed it back to the next step attempt.
            guidance = review.instruction.strip()
            if review.decision == "reject" and guidance and handle is not None:
                raw_step = handle.request.checkpoint.step if handle.request.checkpoint else None
                step_index: int | None = None
                if isinstance(raw_step, int):
                    step_index = raw_step
                elif isinstance(raw_step, str) and ":cmd:" in raw_step:
                    head = raw_step.split(":cmd:", 1)[0]
                    if head.isdigit():
                        step_index = int(head)
                if step_index is not None:
                    with FeatureStore(feature_db) as store:
                        saved_task = store.get_task(task_id)
                        if 0 <= step_index < len(saved_task.steps):
                            saved_exec = saved_task.steps[step_index].execution
                            if saved_exec is not None and not saved_exec.tests_passed:
                                saved_exec.before = {}
                                saved_exec.after = {}
                                saved_exec.commands_done = 0
                                saved_exec.command_checkpoint = None
                                saved_exec.test_output = load_messages("uc05.yaml")[
                                    "approval_rejected_with_guidance"
                                ].format(guidance=guidance)
                                store.save_step_execution(task_id, step_index, saved_exec)

        def work(tracer):
            if review is not None:
                tracer.event(
                    "approval.review", request_id=review.request_id, decision=review.decision,
                    reviewer="local-user",
                )
            prepared = False

            def prepare_tests():
                nonlocal prepared
                if not prepared:
                    wait_for_result(lambda: prepare_test_image(tracer), pause)
                    prepared = True
                if pause.is_set():
                    raise OperationStopped()

            rag_embedder, rag_reranker = rag_factory() if rag_factory else (None, None)
            with FeatureStore(feature_db) as store:
                outcome = run_feature(issue, FeatureDeps(
                    client, project, tracer, store, workspace_dir=workspace_root,
                    memory_db_path=memory_db, excluded_paths=runtime_paths,
                    stop_event=pause,
                    prepare_tests=prepare_tests,
                    max_test_retries=3,
                    rag_enabled=rag_factory is not None,
                    rag_embedder=rag_embedder,
                    rag_reranker=rag_reranker,
                    rag_seed_db_path=rag_db_for(project) if rag_db_for else None,
                ), task_id=task_id)
            return {
                "status": outcome.status, "message": outcome.message, "diff": outcome.diff,
                "task": feature_snapshot(outcome.task),
                "review": code_review_payload(outcome.review),
                "workspace_path": str(outcome.workspace_path) if outcome.workspace_path else None,
                **review_payload(approval_db, workspace_id),
            }

        running_features[task_id] = pause
        active_stops[run_id] = pause
        return await launch(
            "feature", task_id, work, lambda: running_features.pop(task_id), run_id=run_id,
        )

    @router.post("/features")
    async def start_feature(payload: BugfixRequest, request: Request):
        require_local_host(request)
        task_id = payload.triage_run_id
        if load_task(task_id) is not None:
            raise HTTPException(409, "Tác vụ đã có checkpoint. Hãy tiếp tục từ trạng thái đã lưu.")
        entry = feature_tickets.get(task_id)
        if entry is None:
            raise HTTPException(404, "Cần yêu cầu triển khai tính năng đã đủ thông tin.")
        issue, project = entry
        if project_folder(str(project), runtime_paths) != project:
            raise HTTPException(409, "Thư mục đã thay đổi. Hãy tạo lại ticket.")
        return await drive_feature(task_id, project, issue)

    @router.get("/features/{task_id}")
    def feature_status(task_id: RunID, request: Request):
        require_local_host(request)
        if task_id in running_features:
            return {"task_id": task_id, "status": "running", "workflow": "feature"}
        task = load_task(task_id)
        result = read_result("feature", task_id)
        if task is None and result is None:
            raise HTTPException(404, "Chưa có checkpoint cho tác vụ này.")
        workspace_id, approval_db = feature_review_location(task_id)
        review = review_payload(approval_db, workspace_id)
        if review["approval"] and review["approval"]["status"] == ApprovalStatus.PENDING:
            status = "awaiting_approval"
        elif task and task.status == TaskStatus.DONE:
            status = "success"
        elif result and result["status"] != "awaiting_approval":
            status = result["status"]
        else:
            status = "stopped"
        return scrub({
            "message": "Đã tải checkpoint gần nhất.",
            **(result or {}),
            "status": status, "task_id": task_id, "workflow": "feature",
            "task": feature_snapshot(task),
            "review": (result or {}).get("review") or code_review_payload(
                None, task_review=task.review if task else None
            ),
            **review,
        })

    async def resume(task_id, review=None):
        task = load_task(task_id)
        if task is None or not task.repo_src:
            raise HTTPException(404, "Chưa có checkpoint để tiếp tục.")
        project = project_folder(task.repo_src, runtime_paths)
        return await drive_feature(task_id, project, None, review=review)

    @router.post("/features/{task_id}/resume")
    async def resume_feature(task_id: RunID, request: Request):
        require_local_host(request)
        return await resume(task_id)

    @router.post("/features/{task_id}/stop", status_code=204)
    @router.post("/features/{task_id}/pause", status_code=204)
    async def pause_feature(task_id: RunID, request: Request):
        require_local_host(request)
        pause = running_features.get(task_id)
        if pause is None:
            raise HTTPException(409, "UC4 hiện không chạy.")
        pause.set()
        return Response(status_code=204)

    @router.post("/features/{task_id}/review")
    async def review_feature(task_id: RunID, payload: ReviewRequest, request: Request):
        require_local_host(request)
        return await resume(task_id, review=payload)

    @router.post("/features/{task_id}/review-decision")
    async def decide_review_conflict(
        task_id: RunID, payload: ReviewDecisionRequest, request: Request
    ):
        """Người dùng trả lời câu hỏi mâu thuẫn của reviewer rồi tiếp tục đúng chỗ dừng."""
        require_local_host(request)
        if task_id in running_features:
            raise HTTPException(409, "UC4 đang chạy.")
        task = load_task(task_id)
        progress = task.review if task else None
        if (
            progress is None or progress.decision_message is None
            or progress.report is None or not user_questions(progress.report)
        ):
            raise HTTPException(409, "Tác vụ không chờ câu trả lời cho mâu thuẫn review.")
        with FeatureStore(feature_db) as store:
            store.update_task(task.model_copy(update={"review": progress.model_copy(update={
                "decision_message": None,
                "user_decision": payload.choice,
                "user_note": payload.note.strip(),
            })}))
        return await resume(task_id)

    @router.post("/unit-tests/pick-module")
    async def pick_unit_test_module(payload: FolderRequest, request: Request):
        require_local_host(request)
        if payload.path is None:
            raise HTTPException(400, "Hãy mở thư mục dự án trước khi chọn tệp.")
        project = project_folder(payload.path, runtime_paths)
        selected = await asyncio.to_thread(pick_python_file, project)
        if selected is None:
            return Response(status_code=204)
        jail = PathJail(project, excluded_paths=runtime_paths)
        try:
            rel = Path(selected).resolve().relative_to(project.resolve()).as_posix()
            target = jail.resolve(rel)
        except (ValueError, OSError, PathViolation):
            raise HTTPException(400, "Hãy chọn tệp .py nằm bên trong thư mục dự án.") from None
        if target.suffix != ".py" or not target.is_file():
            raise HTTPException(400, "Chỉ hỗ trợ chọn tệp .py có sẵn trong thư mục dự án.")
        return {"module": jail.relative(target)}

    @router.post("/unit-tests")
    async def unit_tests(payload: UnitTestsRequest, request: Request):
        require_local_host(request)
        project = project_folder(payload.project_path, runtime_paths)
        jail = PathJail(project, excluded_paths=runtime_paths)
        try:
            target = jail.resolve(payload.module)
        except PathViolation as exc:
            raise HTTPException(400, str(exc)) from exc
        if target.suffix != ".py" or not target.is_file():
            raise HTTPException(400, "Chọn tệp .py có sẵn trong thư mục dự án.")
        module = jail.relative(target)
        require_slot()
        client = new_client()
        run_id = new_run_id()
        stop = active_stops[run_id] = Event()

        def work(tracer):
            wait_for_result(lambda: prepare_test_image(tracer), stop)
            outcome = run_unit_test_generation(
                UnitTestRequest(module, scrub(payload.expected_behavior)),
                UnitTestDeps(
                    client, project, tracer, workspace_dir=workspace_root,
                    excluded_paths=runtime_paths,
                    progress_callback=lambda message: tracer.event("unit_tests.progress", detail=message),
                    stop_event=stop,
                ),
            )
            result = jsonable_encoder(outcome)
            before = outcome.baseline.coverage if outcome.baseline else None
            after = outcome.after.coverage if outcome.after else None
            empty_baseline = before is None and bool(
                outcome.baseline and outcome.baseline.empty_test_suite
            )
            before_percent = before.percent if before is not None else 0.0 if empty_baseline else None
            delta = after.percent - before_percent if before_percent is not None and after is not None else None
            result.update(
                module=module,
                coverage={
                    "before": before_percent,
                    "after": after.percent if after is not None else None,
                    "delta": delta, "meets_target": delta is not None and delta >= 20 - 1e-9,
                    "empty_baseline": empty_baseline,
                },
                evidence=json.loads(outcome.evidence_path.read_text(encoding="utf-8"))
                if outcome.evidence_path else None,
                quality=next(
                    ({"passed": event["passed"], "rejected": event["rejected"]}
                     for event in reversed(tracer.events) if event["kind"] == "unit_tests.quality"),
                    None,
                ),
            )
            return result

        running_tests.add(run_id)
        return await launch(
            "unit-tests", run_id, work, lambda: running_tests.discard(run_id), run_id=run_id,
        )

    @router.get("/unit-tests/{run_id}")
    def unit_test_status(run_id: RunID, request: Request):
        require_local_host(request)
        if run_id in running_tests:
            return {"task_id": run_id, "status": "running", "workflow": "unit-tests"}
        result = read_result("unit-tests", run_id)
        if result is None:
            raise HTTPException(404, "Chưa có kết quả UC7 đã lưu.")
        return result
