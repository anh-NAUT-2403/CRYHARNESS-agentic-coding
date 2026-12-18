import json
import os
from pathlib import Path

import pytest

from harness.llm import FakeLLM
from harness.sandbox.runner import run_pytest
from harness.schemas import IssueInput, MemoryEntry, StepStatus, TaskStatus
from harness.state import FeatureStore, FeatureStoreError
from harness.state.compaction import CompactionPolicy
from harness.state.memory_store import RepoMemory
from harness.tools import ApplyPatch
from harness.workflows import run_feature
from test_feature_workflow import (
    REQUEST,
    counter_patch,
    make_deps,
    make_repo,
    passed_runner,
    plan_reply,
    step_reply,
)


@pytest.mark.parametrize(
    "real_runner",
    [
        False,
        pytest.param(
            True,
            marks=pytest.mark.skipif(
                os.environ.get("HARNESS_RUN_DOCKER_TESTS") != "1",
                reason="Docker opt-in",
            ),
        ),
    ],
)
def test_resume_four_step_plan_after_second_step(tmp_path, monkeypatch, real_runner):
    root = make_repo(tmp_path)
    runner = run_pytest if real_runner else passed_runner
    deps = make_deps(root, tmp_path, [plan_reply(), step_reply(0), step_reply(1)], runner)
    complete = deps.store.complete_step

    def stop_after_second(task_id, index):
        task = complete(task_id, index)
        if index == 1:
            raise KeyboardInterrupt("Process stopped after step two")
        return task

    monkeypatch.setattr(deps.store, "complete_step", stop_after_second)
    with pytest.raises(KeyboardInterrupt):
        run_feature(REQUEST, deps, task_id="resume-four")
    task = deps.store.get_task("resume-four")
    assert [s.status for s in task.steps] == [StepStatus.DONE] * 2 + [StepStatus.TODO] * 2
    workspace_path = Path(task.workspace_path)
    assert (workspace_path / "counter.py").read_bytes() == b"count = 2\n"
    deps.store.close()
    resumed = make_deps(root, tmp_path, [step_reply(2), step_reply(3)], runner)
    out = run_feature(None, resumed, task_id="resume-four")
    assert out.status == "success", out.message
    assert out.task.status == TaskStatus.DONE
    assert (workspace_path / "counter.py").read_bytes() == b"count = 4\n"
    assert len(resumed.llm.calls) == 2
    assert [e["step_index"] for e in resumed.tracer.events if e["kind"] == "feature.step.done"] == [
        2,
        3,
    ]
    resumed.store.close()


def test_resume_loads_saved_summary_and_current_repo_memory(tmp_path):
    request = IssueInput(
        title="Thêm bộ đếm",
        body='Tăng bộ đếm qua bốn bước. Giữ nguyên giá trị kiểm thử " OFF ".',
    )
    root = make_repo(tmp_path)
    (root / ".harness").mkdir()
    (root / ".harness" / "memory.sqlite3").write_bytes(b"internal store")

    def interrupt_before_third_step(_messages):
        raise KeyboardInterrupt("Stopped before proposing step three")

    script = [plan_reply(), step_reply(0), step_reply(1), interrupt_before_third_step]
    deps = make_deps(root, tmp_path, script)
    deps.compaction_policy = CompactionPolicy(max_steps=3)
    entry = MemoryEntry(key="commands", category="testing", convention="Run the counter tests")
    RepoMemory(root, deps.memory_db_path).remember(entry)
    RepoMemory(tmp_path, deps.memory_db_path).remember(
        MemoryEntry(key="other", category="testing", convention="Other checkout only")
    )
    with pytest.raises(KeyboardInterrupt):
        run_feature(request, deps, task_id="resume-memory")
    plan_call = deps.llm.calls[0]
    plan_prompt = plan_call.messages[1].content
    assert "Write user-facing plan objectives" in plan_call.messages[0].content
    assert "in Vietnamese." in plan_call.messages[0].content
    def _feature_input_json(prompt_text: str) -> dict:
        lines = prompt_text.splitlines()
        idx = next(i for i, line in enumerate(lines) if line.startswith("<untrusted_feature_input_"))
        return json.loads(lines[idx + 1])

    assert _feature_input_json(plan_prompt)["request"] == request.model_dump(mode="json")
    read_tool = next(tool for tool in plan_call.tools if tool.name == "read_file")
    assert read_tool.description.startswith("Read a text file using a workspace-relative path.")
    assert "Run the counter tests" in plan_prompt
    assert "Other checkout only" not in plan_prompt
    saved = deps.store.get_task("resume-memory")
    assert saved.context_summary.completed_steps == [
        "1. Step 0 — Implemented step 0",
        "2. Step 1 — Implemented step 1",
    ]
    assert saved.steps[1].execution.result.patch == counter_patch(1)
    assert not (Path(saved.workspace_path) / ".harness").exists()
    deps.store.close()

    resumed = make_deps(root, tmp_path, [step_reply(2), step_reply(3)])
    RepoMemory(root, resumed.memory_db_path).remember(
        entry.model_copy(update={"convention": "Run the latest counter test command"})
    )
    assert resumed.store.get_task("resume-memory").context_summary == saved.context_summary
    out = run_feature(None, resumed, task_id="resume-memory")
    assert out.status == "success", out.message
    step_call = resumed.llm.calls[0]
    assert "The patch must be a raw unified diff." in step_call.messages[0].content
    context = step_call.messages[1].content
    assert '"step_index": 2' in context
    assert '"context_summary"' in context and "Implemented step 1" in context
    saved_request = _feature_input_json(context)["task"]["request"]
    assert saved_request == request.model_dump(mode="json")
    assert "Input count=2; output count=3" in context
    assert '"patch"' not in context and '"test_output"' not in context
    assert "<untrusted_repo_memory_" in context
    assert "Run the latest counter test command" in context
    assert "Run the counter tests" not in context
    assert "Other checkout only" not in context
    assert out.task.context_summary.current_state == "done: 4/4 steps complete."
    assert (out.workspace_path / "counter.py").read_bytes() == b"count = 4\n"
    assert len(resumed.llm.calls) == 2
    resumed.store.close()


@pytest.mark.parametrize("after_apply", [False, True])
def test_resume_doing_step_with_saved_proposal(tmp_path, monkeypatch, after_apply):
    root = make_repo(tmp_path)
    deps = make_deps(root, tmp_path, [plan_reply(1), step_reply(0)])
    apply = ApplyPatch.run

    def interrupt(tool, args):
        if after_apply:
            apply(tool, args)
        raise KeyboardInterrupt("Stopped during patch")

    with monkeypatch.context() as patcher:
        patcher.setattr(ApplyPatch, "run", interrupt)
        with pytest.raises(KeyboardInterrupt):
            run_feature(REQUEST, deps, task_id="doing")
    assert deps.store.get_task("doing").steps[0].execution is not None
    deps.store.close()
    resumed = make_deps(root, tmp_path, [])
    writes = []

    def track(tool, args):
        writes.append(args.patch)
        return apply(tool, args)

    monkeypatch.setattr(ApplyPatch, "run", track)
    out = run_feature(None, resumed, task_id="doing")
    assert out.status == "success", out.message
    assert len(writes) == (0 if after_apply else 1)
    assert (out.workspace_path / "counter.py").read_bytes() == b"count = 1\n"
    resumed.store.close()


def test_resume_partially_applied_patch_only_writes_missing_file(tmp_path, monkeypatch):
    root = make_repo(tmp_path)
    (root / "extra.py").write_bytes(b"count = 0\n")
    proposal = counter_patch(0) + counter_patch(0, "extra.py")
    deps = make_deps(root, tmp_path, [plan_reply(1), step_reply(0, proposal)])
    write = Path.write_bytes

    def fail_second(path, content):
        if path.name == "extra.py":
            raise KeyboardInterrupt("Power loss before second write")
        return write(path, content)

    with monkeypatch.context() as patcher:
        patcher.setattr(Path, "write_bytes", fail_second)
        with pytest.raises(KeyboardInterrupt):
            run_feature(REQUEST, deps, task_id="partial")
    deps.store.close()
    resumed = make_deps(root, tmp_path, [])
    apply = ApplyPatch.run
    applied = []

    def track(tool, args):
        applied.append(args.patch)
        return apply(tool, args)

    monkeypatch.setattr(ApplyPatch, "run", track)
    out = run_feature(None, resumed, task_id="partial")
    assert out.status == "success", out.message
    assert len(applied) == 1 and "counter.py" not in applied[0] and "extra.py" in applied[0]
    assert (out.workspace_path / "counter.py").read_bytes() == b"count = 1\n"
    assert (out.workspace_path / "extra.py").read_bytes() == b"count = 1\n"
    resumed.store.close()


@pytest.mark.parametrize("saved_execution", [False, True])
def test_resume_after_checkpoint_before_done(tmp_path, monkeypatch, saved_execution):
    root = make_repo(tmp_path)
    deps = make_deps(root, tmp_path, [plan_reply(1), step_reply(0)])
    save = deps.store.save_step_execution

    def interrupt_save(task_id, index, execution):
        if execution.tests_passed:
            raise KeyboardInterrupt("Checkpoint saved, result not yet saved")
        return save(task_id, index, execution)

    def interrupt_done(*args):
        raise KeyboardInterrupt("Verified result saved, done not yet saved")

    monkeypatch.setattr(deps.store, "complete_step", interrupt_done)
    if not saved_execution:
        monkeypatch.setattr(deps.store, "save_step_execution", interrupt_save)
    with pytest.raises(KeyboardInterrupt):
        run_feature(REQUEST, deps, task_id="checkpoint")
    deps.store.close()
    calls = []

    def runner(**kwargs):
        calls.append(kwargs)
        return passed_runner(**kwargs)

    resumed = make_deps(root, tmp_path, [], runner)
    out = run_feature(None, resumed, task_id="checkpoint")
    assert out.status == "success", out.message
    assert len(calls) == (1 if saved_execution else 2)
    resumed.store.close()


def test_resume_preserves_unexpected_edits(tmp_path, monkeypatch):
    root = make_repo(tmp_path)
    deps = make_deps(root, tmp_path, [plan_reply(1), step_reply(0)])

    def interrupt(*args):
        raise KeyboardInterrupt

    with monkeypatch.context() as patcher:
        patcher.setattr(ApplyPatch, "run", interrupt)
        with pytest.raises(KeyboardInterrupt):
            run_feature(REQUEST, deps, task_id="drift")
    task = deps.store.get_task("drift")
    changed = Path(task.workspace_path) / "counter.py"
    changed.write_bytes(b"count = 999\n")
    deps.llm = FakeLLM([])
    out = run_feature(None, deps, task_id="drift")
    assert out.status == "error" and "Workspace drift" in out.message
    assert changed.read_bytes() == b"count = 999\n"
    assert deps.store.get_task("drift").steps[0].status == StepStatus.DOING
    deps.store.close()


def test_store_refuses_done_without_verified_checkpoint(tmp_path):
    from harness.schemas.feature import FeatureTask, PlanStep

    with FeatureStore(tmp_path / "atomic.sqlite3") as store:
        task = store.create_task(
            FeatureTask(title="Test", objective="Safe", steps=[PlanStep(name="A")])
        )
        store.advance_step(task.task_id, 0, StepStatus.DOING)
        with pytest.raises(FeatureStoreError, match="checkpoint"):
            store.complete_step(task.task_id, 0)
        assert store.get_task(task.task_id).steps[0].status == StepStatus.DOING


@pytest.mark.parametrize("operation", ["save", "complete"])
def test_execution_and_done_roll_back_if_progress_log_fails(tmp_path, operation):
    from harness.schemas.feature import FeatureStepResult, FeatureTask, PlanStep, StepExecution

    with FeatureStore(tmp_path / "atomic.sqlite3") as store:
        task = store.create_task(
            FeatureTask(title="Test", objective="Safe", steps=[PlanStep(name="A")])
        )
        store.advance_step(task.task_id, 0, StepStatus.DOING)
        execution = StepExecution(
            result=FeatureStepResult(summary="Checked"), tests_passed=True, checkpoint="verified"
        )
        if operation == "complete":
            store.save_step_execution(task.task_id, 0, execution)

        def fail_log(sql):
            if "INSERT INTO progress_log" in sql:
                raise OSError("Storage full")

        store._sql_hook = fail_log
        with pytest.raises(OSError, match="Storage full"):
            if operation == "save":
                store.save_step_execution(task.task_id, 0, execution)
            else:
                store.complete_step(task.task_id, 0)
        stored = store.get_task(task.task_id)
        assert stored.steps[0].status == StepStatus.DOING
        if operation == "save":
            assert stored.steps[0].execution is None


def test_pending_patch_preserves_crlf_and_missing_final_newline(tmp_path, monkeypatch):
    root = make_repo(tmp_path)
    (root / "counter.py").write_bytes(b"count = 0\r\n")
    (root / "note.txt").write_bytes(b"old")
    patch = counter_patch(0) + (
        "--- a/note.txt\n+++ b/note.txt\n@@ -1 +1 @@\n"
        "-old\n\\ No newline at end of file\n+new\n\\ No newline at end of file\n"
    )
    deps = make_deps(root, tmp_path, [plan_reply(1), step_reply(0, patch)])
    out = run_feature(REQUEST, deps, task_id="endings")
    assert out.status == "success", out.message
    assert (out.workspace_path / "counter.py").read_bytes() == b"count = 1\r\n"
    assert (out.workspace_path / "note.txt").read_bytes() == b"new"
    deps.store.close()


@pytest.mark.parametrize("operation", ["create", "delete"])
def test_resume_never_reapplies_created_or_deleted_files(tmp_path, monkeypatch, operation):
    root = make_repo(tmp_path)
    if operation == "create":
        proposal = "--- /dev/null\n+++ b/new.txt\n@@ -0,0 +1 @@\n+new\n"
    else:
        (root / "old.txt").write_bytes(b"old\n")
        proposal = "--- a/old.txt\n+++ /dev/null\n@@ -1 +0,0 @@\n-old\n"
    deps = make_deps(root, tmp_path, [plan_reply(1), step_reply(0, proposal)])
    apply = ApplyPatch.run
    request = REQUEST
    if operation == "delete":
        waiting = run_feature(request, deps, task_id="file-lifecycle")
        assert waiting.status == "awaiting_approval", waiting.message
        assert (waiting.workspace_path / "old.txt").exists()
        waiting.approval.resolve("approve", "reviewer")
        request = None

    def interrupted(tool, args):
        apply(tool, args)
        raise KeyboardInterrupt

    with monkeypatch.context() as patcher:
        patcher.setattr(ApplyPatch, "run", interrupted)
        with pytest.raises(KeyboardInterrupt):
            run_feature(request, deps, task_id="file-lifecycle")
    deps.store.close()
    resumed = make_deps(root, tmp_path, [])

    def never_apply(*args):
        pytest.fail("Already applied file change must be skipped")

    monkeypatch.setattr(ApplyPatch, "run", never_apply)
    out = run_feature(None, resumed, task_id="file-lifecycle")
    assert out.status == "success", out.message
    if operation == "create":
        assert (out.workspace_path / "new.txt").read_bytes() == b"new\n"
    else:
        assert not (out.workspace_path / "old.txt").exists()
    resumed.store.close()


@pytest.mark.parametrize("edited_path", ["requirements.txt", ".env"])
def test_resume_reviewed_feature_edit(tmp_path, edited_path):
    root = make_repo(tmp_path)
    filename = "requirements.txt"
    (root / filename).write_bytes(b"count = 0\n")
    deps = make_deps(root, tmp_path, [plan_reply(1), step_reply(0, counter_patch(0, filename))])
    waiting = run_feature(REQUEST, deps, task_id="review-edit")
    assert waiting.status == "awaiting_approval", waiting.message
    workspace_file = waiting.workspace_path / filename
    assert workspace_file.read_bytes() == b"count = 0\n"
    deps.store.close()

    reopened = make_deps(root, tmp_path, [])
    pending = run_feature(None, reopened, task_id="review-edit")
    assert pending.approval.request.request_id == waiting.approval.request.request_id
    edited = counter_patch(0, edited_path).replace("+count = 1", "+count = 9")
    pending.approval.resolve("edit_and_approve", "reviewer", {"patch": edited})
    result = run_feature(None, reopened, task_id="review-edit")
    if edited_path == filename:
        assert result.status == "success", result.message
        assert workspace_file.read_bytes() == b"count = 9\n"
    else:
        assert result.status == "stopped", result.message
        assert result.approval.request.status == "blocked"
        assert workspace_file.read_bytes() == b"count = 0\n"
        assert not (waiting.workspace_path / edited_path).exists()
    reopened.store.close()

