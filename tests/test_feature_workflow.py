import json
import os
import sqlite3
from contextlib import closing
from pathlib import Path
from threading import Event

import pytest

from harness.agents.feature_implementer import plan_feature
from harness.agents.loop import PREVIOUS_RESULT_PREFIX, AgentLoop, LoopLimits
from harness.llm import FakeLLM, OpenRouterClient, Usage, reply_tools, tool_call
from harness.llm.base import OutputLimitError
from harness.safety import PathJail
from harness.sandbox.runner import TestCaseResult, TestReport
from harness.schemas import IssueInput, MemoryEntry
from harness.schemas.feature import StepStatus, TaskStatus
from harness.state import FeatureStore
from harness.state.memory_store import RepoMemory
from harness.tools import ApplyPatch
from harness.tracing import Tracer
from harness.workflows import FeatureDeps, run_feature
from test_review_workflow import approving_reviewer

REQUEST = IssueInput(title="Add a counter", body="Implement the counter in four small steps")


def make_repo(tmp_path):
    root = tmp_path / "source"
    (root / "tests").mkdir(parents=True)
    (root / "counter.py").write_bytes(b"count = 0\n")
    (root / "tests/test_counter.py").write_bytes(
        b"from counter import count\n\ndef test_count():\n    assert count >= 0\n"
    )
    (root / ".env").write_text("TOKEN=PRIVATE_FEATURE_TOKEN")
    return root


def plan_reply(steps=4):
    return reply_tools(
        tool_call(
            "submit_feature_plan",
            objective="Implement counter",
            acceptance_criteria=["Counter works"],
            steps=[
                {"name": f"Step {i}", "description": f"Input count={i}; output count={i + 1}"}
                for i in range(steps)
            ],
        )
    )


def counter_patch(index, name="counter.py"):
    return f"--- a/{name}\n+++ b/{name}\n@@ -1 +1 @@\n-count = {index}\n+count = {index + 1}\n"


def step_reply(index, patch=None):
    return reply_tools(
        tool_call(
            "submit_feature_step",
            summary=f"Implemented step {index}",
            patch=counter_patch(index) if patch is None else patch,
            test_targets=["tests/test_counter.py"],
        )
    )


def passed_runner(**kwargs):
    return TestReport(
        total=1,
        passed=1,
        exit_code=0,
        tests=[TestCaseResult("tests/test_counter.py::test_count", "passed")],
    )


def make_deps(root, tmp_path, script, runner=passed_runner, store=None):
    return FeatureDeps(
        FakeLLM(script),
        root,
        Tracer(),
        store or FeatureStore(tmp_path / "tasks.sqlite3"),
        workspace_dir=tmp_path / "workspaces",
        use_ripgrep=False,
        runner_fn=runner,
        memory_db_path=tmp_path / "memory.sqlite3",
        review_llm=approving_reviewer(),
    )


def test_feature_runs_four_steps_end_to_end(tmp_path, monkeypatch):
    root = make_repo(tmp_path)
    runner_calls = []

    def runner(**kwargs):
        runner_calls.append(kwargs)
        assert Path(kwargs["root"]) != root
        assert not (Path(kwargs["root"]) / ".env").exists()
        return passed_runner(**kwargs)

    deps = make_deps(root, tmp_path, [plan_reply(), *(step_reply(i) for i in range(4))], runner)
    apply = ApplyPatch.run

    def assert_journal_before_write(tool, args):
        task = deps.store.get_task("counter")
        doing = next(step for step in task.steps if step.status == StepStatus.DOING)
        assert doing.execution is not None
        assert not doing.execution.tests_passed
        return apply(tool, args)

    monkeypatch.setattr(ApplyPatch, "run", assert_journal_before_write)
    out = run_feature(REQUEST, deps, task_id="counter")
    assert out.status == "success", out.message
    assert out.message.startswith("Tính năng đã hoàn tất.")
    assert out.task.status == TaskStatus.DONE
    assert all(s.status == StepStatus.DONE and s.execution.checkpoint for s in out.task.steps)
    assert (out.workspace_path / "counter.py").read_bytes() == b"count = 4\n"
    assert (root / "counter.py").read_bytes() == b"count = 0\n"
    assert "+count = 4" in out.diff
    assert len(runner_calls) == 5
    assert runner_calls[-1]["targets"] is None
    assert deps.llm.remaining == 0
    assert "PRIVATE_FEATURE_TOKEN" not in str(deps.llm.calls)
    assert len([e for e in deps.tracer.events if e["kind"] == "feature.step.done"]) == 4
    deps.store.close()


@pytest.mark.parametrize(
    ("threshold", "summary_override"),
    [(2_200, "valid"), (2_200, "wrong_index"), (2_200, "budget"), (20_000, None)],
)
def test_feature_compacts_tool_results_inside_a_step(tmp_path, threshold, summary_override):
    root = make_repo(tmp_path)
    raw_line = "# LONG_FILE_BODY " * 5
    fact = "The counter must increase only after a committed step."
    (root / "details.py").write_text(f"# {fact}\n" + (raw_line + "\n") * 120)
    read = tool_call("read_file", path="details.py")

    def summarize(messages):
        assert REQUEST.body in messages[1].content
        assert "Counter works" in messages[1].content
        assert '"step_index": 0' in messages[1].content
        history = json.loads(messages[1].content.splitlines()[-2])
        (index, item), = history.items()
        assert item["arguments"]["path"] == "details.py"
        assert fact in item["result"] and raw_line in item["result"]
        return reply_tools(
            tool_call(
                "submit_context_summary",
                summaries={index if summary_override != "wrong_index" else "wrong": fact},
            ),
            usage=Usage(10_000, 1) if summary_override == "budget" else Usage(200, 20),
        )

    should_compact = summary_override == "valid"

    def propose_step(messages):
        assert REQUEST.body in messages[1].content
        assert "Counter works" in messages[1].content
        assert messages[-2].tool_calls == [read]
        result = messages[-1]
        assert result.role == "tool" and result.tool_call_id == read.id
        assert fact in result.content
        assert result.content.startswith(PREVIOUS_RESULT_PREFIX) is should_compact
        assert (raw_line in result.content) is not should_compact
        return step_reply(0)

    script = [plan_reply(1), reply_tools(read)]
    if summary_override:
        script.append(summarize)
    deps = make_deps(root, tmp_path, [*script, propose_step])
    deps.compact_at_tokens = threshold
    if summary_override == "budget":
        deps.agent_limits = LoopLimits(max_tokens=10_000)
    with deps.store:
        out = run_feature(REQUEST, deps, task_id="compact-step")
    if summary_override == "budget":
        assert out.status == "error" and "token budget exceeded" in out.message
        assert deps.llm.remaining == 1
        return
    assert out.status == "success", out.message
    events = [e for e in deps.tracer.events if e["kind"] == "agent.context.compacted"]
    assert len(events) == int(should_compact)
    if should_compact:
        assert events[0]["method"] == "llm"
        assert events[0]["after"] < threshold <= events[0]["before"]
    llm_calls = [event for event in deps.tracer.events if event["kind"] == "llm.call"]
    summary_calls = [event for event in llm_calls if event.get("purpose") == "context_compaction"]
    assert len(summary_calls) == int(summary_override is not None)
    if summary_calls:
        assert summary_calls[0]["output_tokens"] > 0


@pytest.mark.parametrize(
    ("use_override", "max_output_tokens", "expected"),
    [
        # Unified 1M context window: 1% headroom + 32k output reserve -> 958k input; 60% compact -> 600k.
        (False, 4_096, (600_000, 958_000, 2_000_000)),
        (True, 4_096, (50_000, 958_000, 500_000)),
        (False, 120_000, (600_000, 958_000, 2_000_000)),
    ],
)
def test_feature_applies_deepseek_profile_to_both_agent_loops(
    tmp_path, monkeypatch, use_override, max_output_tokens, expected
):
    root = make_repo(tmp_path)
    deps = make_deps(root, tmp_path, [])
    llm = OpenRouterClient(
        model="deepseek/deepseek-v4.1-flash-1214", max_tokens=max_output_tokens, client=object()
    )
    monkeypatch.setattr(llm, "complete", FakeLLM([plan_reply(1), step_reply(0)]).complete)
    deps.llm = llm
    if use_override:
        deps.compact_at_tokens = 50_000
        deps.agent_limits = LoopLimits(max_tokens=500_000)

    seen = []

    def record_loop(**kwargs):
        loop = AgentLoop(**kwargs)
        seen.append((loop.compact_at_tokens, loop.max_input_tokens, loop.limits.max_tokens))
        return loop

    monkeypatch.setattr("harness.agents.feature_implementer.AgentLoop", record_loop)
    with deps.store:
        out = run_feature(REQUEST, deps, task_id="deepseek-profile")
    assert out.status == "success", out.message
    assert seen == [expected, expected]
    assert deps.llm.max_tokens == max_output_tokens


@pytest.mark.parametrize(("model_id", "input_tokens", "threshold", "loop_budget", "compacted"), [
    ("z-ai/glm-5.3-flash", 599_999, 600_000, 2_000_000, False),
    ("z-ai/glm-5.3-flash", 600_000, 600_000, 2_000_000, True),
    ("typesafe/JEV-model", 157_199, 157_200, 524_000, False),
    ("typesafe/JEV-model", 157_200, 157_200, 524_000, True),
])
def test_glm_feature_compacts_only_at_700k_input(
    tmp_path, monkeypatch, model_id, input_tokens, threshold, loop_budget, compacted,
):
    from harness.agents.loop import estimate_tokens

    root = make_repo(tmp_path)
    marker = "large feature evidence"
    (root / "details.py").write_text(f"# {marker}\n" * 100, encoding="utf-8")

    def estimate(messages, tools):
        if any(message.role == "tool" and marker in message.content for message in messages):
            return input_tokens
        return estimate_tokens(messages, tools)

    monkeypatch.setattr("harness.agents.loop.estimate_tokens", estimate)

    class ModelLLM(FakeLLM):
        model = model_id

    def summarize(messages):
        (index,) = json.loads(messages[1].content.splitlines()[-2])
        return reply_tools(tool_call("submit_context_summary", summaries={index: "Observed evidence."}))

    script = [
        plan_reply(1),
        reply_tools(tool_call("read_file", path="details.py"), usage=Usage(100_000, 1)),
    ]
    if compacted:
        script.append(summarize)
    deps = make_deps(root, tmp_path, [])
    deps.llm = ModelLLM([*script, step_reply(0)])
    with deps.store:
        result = run_feature(REQUEST, deps, task_id="unified-compaction")
    assert result.status == "success", result.message
    budgets = [e for e in deps.tracer.events if e["kind"] == "feature.agent_budget"]
    assert [(e["compaction_threshold"], e["max_tokens"]) for e in budgets] == [(threshold, loop_budget)] * 2
    assert ("agent.context.compacted" in deps.tracer.kinds()) is compacted


def test_glm_feature_uses_full_output_limit_and_separate_retries(tmp_path):
    requests = []

    class Model(OpenRouterClient):
        def complete(self, messages, tools=None):
            final_tool = tools[-1].name
            max_tokens = self._request_parameters(messages, tools)["max_tokens"]
            requests.append((final_tool, max_tokens))
            if final_tool == "submit_feature_plan":
                assert "Write a concise plan" in messages[0].content
                return plan_reply(1)
            attempt = sum(tool == final_tool for tool, _ in requests)
            if attempt <= 2:
                raise OutputLimitError("truncated", Usage(100, max_tokens), None)
            if attempt == 3:
                return step_reply(0, patch="Invalid unified diff")
            return step_reply(0)

    deps = make_deps(make_repo(tmp_path), tmp_path, [])
    deps.llm = Model(model="z-ai/glm-5.3-flash", client=object())
    deps.stop_event = Event()
    with deps.store:
        result = run_feature(REQUEST, deps, task_id="glm-output-retry")
    assert result.status == "success", result.message
    assert requests == [
        ("submit_feature_plan", 20_000),
        ("submit_feature_step", 20_000),
        *[("submit_feature_step", 32_000)] * 3,
    ]
    assert deps.llm.max_tokens == 4_096
    assert [
        (event["submission_tool"], event["reason"], event["repairs"])
        for event in deps.tracer.events if event["kind"] == "submit.invalid"
    ] == [
        ("submit_feature_step", "output_limit", 1),
        ("submit_feature_step", "output_limit", 2),
        ("submit_feature_step", "validation", 1),
    ]
    assert sum(
        event["output_tokens"] for event in deps.tracer.events
        if event["kind"] == "llm.call" and event.get("discarded")
    ) == 52_000


@pytest.mark.parametrize("truncated", [False, True])
def test_exhausted_feature_retries_keep_progress_and_can_resume(tmp_path, truncated):
    def fail_step(_messages):
        if truncated:
            raise OutputLimitError("Output was truncated", Usage(100, 20_000), None)
        return step_reply(1, patch="Invalid unified diff")

    source = make_repo(tmp_path)
    deps = make_deps(source, tmp_path, [plan_reply(2), step_reply(0), *[fail_step] * 3])
    with deps.store:
        result = run_feature(REQUEST, deps, task_id="step-retry-exhausted")
        assert result.status == "stopped", result.message
        assert [step.status for step in result.task.steps] == [StepStatus.DONE, StepStatus.DOING]
        assert (result.workspace_path / "counter.py").read_bytes() == b"count = 1\n"
        assert "Bước 2 chưa hoàn tất" in result.message
        assert deps.store.get_progress_log(result.task_id)[-1]["message"] == result.message
        deps.llm = FakeLLM([step_reply(1)])
        resumed = run_feature(None, deps, task_id=result.task_id)
        assert resumed.status == "success", resumed.message
        assert len(deps.llm.calls) == 1


def test_feature_excludes_only_configured_runtime_databases_from_workspace(tmp_path):
    root = make_repo(tmp_path)
    state_db = root / "state" / "tasks.sqlite3"
    memory_db = root / "state" / "custom-memory.sqlite3"
    memory = RepoMemory(root, memory_db)
    memory.remember(MemoryEntry(key="testing", category="testing", convention="Run pytest -q."))
    (root / "state" / "fixture.sqlite3").write_bytes(b"repository fixture")

    def plan(messages):
        assert "Run pytest -q." in messages[1].content
        return plan_reply(1)

    with FeatureStore(state_db) as store, closing(sqlite3.connect(memory_db)) as connection:
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("UPDATE conventions SET convention = convention")
        connection.commit()
        assert len(list(state_db.parent.glob("*.sqlite3-wal"))) == 2
        deps = make_deps(root, tmp_path, [plan, step_reply(0)], store=store)
        deps.memory_db_path = memory_db
        out = run_feature(REQUEST, deps, task_id="runtime-files")
        assert out.status == "success", out.message
        assert store.get_task(out.task_id).status == TaskStatus.DONE
    assert [p.name for p in (out.workspace_path / "state").iterdir()] == ["fixture.sqlite3"]
    assert (out.workspace_path / "state" / "fixture.sqlite3").read_bytes() == b"repository fixture"


@pytest.mark.parametrize("failure", ["failed", "exception", "empty", "skipped", "cleanup"])
def test_feature_does_not_finish_a_step_without_passing_tests(tmp_path, failure):
    root = make_repo(tmp_path)

    def runner(**kwargs):
        if failure == "exception":
            raise OSError("Runner unavailable")
        if failure == "empty":
            return TestReport(exit_code=0)
        if failure == "skipped":
            return TestReport(
                total=1,
                skipped=1,
                exit_code=0,
                tests=[TestCaseResult("tests/test_counter.py::test_count", "skipped")],
            )
        if failure == "cleanup":
            report = passed_runner(**kwargs)
            report.cleanup_success = False
            return report
        return TestReport(
            total=1,
            failed=1,
            exit_code=1,
            tests=[TestCaseResult("tests/test_counter.py::test_count", "failed")],
        )

    deps = make_deps(root, tmp_path, [plan_reply(1), step_reply(0)], runner)
    out = run_feature(REQUEST, deps, task_id="blocked")
    assert out.status == "stopped", out.message
    step = deps.store.get_task("blocked").steps[0]
    assert step.status == StepStatus.DOING
    assert step.execution.result.patch
    assert not step.execution.tests_passed
    assert step.execution.checkpoint is None
    deps.store.close()


def test_final_regression_failure_does_not_complete_task(tmp_path):
    root = make_repo(tmp_path)

    def runner(**kwargs):
        if kwargs["targets"] is None:
            return TestReport(exit_code=2, error_message="Regression failed")
        return passed_runner(**kwargs)

    deps = make_deps(root, tmp_path, [plan_reply(1), step_reply(0)], runner)
    out = run_feature(REQUEST, deps, task_id="regression")
    assert out.status == "stopped"
    assert out.task.steps[0].status == StepStatus.DONE
    assert out.task.status == TaskStatus.DOING
    deps.runner_fn = passed_runner
    deps.llm = FakeLLM([])
    assert run_feature(None, deps, task_id="regression").status == "success"
    deps.store.close()


@pytest.mark.parametrize("path", ["../escape.py", ".git/hooks/pre-commit", ".GIT/HEAD", ".env"])
def test_invalid_patch_is_repaired_without_writing_outside_workspace(tmp_path, path):
    root = make_repo(tmp_path)
    patch = f"--- /dev/null\n+++ b/{path}\n@@ -0,0 +1 @@\n+forbidden\n"
    deps = make_deps(root, tmp_path, [plan_reply(1), step_reply(0, patch), step_reply(0)])
    out = run_feature(REQUEST, deps, task_id="repair")
    assert out.status == "success", out.message
    assert "The submission is invalid." in deps.llm.calls[2].messages[-1].content
    assert not (tmp_path / "escape.py").exists()
    deps.store.close()


def test_feature_agent_cannot_apply_unjournaled_changes(tmp_path):
    root = make_repo(tmp_path)
    deps = make_deps(
        root,
        tmp_path,
        [
            plan_reply(1),
            reply_tools(tool_call("apply_patch", patch=counter_patch(0))),
            step_reply(0),
        ],
    )
    out = run_feature(REQUEST, deps, task_id="readonly")
    assert out.status == "success", out.message
    assert "không được phép" in deps.llm.calls[2].messages[-1].content
    deps.store.close()


def test_planner_cannot_predeclare_steps_done(tmp_path):
    root = make_repo(tmp_path)
    llm = FakeLLM(
        [
            reply_tools(
                tool_call(
                    "submit_feature_plan",
                    objective="Counter",
                    acceptance_criteria=["Works"],
                    steps=[{"name": "Fake", "status": "done"}],
                )
            ),
            plan_reply(1),
        ]
    )
    result = plan_feature(REQUEST, llm=llm, jail=PathJail(root), tracer=Tracer(), use_ripgrep=False)
    assert result.repairs == 1
    assert result.output.steps[0].status == StepStatus.TODO
    plan_tool = next(t for t in llm.calls[0].tools if t.name == "submit_feature_plan")
    assert "execution" not in json.dumps(plan_tool.input_schema)


def test_task_identity_and_finished_workspace_are_checked(tmp_path):
    root = make_repo(tmp_path)
    deps = make_deps(root, tmp_path, [plan_reply(1), step_reply(0)])
    out = run_feature(REQUEST, deps, task_id="identity")
    assert out.status == "success", out.message
    deps.llm = FakeLLM([])
    assert run_feature(None, deps, task_id="identity").status == "success"
    changed = run_feature(IssueInput(title="Different task"), deps, task_id="identity")
    assert changed.status == "error" and "different feature request" in changed.message
    (out.workspace_path / "counter.py").write_bytes(b"count = 999\n")
    drift = run_feature(None, deps, task_id="identity")
    assert drift.status == "error" and "checkpoint" in drift.message
    assert deps.llm.remaining == 0
    deps.store.close()


def test_final_tests_cannot_change_implemented_code(tmp_path):
    root = make_repo(tmp_path)

    def runner(**kwargs):
        if kwargs["targets"] is None:
            (Path(kwargs["root"]) / "counter.py").write_bytes(b"count = 999\n")
        return passed_runner(**kwargs)

    deps = make_deps(root, tmp_path, [plan_reply(1), step_reply(0)], runner)
    out = run_feature(REQUEST, deps, task_id="mutating-tests")
    assert out.status == "error" and "Regression tests changed" in out.message
    assert out.task.status == TaskStatus.DOING
    deps.store.close()


@pytest.mark.parametrize("has_plan", [False, True])
def test_unstarted_phase1_task_is_initialized_without_losing_its_plan(tmp_path, has_plan):
    from harness.schemas.feature import FeatureTask, PlanStep

    root = make_repo(tmp_path)
    script = [step_reply(0)] if has_plan else [plan_reply(1), step_reply(0)]
    deps = make_deps(root, tmp_path, script)
    original = deps.store.create_task(
        FeatureTask(
            task_id="phase1",
            title=REQUEST.title,
            objective="Counter",
            acceptance_criteria=["Counter works"],
            steps=[PlanStep(name="Existing step")] if has_plan else [],
        )
    )
    out = run_feature(REQUEST, deps, task_id="phase1")
    assert out.status == "success", out.message
    assert out.task.created_at == original.created_at
    if has_plan:
        assert out.task.steps[0].name == "Existing step"
    assert len(deps.store.list_tasks()) == 1
    deps.store.close()


@pytest.mark.skipif(os.environ.get("HARNESS_RUN_DOCKER_TESTS") != "1", reason="Docker opt-in")
def test_feature_with_real_sandbox_tests(tmp_path):
    from harness.sandbox.runner import run_pytest

    root = make_repo(tmp_path)
    patch = counter_patch(0) + (
        "--- /dev/null\n+++ b/tests/test_feature.py\n@@ -0,0 +1,4 @@\n"
        "+from counter import count\n+\n+def test_new_count():\n+    assert count == 1\n"
    )
    deps = make_deps(root, tmp_path, [plan_reply(1), step_reply(0, patch)], run_pytest)
    out = run_feature(REQUEST, deps, task_id="real")
    assert out.status == "success", out.message
    assert out.task.steps[0].execution.tests_passed
    assert (root / "counter.py").read_bytes() == b"count = 0\n"
    deps.store.close()


def test_prepare_step_normalizes_hunk_counts_blanks_fences_and_validates_targets(tmp_path):
    from harness.agents.feature_implementer import prepare_step
    from harness.safety import PathJail
    from harness.schemas.feature import FeatureStepResult

    root = make_repo(tmp_path)
    (root / "counter.py").write_bytes(b"a = 1\n\nb = 2\n\nc = 3\n")
    jail = PathJail(root)
    fenced_patch = (
        "```diff\n"
        "--- a/counter.py\n"
        "+++ b/counter.py\n"
        "@@ -1,99 +1,99 @@\n"
        "-a = 1\n"
        "+a = 10\n"
        "+a2 = 11\n"
        "\n"
        " b = 2\n"
        "@@ -5,1 +5,1 @@\n"
        "-c = 3\n"
        "+c = 30\n"
        "--- /dev/null\n"
        "+++ b/tests/test_new.py\n"
        "@@ -0,0 +1,9 @@\n"
        "+def test_new():\n"
        "+    assert True\n"
        "```"
    )
    execution = prepare_step(
        FeatureStepResult(summary="Update counter", patch=fenced_patch, test_targets=["tests/test_new.py"]),
        jail,
    )
    assert "@@ -1,3 +1,4 @@" in execution.result.patch
    assert "@@ -5,1 +6,1 @@" in execution.result.patch
    assert "@@ -0,0 +1,2 @@" in execution.result.patch

    with pytest.raises(ValueError, match="counter.py: Lệch ngữ cảnh"):
        prepare_step(
            FeatureStepResult(
                summary="Bad context",
                patch="--- a/counter.py\n+++ b/counter.py\n@@ -1,1 +1,1 @@\n-wrong\n+ok\n",
            ),
            jail,
        )

    dropped = prepare_step(
        FeatureStepResult(
            summary="Drop missing targets",
            patch="",
            test_targets=["tests/test_help_json.py", "tests/test_counter.py"],
        ),
        jail,
    )
    assert dropped.result.test_targets == ["tests/test_counter.py"]

    # Off-by-2-lines hunk header with unique exact context is realigned cleanly
    shifted = prepare_step(
        FeatureStepResult(
            summary="Shifted line number",
            patch="--- a/counter.py\n+++ b/counter.py\n@@ -3,1 +3,1 @@\n-c = 3\n+c = 99\n",
        ),
        jail,
    )
    assert "@@ -5,1 +5,1 @@" in shifted.result.patch


@pytest.mark.parametrize("auto_retry", [True, False])
def test_step_test_failure_retries_with_traceback_or_recovers_on_resume(tmp_path, auto_retry):
    root = make_repo(tmp_path)
    calls = 0

    def runner(**kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            return TestReport(
                total=1,
                failed=1,
                exit_code=1,
                tests=[
                    TestCaseResult(
                        "tests/test_counter.py::test_count",
                        "failed",
                        message="AttributeError: missing attr",
                    )
                ],
            )
        return passed_runner(**kwargs)

    bad_patch = counter_patch(0)
    fix_patch = counter_patch(1)
    if auto_retry:
        deps = make_deps(root, tmp_path, [plan_reply(1), step_reply(0, bad_patch), step_reply(0, fix_patch)], runner)
        deps.max_test_retries = 1
        out = run_feature(REQUEST, deps, task_id="retry-auto")
        assert out.status == "success", out.message
        assert "previous_test_failure" in deps.llm.calls[-1].messages[1].content
        assert "AttributeError: missing attr" in deps.llm.calls[-1].messages[1].content
        assert "feature.step.retry" in deps.tracer.kinds()
        assert (out.workspace_path / "counter.py").read_bytes() == b"count = 2\n"
        deps.store.close()
    else:
        deps = make_deps(root, tmp_path, [plan_reply(1), step_reply(0, bad_patch)], runner)
        stopped = run_feature(REQUEST, deps, task_id="retry-resume")
        assert stopped.status == "stopped", stopped.message
        deps.store.close()

        resumed = make_deps(root, tmp_path, [step_reply(0, fix_patch)], runner)
        out = run_feature(None, resumed, task_id="retry-resume")
        assert out.status == "success", out.message
        assert len(resumed.llm.calls) == 1
        assert "previous_test_failure" in resumed.llm.calls[0].messages[1].content
        assert "AttributeError: missing attr" in resumed.llm.calls[0].messages[1].content
        assert "workspace_diff" in resumed.llm.calls[0].messages[1].content
        assert (out.workspace_path / "counter.py").read_bytes() == b"count = 2\n"
        resumed.store.close()


def test_regression_failure_sends_tail_traceback_and_workspace_diff_for_self_repair(tmp_path):
    root = make_repo(tmp_path)
    reg_calls = 0
    long_traceback = "def test_special_rule():\n" + ("    x = 1\n" * 120) + "E   AssertionError: forbidden eager import json"

    def runner(**kwargs):
        nonlocal reg_calls
        if kwargs["targets"] is None:
            reg_calls += 1
            if reg_calls == 1:
                return TestReport(
                    total=5,
                    passed=4,
                    failed=1,
                    exit_code=1,
                    tests=[
                        TestCaseResult(
                            "tests/test_imports.py::test_light_imports",
                            "failed",
                            message=long_traceback,
                        )
                    ],
                )
        return passed_runner(**kwargs)

    deps = make_deps(
        root,
        tmp_path,
        [plan_reply(1), step_reply(0, counter_patch(0)), step_reply(1, counter_patch(1))],
        runner,
    )
    deps.max_test_retries = 1
    out = run_feature(REQUEST, deps, task_id="reg-repair")
    assert out.status == "success", out.message
    repair_prompt = deps.llm.calls[-1].messages[1].content
    assert "forbidden eager import json" in repair_prompt
    assert "workspace_diff" in repair_prompt and "+count = 1" in repair_prompt
    assert "feature.regression.retry" in deps.tracer.kinds()
    assert (out.workspace_path / "counter.py").read_bytes() == b"count = 2\n"
    deps.store.close()




