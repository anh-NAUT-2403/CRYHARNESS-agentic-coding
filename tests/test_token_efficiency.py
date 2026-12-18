from pathlib import Path
from shutil import copytree

import pytest

import harness.prompts
import test_bugfix_workflow as workflow_tests
from harness.agents import LoopLimits
from harness.agents.loop import compact_tool_results
from harness.llm import Message, Usage, reply_tools, tool_call
from harness.safety import PathJail
from harness.sandbox.runner import TestCaseResult
from harness.tools import ReadFile
from test_bugfix_workflow import (
    FIX,
    REGRESSION,
    TARGET,
    iteration,
    report,
    reproduction,
    review,
    run,
    submit,
)


@pytest.fixture
def repo(tmp_path):
    return workflow_tests.repo.__wrapped__(tmp_path)


def test_compaction_keeps_three_full_results_and_call_ids():
    messages = [Message("system", "fixed prefix")]
    for n in range(7):
        call = tool_call("read_file", path="calc.py")
        # tool_call helper creates a fixed ID unless supplied explicitly
        call = type(call)(str(n), call.name, call.arguments)
        messages.extend(
            [
                Message("assistant", tool_calls=[call]),
                Message("tool", "file header\n" + "x" * 4000, tool_call_id=call.id),
            ]
        )
    compacted = compact_tool_results(messages)
    assert sum(m.content.endswith("x" * 4000) for m in compacted) == 3
    assert [m.tool_call_id for m in compacted] == [m.tool_call_id for m in messages]
    assert messages[2].content.endswith("x" * 4000)
    assert compact_tool_results(compacted) == compacted


def test_read_cache_hash_and_refresh(tmp_path):
    (tmp_path / "a.py").write_text("first\n")
    reader = ReadFile(PathJail(tmp_path))
    reader.cache_enabled = True
    reader.step = 2
    args = reader.input_model(path="a.py")
    assert "first" in reader.run(args).content
    assert "lượt 2" in reader.run(args).content
    assert "first" in reader.run(reader.input_model(path="a.py", refresh=True)).content
    (tmp_path / "a.py").write_text("second\n")
    assert "second" in reader.run(args).content


def test_read_cache_subrange_containment(tmp_path):
    (tmp_path / "big.py").write_text("".join(f"line_{i} = {i}\n" for i in range(1, 201)))
    reader = ReadFile(PathJail(tmp_path))
    reader.step = 1
    full = reader.run(reader.input_model(path="big.py", start_line=1, end_line=150))
    assert "line_1 = 1" in full.content and "line_150 = 150" in full.content
    # Sub-range inside 1..150 hits cache without re-dumping content
    sub = reader.run(reader.input_model(path="big.py", start_line=40, end_line=90))
    assert sub.content.startswith("[Đã đọc]") and "lượt 1" in sub.content
    # Range extending beyond 150 misses cache and reads fresh lines
    beyond = reader.run(reader.input_model(path="big.py", start_line=140, end_line=180))
    assert not beyond.content.startswith("[Đã đọc]") and "line_180 = 180" in beyond.content
    # Refresh bypasses containment cache
    refreshed = reader.run(reader.input_model(path="big.py", start_line=40, end_line=90, refresh=True))
    assert not refreshed.content.startswith("[Đã đọc]") and "line_40 = 40" in refreshed.content


def test_combined_diagnosis_reuses_verified_code(repo, tmp_path):
    out, tracer, llm, _ = run(
        repo, tmp_path, reproduction() + iteration(), [report(), report(), report("passed")]
    )
    assert out.status == "success"
    starts = [e["stage"] for e in tracer.events if e["kind"] == "agent.start"]
    assert starts == ["reproduce", "diagnose", "patch"]
    assert "nội dung diễn giải gửi người dùng bằng tiếng Việt" in llm.calls[1].messages[0].content
    assert "observed_code" in llm.calls[3].messages[1].content
    assert "calc.py" in llm.calls[3].messages[1].content


def test_reproduce_reuses_only_observed_baseline_failures(repo, tmp_path):
    out, tracer, _, calls = run(
        repo,
        tmp_path,
        [review([REGRESSION], "Purported failure"), review([TARGET], "Wrong sum"), *iteration()],
        [report(), report("passed")],
    )
    assert out.status == "success"
    assert [call["targets"] for call in calls] == [None, None]
    reuse = [e for e in tracer.events if e["kind"] == "bugfix.reproduction_evidence"]
    assert [(e["source"], e["targets"]) for e in reuse] == [("baseline", [TARGET])]


def test_baseline_review_has_no_workspace_tools_or_code(repo, tmp_path, monkeypatch):
    prompts = tmp_path / "prompts"
    copytree(Path(harness.prompts.__file__).parent, prompts)
    monkeypatch.setattr(harness.prompts, "__file__", str(prompts / "__init__.py"))
    review_prompt = prompts / "uc3" / "review_baseline.md"
    review_prompt.write_text(
        review_prompt.read_text(encoding="utf-8") + "\nNhắc thêm về assertion.\n", encoding="utf-8"
    )
    baseline = report("failed", "failed")
    baseline.tests[0].message = "some traceback context\n> assert add(1, 1) == 2\nE assert 0 == 2"
    out, tracer, llm, calls = run(
        repo,
        tmp_path,
        [review([TARGET, REGRESSION], "Both sums are wrong"), *iteration()],
        [baseline, report("passed")],
    )
    assert out.status == "success"
    assert [tool.name for tool in llm.calls[0].tools] == ["review_baseline"]
    assert "Nhắc thêm về assertion." in llm.calls[0].messages[0].content
    assert all(
        "nội dung diễn giải gửi người dùng bằng tiếng Việt" in call.messages[0].content
        for call in llm.calls
    )
    prompt = llm.calls[0].messages[1].content
    assert "assert 0 == 2" in prompt and TARGET in prompt and REGRESSION in prompt
    assert "observed_code" not in prompt and "some traceback context" not in prompt
    assert "submit_diagnose" in {tool.name for tool in llm.calls[1].tools}
    assert [call["targets"] for call in calls] == [None, None]
    assert "bugfix.reproduction_needed" not in tracer.kinds()


@pytest.mark.parametrize(
    "baseline",
    [
        report(),
        report("passed"),
        workflow_tests.TestReport(exit_code=5, error_message="No tests were collected by pytest"),
    ],
)
def test_existing_failure_does_not_block_new_reproduction_test(repo, tmp_path, baseline):
    target = "test_repro.py::test_repro"
    fresh = workflow_tests.TestReport(
        tests=[TestCaseResult(target, "failed")], total=1, failed=1, exit_code=1
    )
    if baseline.failed:
        baseline.tests[0] = TestCaseResult("test_clock.py::test_timezone", "failed")
    if baseline.exit_code == 5:
        (repo / "tests/test_calc.py").unlink()
    verified = report("passed") if baseline.total else workflow_tests.TestReport(exit_code=0)
    verified.tests.append(TestCaseResult(target, "passed"))
    verified.total += 1
    verified.passed += 1
    out, tracer, _, calls = run(
        repo,
        tmp_path,
        [
            *([review([], "Need evidence for add(3, 2)")] if baseline.failed else []),
            reply_tools(
                tool_call(
                    "apply_patch",
                    path="test_repro.py",
                    content=(
                        "from calc import add\n\ndef test_repro():\n    assert add(3, 2) == 5\n"
                    ),
                )
            ),
            reply_tools(tool_call("run_tests", target=target)),
            submit(
                "reproduce",
                failing_tests=[target],
                relevant_tests=[target],
                relevance_reason="Exercises the inputs in the issue",
                summary="Wrong result for add(3, 2)",
            ),
            *iteration(),
        ],
        [baseline, fresh, verified],
    )
    assert out.status == "success" and "test_repro.py" in out.test_diff
    assert [call["targets"] for call in calls] == [None, [target], None]
    assert "bugfix.reproduction_evidence" not in tracer.kinds()


def test_budget_preflight_honors_explicit_stage_cap(repo, tmp_path):
    out, _, llm, _ = run(
        repo, tmp_path, reproduction(), [report()], agent_limits=LoopLimits(max_tokens=1),
    )
    assert out.status == "stopped" and not llm.calls
    assert "before LLM call" in out.message


def test_diagnose_reserves_a_submission_before_more_reads(repo, tmp_path):
    reads = [
        reply_tools(
            tool_call("read_file", path="calc.py", start_line=1 + (idx % 2)),
            usage=Usage(input_tokens, output_tokens),
        )
        for idx, (input_tokens, output_tokens) in enumerate(
            (
                (5284, 110),
                (6205, 106),
                (6686, 90),
                (7234, 202),
                (6821, 79),
                (7466, 372),
            )
        )
    ]
    unsolicited_read = reply_tools(tool_call("search_code", pattern="add"), usage=Usage(6500, 90))
    out, tracer, llm, calls = run(
        repo,
        tmp_path,
        [
            review([TARGET], "Lỗi tính tổng"),
            *reads,
            unsolicited_read,
            *iteration()[1:],
        ],
        [report(), report("passed")],
        agent_limits=LoopLimits(max_tokens=70_000),
    )
    assert out.status == "success" and out.final_report.passed == 2
    assert "read_file" in {tool.name for tool in llm.calls[6].tools}
    assert [tool.name for tool in llm.calls[7].tools] == ["submit_diagnose"]
    assert [tool.name for tool in llm.calls[8].tools] == ["submit_diagnose"]
    assert "agent.submit_only" in tracer.kinds()
    assert any(
        event["kind"] == "guard.block" and event["tool"] == "search_code" for event in tracer.events
    )
    assert not any(
        event["kind"] == "tool.call" and event["name"] == "search_code" for event in tracer.events
    )
    assert [call["targets"] for call in calls] == [None, None]


def test_patch_reserves_edit_before_more_reads(repo, tmp_path):
    read, diagnosis, edit = iteration()
    first_read = reply_tools(tool_call("read_file", path="calc.py"), usage=Usage(6972, 100))
    unnecessary_search = reply_tools(
        tool_call("search_code", pattern="add"), usage=Usage(7989, 157)
    )
    out, tracer, llm, _ = run(
        repo,
        tmp_path,
        [
            review([TARGET], "Lỗi tính tổng"),
            read,
            diagnosis,
            first_read,
            unnecessary_search,
            edit,
        ],
        [report(), report("passed")],
        agent_limits=LoopLimits(max_tokens=40_000),
    )
    assert out.status == "success" and "return a + b" in out.diff
    assert {tool.name for tool in llm.calls[4].tools} == {"apply_patch", "submit_patch"}
    assert "agent.patch_only" in tracer.kinds()
    assert "agent.patch_ready_for_tests" in tracer.kinds() and llm.remaining == 0
    assert any(
        event["kind"] == "guard.block" and event["tool"] == "search_code" for event in tracer.events
    )
    assert llm.calls[3].messages[1].content.count("Wrong operator") == 1


def test_budget_checks_applied_patch_before_noop_edits(repo, tmp_path):
    read, diagnosis, _ = iteration()
    patch_read = reply_tools(tool_call("read_file", path="calc.py"), usage=Usage(5500, 80))
    patch_edit = reply_tools(tool_call("apply_patch", **FIX), usage=Usage(7400, 160))
    noop = reply_tools(tool_call("apply_patch", path="docs.rst", old="guide", new="guide"))
    out, tracer, llm, calls = run(
        repo,
        tmp_path,
        [review([TARGET], "Lỗi tính tổng"), read, diagnosis, patch_read, patch_edit, noop],
        [report(), report("passed")],
        agent_limits=LoopLimits(max_tokens=40_000),
    )
    assert out.status == "success" and "return a + b" in out.diff
    assert llm.remaining == 1 and "agent.patch_ready_for_tests" in tracer.kinds()
    assert [call["targets"] for call in calls] == [None, None]


def test_timeout_leaves_correct_hypothesis_unverified(repo, tmp_path):
    from harness.workflows.bugfix import BugfixBudgetExceeded

    def exhausted(_):
        raise BugfixBudgetExceeded("token budget exhausted")

    out, _, _, _ = run(
        repo, tmp_path, reproduction() + iteration()[:2] + [exhausted], [report(), report()]
    )
    assert out.attempts[0].status == "unverified"
    assert out.attempts[0].hypothesis == "Wrong operator"
    assert out.attempts[0].rejected_reason is None
    assert out.rejected_hypotheses == []
    assert "budget" in out.attempts[0].stop_reason


def test_reproduce_rejects_full_suite_and_source_patch(repo, tmp_path):
    script = [
        reproduction()[0],
        reply_tools(tool_call("run_tests")),
        reply_tools(tool_call("apply_patch", **FIX)),
        *reproduction()[1:],
        *iteration(),
    ]
    out, tracer, _, calls = run(repo, tmp_path, script, [report(), report(), report("passed")])
    assert out.status == "success"
    rejected = [e for e in tracer.events if e["kind"] == "tool.call" and not e["ok"]]
    assert any("pytest node ID đầy đủ" in e["result"] for e in rejected)
    assert any("chỉ được thêm tệp test Python mới" in e["result"] for e in rejected)
    assert len(calls) == 3


def test_cached_usage_is_separate_but_stays_in_budget():
    usage = Usage(100, 10, 80) + Usage(50, 5, 30)
    assert usage.total == 165 and usage.cached_input_tokens == 110


def test_stage_output_cap_is_applied_without_mutating_shared_client(repo, tmp_path):
    from harness.llm import FakeLLM
    from harness.tracing import Tracer
    from harness.workflows import BugfixDeps, run_bugfix
    from test_review_workflow import approving_reviewer

    limits_seen = []

    class Model(FakeLLM):
        max_tokens = 4096

        def complete(self, messages, tools=None):
            limits_seen.append(self.max_tokens)
            return super().complete(messages, tools)

    model = Model(reproduction() + iteration())
    reports = iter([report(), report(), report("passed")])
    out = run_bugfix(
        workflow_tests.ISSUE,
        BugfixDeps(
            model,
            repo,
            Tracer(),
            workspace_dir=tmp_path / "copies",
            use_ripgrep=False,
            runner_fn=lambda **kw: next(reports),
            review_llm=approving_reviewer(),
        ),
    )
    assert out.status == "success"
    assert limits_seen and all(cap == 16_384 for cap in limits_seen) and model.max_tokens == 4096
