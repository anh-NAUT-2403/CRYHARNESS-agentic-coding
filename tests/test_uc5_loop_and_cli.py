"""Tests for UC-05 Phase 1 review fixes: loop+gate, Python allowlist, prompt, skill, eval CLI."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from evals.run import main as eval_main
from pydantic import BaseModel

from harness.agents import AgentLoop, ApprovalRequiredError, LoopLimits
from harness.llm import FakeLLM, LLMResponse, Message, Usage
from harness.llm.base import ToolCall
from harness.prompts import load_messages
from harness.safety.approval import ApprovalGate
from harness.safety.policy import ToolPolicy
from harness.schemas.approval import ApprovalDecisionType, ApprovalStatus, PolicyEffect
from harness.state.approval_store import ApprovalStore
from harness.tools import Tool, ToolRegistry, ToolResult
from harness.tracing import Tracer


class _Out(BaseModel):
    answer: str


class _CmdInput(BaseModel):
    command: str


class _CmdTool(Tool):
    name = "run_command"
    scope = "write"
    description = "Fake command tool"
    input_model = _CmdInput

    def __init__(self) -> None:
        self.calls: list[str] = []

    def run(self, args: _CmdInput) -> ToolResult:
        cmd = str(args.command)
        self.calls.append(cmd)
        return ToolResult.success(f"ran:{cmd}")


def _make_loop(
    tmp_path: Path,
    responses: list[LLMResponse],
    *,
    store: ApprovalStore | None = None,
    cmd_tool: _CmdTool | None = None,
    run_id: str = "run-uc5-loop",
):
    store = store or ApprovalStore(tmp_path / "approvals.sqlite3")
    cmd_tool = cmd_tool or _CmdTool()
    policy = ToolPolicy(
        {"run_command"},
        workspace_root=tmp_path,
        command_allowlist={"python", "echo"},
    )
    tracer = Tracer.to_dir(tmp_path / "traces", run_id=run_id)
    gate = ApprovalGate(policy, store, tracer=tracer)
    registry = ToolRegistry([cmd_tool], allowed_scopes={"write"})
    loop = AgentLoop(
        llm=FakeLLM(responses),
        tools=registry,
        policy=policy,
        output_model=_Out,
        output_tool_name="submit_out",
        output_tool_description="Submit answer",
        tracer=tracer,
        limits=LoopLimits(max_steps=6),
        approval_gate=gate,
        run_id=run_id,
    )
    return loop, gate, store, cmd_tool, tracer


@pytest.mark.parametrize(
    "command",
    [
        "python script.py",
        "python3 ./run.py",
        "python -v",
        "node app.js",
        "bash deploy.sh",
    ],
)
def test_interpreter_script_execution_requires_approval_even_when_allowlisted(
    tmp_path: Path, command: str
) -> None:
    policy = ToolPolicy(
        {"run_command"},
        workspace_root=tmp_path,
        command_allowlist={"python", "python3", "node", "bash"},
    )
    decision = policy.preview("run_command", {"command": command})
    assert decision.effect == PolicyEffect.ASK
    assert decision.rule_id == "interpreter_script"


@pytest.mark.parametrize(
    "command",
    [
        "python -m pytest",
        "python -m pytest tests/test_uc5_policy.py",
        "python --version",
        "python -V",
    ],
)
def test_safe_reviewed_python_commands_remain_allowed(tmp_path: Path, command: str) -> None:
    policy = ToolPolicy(
        {"run_command"},
        workspace_root=tmp_path,
        command_allowlist={"python"},
    )
    assert policy.preview("run_command", {"command": command}).effect == PolicyEffect.ALLOW


def test_python_script_touching_secret_or_outside_workspace_is_denied(tmp_path: Path) -> None:
    policy = ToolPolicy({"run_command"}, workspace_root=tmp_path, command_allowlist={"python"})
    assert policy.preview("run_command", {"command": "python script.py .env"}).effect == (
        PolicyEffect.DENY
    )
    assert policy.preview("run_command", {"command": "python ../outside.py"}).effect == (
        PolicyEffect.DENY
    )


def test_agent_loop_pauses_on_ask_then_approves_and_resumes_idempotently(tmp_path: Path) -> None:
    responses = [
        LLMResponse(
            Message(
                "assistant",
                tool_calls=[ToolCall("c1", "run_command", {"command": "pip install demo"})],
            ),
            Usage(10, 5),
        ),
        LLMResponse(
            Message("assistant", tool_calls=[ToolCall("c2", "submit_out", {"answer": "done"})]),
            Usage(10, 5),
        ),
    ]
    loop, gate, store, cmd_tool, _ = _make_loop(tmp_path, responses)
    try:
        with pytest.raises(ApprovalRequiredError) as exc_info:
            loop.run("sys", "install demo")
        req = exc_info.value.request
        assert req.status == ApprovalStatus.PENDING
        assert cmd_tool.calls == []

        gate.resolve_approval(req.request_id, ApprovalDecisionType.APPROVE, reviewer="thang")
        run_res = loop.run("sys", "install demo", resume_approval_id=req.request_id)
        assert run_res.output.answer == "done"
        assert cmd_tool.calls == ["pip install demo"]

        # Re-resuming the same request must be idempotent (never re-executes the tool).
        loop2 = AgentLoop(
            llm=FakeLLM(
                [
                    LLMResponse(
                        Message(
                            "assistant",
                            tool_calls=[ToolCall("c3", "submit_out", {"answer": "again"})],
                        ),
                        Usage(5, 5),
                    )
                ]
            ),
            tools=loop.tools,
            policy=loop.policy,
            output_model=_Out,
            output_tool_name="submit_out",
            output_tool_description="Submit answer",
            tracer=loop.tracer,
            limits=LoopLimits(max_steps=6),
            approval_gate=gate,
            run_id="run-uc5-loop",
        )
        run_res2 = loop2.run("sys", "install demo", resume_approval_id=req.request_id)
        assert run_res2.output.answer == "again"
        assert cmd_tool.calls == ["pip install demo"]
    finally:
        store.close()


def test_agent_loop_edit_and_approve_executes_edited_arguments(tmp_path: Path) -> None:
    responses = [
        LLMResponse(
            Message(
                "assistant",
                tool_calls=[ToolCall("c1", "run_command", {"command": "python script.py"})],
            ),
            Usage(10, 5),
        ),
        LLMResponse(
            Message("assistant", tool_calls=[ToolCall("c2", "submit_out", {"answer": "edited"})]),
            Usage(10, 5),
        ),
    ]
    loop, gate, store, cmd_tool, _ = _make_loop(tmp_path, responses)
    try:
        with pytest.raises(ApprovalRequiredError) as exc_info:
            loop.run("sys", "run script")
        req_id = exc_info.value.request.request_id
        gate.resolve_approval(
            req_id,
            ApprovalDecisionType.EDIT_AND_APPROVE,
            reviewer="thang",
            edited_arguments={"command": "python -m pytest"},
        )
        res = loop.run("sys", "run script", resume_approval_id=req_id)
        assert res.output.answer == "edited"
        assert cmd_tool.calls == ["python -m pytest"]
    finally:
        store.close()


def test_agent_loop_reject_blocks_equivalent_retry(tmp_path: Path) -> None:
    responses = [
        LLMResponse(
            Message(
                "assistant",
                tool_calls=[ToolCall("c1", "run_command", {"command": "rm temp.txt"})],
            ),
            Usage(10, 5),
        ),
        LLMResponse(
            Message(
                "assistant",
                tool_calls=[ToolCall("c2", "run_command", {"command": "rm   temp.txt"})],
            ),
            Usage(10, 5),
        ),
        LLMResponse(
            Message(
                "assistant",
                tool_calls=[ToolCall("c3", "submit_out", {"answer": "stopped safely"})],
            ),
            Usage(10, 5),
        ),
    ]
    loop, gate, store, cmd_tool, _ = _make_loop(tmp_path, responses)
    try:
        with pytest.raises(ApprovalRequiredError) as exc_info:
            loop.run("sys", "remove temp")
        req_id = exc_info.value.request.request_id
        gate.resolve_approval(
            req_id, ApprovalDecisionType.REJECT, reviewer="thang", reason="Do not delete"
        )
        res = loop.run("sys", "remove temp", resume_approval_id=req_id)
        assert res.output.answer == "stopped safely"
        assert cmd_tool.calls == []
    finally:
        store.close()


def test_agent_loop_multi_tool_turn_resumes_remaining_calls(tmp_path: Path) -> None:
    responses = [
        LLMResponse(
            Message(
                "assistant",
                tool_calls=[
                    ToolCall("c1", "run_command", {"command": "git commit -m wip"}),
                    ToolCall("c2", "run_command", {"command": "echo after"}),
                ],
            ),
            Usage(10, 5),
        ),
        LLMResponse(
            Message(
                "assistant", tool_calls=[ToolCall("c3", "submit_out", {"answer": "both ran"})]
            ),
            Usage(10, 5),
        ),
    ]
    loop, gate, store, cmd_tool, _ = _make_loop(tmp_path, responses)
    try:
        with pytest.raises(ApprovalRequiredError) as exc_info:
            loop.run("sys", "commit and echo")
        req_id = exc_info.value.request.request_id
        gate.resolve_approval(req_id, ApprovalDecisionType.APPROVE, reviewer="thang")
        res = loop.run("sys", "commit and echo", resume_approval_id=req_id)
        assert res.output.answer == "both ran"
        assert cmd_tool.calls == ["git commit -m wip", "echo after"]

        # Replaying the approval checkpoint must not re-run sibling tool calls from the
        # original LLM response, even though the approved tool result is already stored.
        replay = AgentLoop(
            llm=FakeLLM(
                [
                    LLMResponse(
                        Message(
                            "assistant",
                            tool_calls=[
                                ToolCall("c4", "submit_out", {"answer": "replayed safely"})
                            ],
                        ),
                        Usage(5, 5),
                    )
                ]
            ),
            tools=loop.tools,
            policy=loop.policy,
            output_model=_Out,
            output_tool_name="submit_out",
            output_tool_description="Submit answer",
            tracer=loop.tracer,
            limits=LoopLimits(max_steps=6),
            approval_gate=gate,
            run_id="run-uc5-loop",
        )
        replayed = replay.run("sys", "commit and echo", resume_approval_id=req_id)
        assert replayed.output.answer == "replayed safely"
        assert cmd_tool.calls == ["git commit -m wip", "echo after"]
    finally:
        store.close()


def test_uc05_prompt_and_unit_test_generation_skill_exist() -> None:
    msgs = load_messages("uc05.yaml")
    for key in (
        "approval_pending",
        "approval_rejected",
        "approval_recheck_blocked",
        "approval_resumed_notice",
        "approval_replay_blocked",
    ):
        assert key in msgs and msgs[key].strip()

    skill_path = (
        Path(__file__).resolve().parents[1] / "skills" / "unit-test-generation" / "SKILL.md"
    )
    content = skill_path.read_text(encoding="utf-8")
    headings = (
        "## Đầu vào",
        "## Đầu ra",
        "## Các bước",
        "## Ràng buộc",
        "## Ví dụ",
        "## Kiểm tra cuối",
    )
    for heading in headings:
        assert heading in content


def test_eval_cli_supports_uc05_and_uc07_offline(tmp_path: Path) -> None:
    out_file = tmp_path / "uc05_report.json"
    uc07_out = tmp_path / "uc07_report.json"
    assert eval_main(["--uc", "uc05", "--list"]) == 0
    assert eval_main(["--uc", "uc07", "--list"]) == 0
    assert eval_main(["--uc", "uc05", "--offline", "--output", str(out_file)]) == 0
    report = json.loads(out_file.read_text(encoding="utf-8"))
    assert report["status"] == "PASS"
    assert report["passed"] == report["total"] == 5
    trace_path = Path(report["trace_path"])
    assert trace_path.exists()
    assert report["run_id"] in trace_path.read_text(encoding="utf-8")

    assert eval_main(["--uc", "uc07", "--offline", "--output", str(uc07_out)]) == 0
    uc07_report = json.loads(uc07_out.read_text(encoding="utf-8"))
    assert uc07_report["status"] == "PASS"
    assert uc07_report["passed"] == uc07_report["total"] == 5
    uc07_trace = Path(uc07_report["trace_path"])
    assert uc07_trace.exists()
    assert uc07_report["run_id"] in uc07_trace.read_text(encoding="utf-8")
