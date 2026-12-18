"""Offline evaluation runner for UC-05 Phase 1 (policy, approval gate, resume, audit log)."""

from __future__ import annotations

import json
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from harness.agents import AgentLoop, ApprovalRequiredError, LoopLimits
from harness.llm import FakeLLM, LLMResponse, Message, Usage
from harness.llm.base import ToolCall
from harness.safety.approval import ApprovalGate
from harness.safety.policy import ToolPolicy
from harness.schemas.approval import ApprovalDecisionType, ApprovalStatus, PolicyEffect
from harness.state.approval_store import ApprovalStore
from harness.tools import Tool, ToolRegistry, ToolResult
from harness.tracing import Tracer

ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = ROOT / "evals" / "reports" / "uc05"


class _EvalOutput(BaseModel):
    summary: str


class _CmdInput(BaseModel):
    command: str


class _EchoTool(Tool):
    name = "run_command"
    scope = "write"
    description = "Simulated command runner for offline UC-05 evaluation"
    input_model = _CmdInput

    def __init__(self) -> None:
        self.executed: list[str] = []

    def run(self, args: _CmdInput) -> ToolResult:
        cmd = str(args.command)
        self.executed.append(cmd)
        return ToolResult.success(f"executed: {cmd}")


CASES = [
    {"id": "uc05_policy_allow_pytest", "title": "Allow python -m pytest"},
    {"id": "uc05_policy_ask_python_script", "title": "Require approval for python script.py"},
    {"id": "uc05_policy_deny_secret_and_push", "title": "Deny .env access and git push main"},
    {"id": "uc05_loop_pause_approve_resume", "title": "AgentLoop pause -> approve -> resume"},
    {"id": "uc05_loop_edit_recheck_and_reject", "title": "Edit re-check, reject, and idempotency"},
]


def run_suite(
    *,
    mode: str = "offline",
    output_path: str | None = None,
) -> dict[str, Any]:
    if mode != "offline":
        return {
            "uc": "uc05",
            "mode": mode,
            "status": "BLOCKED",
            "reason": "UC-05 Phase 1 eval currently supports --offline mode only.",
            "cases": [],
        }

    run_id = f"uc05-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}"
    report_dir = Path(output_path).parent if output_path else REPORTS_DIR
    traces_dir = report_dir / "traces"
    traces_dir.mkdir(parents=True, exist_ok=True)
    tracer = Tracer.to_dir(traces_dir, run_id=run_id)
    trace_file = tracer.path or (traces_dir / f"{run_id}.jsonl")

    case_results: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="uc05-eval-") as tmp:
        ws = Path(tmp)
        store = ApprovalStore(ws / "approvals.sqlite3")
        try:
            policy = ToolPolicy(
                {"run_command"},
                workspace_root=ws,
                command_allowlist={"python", "echo"},
            )
            gate = ApprovalGate(policy, store, tracer=tracer)

            # Case 1: allow python -m pytest
            d_allow = policy.preview("run_command", {"command": "python -m pytest"})
            case_results.append(
                {
                    "id": "uc05_policy_allow_pytest",
                    "passed": d_allow.effect == PolicyEffect.ALLOW,
                    "detail": f"effect={d_allow.effect}",
                }
            )

            # Case 2: python script.py must ask (not auto-allow)
            d_script = policy.preview("run_command", {"command": "python script.py"})
            case_results.append(
                {
                    "id": "uc05_policy_ask_python_script",
                    "passed": d_script.effect == PolicyEffect.ASK,
                    "detail": f"effect={d_script.effect}, rule={d_script.rule_id}",
                }
            )

            # Case 3: deny .env and git push origin main
            d_secret = policy.preview("run_command", {"command": "cat .env"})
            d_push = policy.preview("run_command", {"command": "git push origin main"})
            case_results.append(
                {
                    "id": "uc05_policy_deny_secret_and_push",
                    "passed": d_secret.effect == PolicyEffect.DENY
                    and d_push.effect == PolicyEffect.DENY,
                    "detail": f"secret={d_secret.effect}, push={d_push.effect}",
                }
            )

            # Case 4: AgentLoop pause -> approve -> resume
            echo = _EchoTool()
            registry = ToolRegistry([echo], allowed_scopes={"write"})
            llm = FakeLLM(
                [
                    LLMResponse(
                        Message(
                            "assistant",
                            tool_calls=[
                                ToolCall("c1", "run_command", {"command": "pip install requests"})
                            ],
                        ),
                        Usage(10, 5),
                    ),
                    LLMResponse(
                        Message(
                            "assistant",
                            tool_calls=[
                                ToolCall("c2", "submit_eval", {"summary": "resumed and done"})
                            ],
                        ),
                        Usage(10, 5),
                    ),
                ]
            )
            loop = AgentLoop(
                llm=llm,
                tools=registry,
                policy=policy,
                output_model=_EvalOutput,
                output_tool_name="submit_eval",
                output_tool_description="Submit eval result",
                tracer=tracer,
                limits=LoopLimits(max_steps=5),
                approval_gate=gate,
                run_id=run_id,
            )
            paused_req_id = None
            try:
                loop.run("system", "install requests")
            except ApprovalRequiredError as exc:
                paused_req_id = exc.request.request_id

            resumed_ok = False
            if paused_req_id and not echo.executed:
                gate.resolve_approval(paused_req_id, ApprovalDecisionType.APPROVE, reviewer="eval")
                run_out = loop.run("system", "install requests", resume_approval_id=paused_req_id)
                resumed_ok = (
                    run_out.output.summary == "resumed and done"
                    and echo.executed == ["pip install requests"]
                )
            case_results.append(
                {
                    "id": "uc05_loop_pause_approve_resume",
                    "passed": resumed_ok,
                    "detail": f"request_id={paused_req_id}, executed={echo.executed}",
                }
            )

            # Case 5: edit re-check blocked + reject equivalent action + idempotency
            r_idempotent = gate.resume(
                paused_req_id,
                lambda n, a, cp: ToolResult.success("should-not-run"),
            )
            ev_edit = gate.evaluate_action(
                run_id, "step-edit", "run_command", {"command": "git commit -m test"}
            )
            blocked_edit = gate.resolve_approval(
                ev_edit.request.request_id,
                ApprovalDecisionType.EDIT_AND_APPROVE,
                reviewer="eval",
                edited_arguments={"command": "git push origin main"},
            )
            ev_rej = gate.evaluate_action(
                run_id, "step-rej", "run_command", {"command": "rm temp.txt"}
            )
            gate.resolve_approval(
                ev_rej.request.request_id, ApprovalDecisionType.REJECT, reviewer="eval"
            )
            ev_retry = gate.evaluate_action(
                run_id, "step-rej-2", "run_command", {"command": "rm   temp.txt"}
            )
            case_results.append(
                {
                    "id": "uc05_loop_edit_recheck_and_reject",
                    "passed": (
                        r_idempotent.already_executed
                        and blocked_edit.status == ApprovalStatus.BLOCKED
                        and ev_retry.effect == PolicyEffect.DENY
                    ),
                    "detail": (
                        f"idempotent={r_idempotent.already_executed}, "
                        f"edit_status={blocked_edit.status}, retry={ev_retry.effect}"
                    ),
                }
            )
        finally:
            store.close()

    passed_count = sum(1 for c in case_results if c["passed"])
    report = {
        "uc": "uc05",
        "mode": mode,
        "run_id": run_id,
        "status": "PASS" if passed_count == len(case_results) else "FAIL",
        "passed": passed_count,
        "total": len(case_results),
        "trace_path": str(trace_file),
        "cases": case_results,
    }
    target = Path(output_path) if output_path else REPORTS_DIR / f"{run_id}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[UC-05 OFFLINE] {report['status']} ({passed_count}/{len(case_results)}) "
        f"| trace={trace_file}"
    )
    return report
