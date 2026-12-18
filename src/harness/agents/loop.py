"""Agent loop tổng quát: vòng lặp {model quyết định -> chạy tool -> đưa kết quả lại model}.

Vòng lặp này không biết agent làm gì (triage, sửa bug, review...). Nó nhận:
- `llm`, `tools` (registry đã lọc scope), `policy` (kiểm từng tool call), `tracer`
- `output_model`: schema của kết quả cuối. Model "nộp bài" bằng cách gọi một tool đặc biệt
  (`output_tool_name`) với tham số đúng schema.

Điều kiện dừng (đều có kiểm soát, không bao giờ lặp vô hạn):
- thành công: model nộp kết quả hợp lệ
- `StepLimitExceeded`: quá `max_steps` lượt chính của agent
- `TokenBudgetExceeded`: tổng token vượt `max_tokens`
- `SchemaRepairExhausted`: nộp sai schema quá `max_repairs` lần sửa
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, replace
from pathlib import PurePosixPath
from typing import Generic, TypeVar

from pydantic import BaseModel, ConfigDict, ValidationError

from harness.llm import LLMClient, LLMResponse, Message, Usage
from harness.llm.base import OutputLimitError, ToolArgumentsError, ToolCall
from harness.llm.context import (
    FILE_TOOLS, ContextSources, context_breakdown, context_contents, estimate_tokens,
)
from harness.prompts import load_messages
from harness.safety import redact_secret_values
from harness.safety.approval import ApprovalGate
from harness.safety.injection import scan, wrap_untrusted
from harness.safety.policy import ToolPolicy
from harness.schemas import ToolSpec, json_schema_for
from harness.schemas.approval import (
    ApprovalCheckpoint,
    ApprovalRequest,
    ApprovalStatus,
    PolicyEffect,
)
from harness.schemas.issue import NonEmptyStr
from harness.schemas.tooling import validation_message
from harness.tools import ToolRegistry, ToolResult
from harness.tools.fs import READ_CACHE_PREFIX
from harness.tracing import Tracer

T = TypeVar("T", bound=BaseModel)

PREVIOUS_RESULT_PREFIX = "[Kết quả trước"
_READ_SEGMENT_LIMIT = 2_400
_READ_EVIDENCE_LIMIT = 4_800
_READ_SEGMENT_SEP = "\n---\n"


def _clear_tool_caches(tools) -> None:
    for registered in tools:
        cache = getattr(registered, "cache", None)
        if isinstance(cache, dict):
            cache.clear()


def _merge_read_evidence(
    previous: str | None, new_content: str, *, file_changed: bool
) -> str:
    """Merge read_file segments (<=4800 chars, drop oldest on overflow), keeping search_code lines at the end."""
    new_seg = new_content[:_READ_SEGMENT_LIMIT]
    new_header = new_seg.splitlines()[0] if new_seg else ""

    old_segments: list[str] = []
    search_lines: list[str] = []
    if previous and not file_changed:
        body_lines: list[str] = []
        for line in previous.splitlines():
            if line.startswith("search_code:"):
                if line not in search_lines:
                    search_lines.append(line)
            else:
                body_lines.append(line)
        body_text = "\n".join(body_lines).strip()
        if body_text:
            old_segments = [seg.strip() for seg in body_text.split(_READ_SEGMENT_SEP) if seg.strip()]

    duplicate = bool(
        new_header and any(seg.splitlines()[:1] == [new_header] for seg in old_segments)
    )
    segments = list(old_segments) if duplicate else [*old_segments, new_seg]
    if not segments:
        segments = [new_seg]

    def assemble(segs: list[str], slines: list[str]) -> str:
        joined = _READ_SEGMENT_SEP.join(segs)
        return f"{joined}\n" + "\n".join(slines) if slines else joined

    while len(segments) > 1 and len(assemble(segments, search_lines)) > _READ_EVIDENCE_LIMIT:
        segments.pop(0)

    merged = assemble(segments, search_lines)
    if len(merged) > _READ_EVIDENCE_LIMIT:
        while search_lines and len(assemble(segments, search_lines)) > _READ_EVIDENCE_LIMIT:
            search_lines.pop()
        merged = assemble(segments, search_lines)[:_READ_EVIDENCE_LIMIT]
    return merged


class ToolHistorySummary(BaseModel):
    model_config = ConfigDict(extra="forbid")
    summaries: dict[str, NonEmptyStr]


_SUMMARY_TOOL = ToolSpec(
    "submit_context_summary",
    "Submit one shorter, task-relevant summary per requested result index.",
    json_schema_for(ToolHistorySummary),
)


class LoopError(Exception):
    """Gốc của mọi lỗi dừng vòng lặp. Message đủ rõ để hiển thị cho người dùng."""


class StepLimitExceeded(LoopError):
    pass


class TokenBudgetExceeded(LoopError):
    pass


class OutputLimitRetriesExhausted(LoopError):
    pass


class SchemaRepairExhausted(LoopError):
    def __init__(self, errors: list[str]) -> None:
        self.errors = errors
        super().__init__(
            f"model output failed validation {len(errors)} times; giving up. "
            f"Last error: {errors[-1]}"
        )


class ApprovalRequiredError(LoopError):
    """Vòng lặp tạm dừng chờ người dùng duyệt một hành động rủi ro."""

    def __init__(self, request: ApprovalRequest, checkpoint: ApprovalCheckpoint) -> None:
        self.request = request
        self.checkpoint = checkpoint
        super().__init__(
            f"approval required for tool '{request.tool_name}' "
            f"(request_id={request.request_id}, rule={request.rule_id}): {request.reason}"
        )


@dataclass(frozen=True)
class LoopLimits:
    max_steps: int = 18  # số lượt chính của agent, mỗi lượt có thể tóm tắt lịch sử một lần
    max_tokens: int | None = 2_000_000  # None uses only the per-request context cap.
    max_repairs: int = 2  # số lần được sửa lại khi nộp sai schema


@dataclass
class AgentRun(Generic[T]):
    output: T
    steps: int
    tool_calls: int
    repairs: int
    usage: Usage
    cost_usd: float | None
    inspected_files: dict[str, str] = field(default_factory=dict)
    file_hashes: dict[str, str] = field(default_factory=dict)
    changed_files: set[str] = field(default_factory=set)


class AgentLoop(Generic[T]):
    def __init__(
        self,
        *,
        llm: LLMClient,
        tools: ToolRegistry,
        policy: ToolPolicy,
        output_model: type[T],
        output_tool_name: str,
        output_tool_description: str,
        tracer: Tracer,
        limits: LoopLimits | None = None,
        output_validator: Callable[[T, dict[str, str]], None] | None = None,
        action_guard: Callable[[], None] | None = None,
        extra_error_steps: int = 0,
        output_limit_retries: int | None = None,
        initial_evidence: dict[str, str] | None = None,
        compact_results: bool = False,
        compact_at_tokens: int | None = None,
        max_input_tokens: int | None = None,
        prompt_overrides: dict[str, str] | None = None,
        submit_when: Callable[[list[Message], list[ToolSpec]], bool] | None = None,
        finish_tools: tuple[str, ...] = (),
        one_repair_per_turn: bool = False,
        tool_budget_warning: int = 0,
        finish_output: Callable[[], T | None] | None = None,
        observe_tool_result: Callable[[str, object, ToolResult], None] | None = None,
        approval_gate: ApprovalGate | None = None,
        run_id: str | None = None,
    ) -> None:
        self.llm = llm
        self.tools = tools
        self.policy = policy
        self.output_model = output_model
        self.output_tool_name = output_tool_name
        self.tracer = tracer
        self.limits = limits or LoopLimits()
        self.output_validator = output_validator
        self.action_guard = action_guard
        self.extra_error_steps = extra_error_steps
        self.output_limit_retries = output_limit_retries
        self.initial_evidence = initial_evidence or {}
        self.compact_results = compact_results
        if compact_at_tokens is not None and compact_at_tokens < 1:
            raise ValueError("Context compaction threshold must be positive")
        if max_input_tokens is not None and max_input_tokens < 1:
            raise ValueError("Model context must leave room for input tokens")
        self.compact_at_tokens = compact_at_tokens
        self.max_input_tokens = max_input_tokens
        self.submit_when = submit_when
        self.finish_tools = {output_tool_name, *finish_tools}
        # Nhiều lần nộp lỗi trong CÙNG một lượt chỉ tính là một lần sửa schema.
        self.one_repair_per_turn = one_repair_per_turn
        # Còn N lần gọi tool thì nhắc model tự nộp trước khi bị khoá chỉ còn tool nộp (0 = tắt).
        self.tool_budget_warning = tool_budget_warning
        self.finish_output = finish_output
        self.observe_tool_result = observe_tool_result
        self.approval_gate = approval_gate
        self.run_id = run_id or getattr(tracer, "run_id", None) or "agent-run"
        self.prompts = {**load_messages("agent-loop.yaml"), **(prompt_overrides or {})}
        self.uc05_prompts = load_messages("uc05.yaml")
        self._output_spec = ToolSpec(
            output_tool_name, output_tool_description, json_schema_for(output_model)
        )

    def run(
        self,
        system: str,
        user: str,
        *,
        resume_approval_id: str | None = None,
        context_sources: ContextSources | None = None,
    ) -> AgentRun[T]:
        messages = [Message("system", system), Message("user", user)]
        sources = context_sources or ContextSources(chat=len(user))
        prompts, tool = self.prompts, self.output_tool_name
        specs = [self._describe_tool(spec) for spec in self.tools.specs()]
        specs.append(self._output_spec)
        usage = Usage()
        token_budget = self.limits.max_tokens
        cost: float | None = None
        repairs = 0
        repair_step: int | None = None
        budget_warned = False
        forced_notified = False
        output_limit_failures = 0
        tool_calls = 0
        inspected_files: dict[str, str] = dict(self.initial_evidence)
        file_hashes: dict[str, str] = {}
        errors: list[str] = []
        rejection = ""
        step = 0
        start_step = 1
        repaired_with_tool = False
        allowed_to_finish: set[str] | None = None
        attempted_summaries: set[int] = set()
        resumed_calls: list[ToolCall] = []
        resumed_correcting = False
        resumed_finish_repair = False
        resumed_specs = specs
        last_tool_sig: tuple[str, str] | None = None
        same_tool_streak = 0

        def record_llm_call(
            response: LLMResponse,
            started: float,
            *,
            invalid_tool: str | None = None,
            invalid_arguments: str = "",
            purpose: str | None = None,
            context_tokens: dict[str, int] | None,
        ) -> None:
            nonlocal usage, cost
            usage += response.usage
            if response.cost_usd is not None:
                cost = (cost or 0.0) + response.cost_usd
            self.tracer.event(
                "llm.call",
                step=step,
                input_tokens=response.usage.input_tokens,
                output_tokens=response.usage.output_tokens,
                context_by_source=context_tokens,
                context_contents=response.context_contents,
                cached_input_tokens=response.usage.cached_input_tokens,
                cost_usd=response.cost_usd,
                duration_ms=round((time.perf_counter() - started) * 1000, 2),
                stop_reason=response.stop_reason,
                requested_tools=[invalid_tool] if invalid_tool else [
                    call.name for call in response.message.tool_calls
                ],
                **({"purpose": purpose} if purpose else {}),
                **({"discarded": True, "error": invalid_arguments} if invalid_arguments else {}),
            )
            if token_budget is not None and usage.total > token_budget:
                raise TokenBudgetExceeded(
                    f"token budget exceeded ({usage.total} > {token_budget})"
                )

        def reject(
            detail: str, step: int, *, reason: str = "validation", explanation: str | None = None,
            preview: str | None = None,
        ) -> None:
            nonlocal repairs, rejection, output_limit_failures, repair_step
            separate = reason == "output_limit" and self.output_limit_retries is not None
            if separate:
                output_limit_failures += 1
                attempt = output_limit_failures
            else:
                if not (self.one_repair_per_turn and repair_step == step):
                    repairs += 1
                repair_step = step
                errors.append(detail)
                attempt = repairs
            rejection = detail
            self.tracer.event(
                "submit.invalid", step=step, repairs=attempt, errors=detail,
                submission_tool=tool, reason=reason,
                **({"explanation": explanation} if explanation else {}),
                **({"arguments_preview": preview} if preview else {}),
            )
            if separate:
                if output_limit_failures > self.output_limit_retries:
                    raise OutputLimitRetriesExhausted(detail)
                return
            if repairs > self.limits.max_repairs:
                raise SchemaRepairExhausted(errors)

        def submit(raw: object, step: int, call_id: str | None = None) -> AgentRun[T] | None:
            try:
                output = self.output_model.model_validate(raw)
                if self.output_validator is not None:
                    self.output_validator(output, inspected_files)
            except ValueError as exc:
                detail = _format_errors(exc) if isinstance(exc, ValidationError) else str(exc)
                note = None
                if isinstance(raw, dict):
                    raw_note = raw.get("explanation") or raw.get("summary")
                    if isinstance(raw_note, str) and raw_note.strip():
                        note = redact_secret_values(raw_note.strip())[:500]
                preview = None
                if self.one_repair_per_turn:
                    # Ghi một đoạn ngắn (đã che secret) của bản nộp hỏng để chẩn đoán qua trace.
                    preview = redact_secret_values(
                        json.dumps(raw, ensure_ascii=False, default=str)
                    )[:400]
                reject(detail, step, explanation=note, preview=preview)
                messages.append(
                    Message(
                        "tool" if call_id is not None else "user",
                        prompts["invalid_submission"].format(detail=detail, tool=tool),
                        tool_call_id=call_id,
                    )
                )
                return None
            self.tracer.event("submit.ok", step=step, repairs=repairs)
            return AgentRun(
                output,
                step,
                tool_calls,
                repairs,
                usage,
                cost,
                inspected_files=inspected_files,
                file_hashes=file_hashes,
            )

        def finish_from_tools() -> AgentRun[T] | None:
            if self.finish_output is None or rejection:
                return None
            candidate = self.finish_output()
            if candidate is None:
                return None
            final = submit(candidate.model_dump(), step)
            if final is not None:
                self.tracer.event("agent.patch_ready_for_tests", step=step)
            return final

        normal_steps = self.limits.max_steps

        def make_checkpoint_context(
            call_id: str,
            remaining: list[ToolCall],
            *,
            correcting_flag: bool,
            finish_repair_flag: bool,
            repair_credit: int,
        ) -> dict[str, object]:
            return {
                "messages": _serialize_messages(messages),
                "step": step,
                "tool_calls": tool_calls,
                "repairs": repairs,
                "output_limit_failures": output_limit_failures,
                "usage": asdict(usage),
                "cost": cost,
                "inspected_files": dict(inspected_files),
                "file_hashes": dict(file_hashes),
                "errors": list(errors),
                "rejection": rejection,
                "repaired_with_tool": repaired_with_tool,
                "allowed_to_finish": (
                    sorted(allowed_to_finish) if allowed_to_finish is not None else None
                ),
                "attempted_summaries": sorted(attempted_summaries),
                "correcting": correcting_flag,
                "finish_repair": finish_repair_flag,
                "repair_credit": repair_credit,
                "call_id": call_id,
                "remaining_calls": _serialize_calls(remaining),
            }

        def record_evidence(call_name: str, call_args: object, result: ToolResult) -> None:
            reader = self.tools._tools.get("read_file")
            if (
                call_name == "read_file"
                and isinstance(call_args, dict)
                and result.ok
                and result.content
                and reader is not None
            ):
                p = call_args.get("path")
                if p and isinstance(p, str):
                    norm_p = str(PurePosixPath(p.replace("\\", "/")))
                    if not result.content.startswith(READ_CACHE_PREFIX):
                        new_hash = hashlib.sha256(
                            reader.jail.resolve(p).read_bytes()
                        ).hexdigest()
                        prev_hash = file_hashes.get(norm_p)
                        file_changed = prev_hash is not None and prev_hash != new_hash
                        inspected_files[norm_p] = _merge_read_evidence(
                            inspected_files.get(norm_p),
                            result.content,
                            file_changed=file_changed,
                        )
                        file_hashes[norm_p] = new_hash
            elif (
                call_name == "search_code"
                and isinstance(call_args, dict)
                and result.ok
                and result.content
                and not result.content.startswith("Không tìm thấy kết quả cho ")
            ):
                pattern = str(call_args.get("pattern", ""))
                for line in result.content.splitlines():
                    parts = line.split(":", 2)
                    if len(parts) >= 2 and parts[1].strip().isdigit():
                        fpath = str(PurePosixPath(parts[0].strip().replace("\\", "/")))
                        if "." not in fpath:
                            continue
                        snippet = parts[2].strip()[:120] if len(parts) == 3 else ""
                        entry = (
                            f"search_code: {fpath}:{parts[1].strip()} {snippet}".strip()
                            if snippet
                            else f"search_code: mẫu {pattern!r} khớp ở dòng {parts[1].strip()}"
                        )
                        if fpath not in inspected_files:
                            inspected_files[fpath] = entry
                        elif inspected_files[fpath].startswith("search_code:"):
                            existing_lines = inspected_files[fpath].splitlines()
                            if len(existing_lines) < 3 and entry not in existing_lines:
                                inspected_files[fpath] += "\n" + entry

        def run_tool_calls(
            calls: list[ToolCall],
            *,
            active_specs: list[ToolSpec],
            correcting_flag: bool,
            finish_repair_flag: bool,
            repair_credit: int,
        ) -> AgentRun[T] | None:
            nonlocal tool_calls, repaired_with_tool, rejection, last_tool_sig, same_tool_streak
            for idx, call in enumerate(calls):
                if self.action_guard is not None:
                    self.action_guard()
                if call.name == self.output_tool_name:
                    last_tool_sig = None
                    same_tool_streak = 0
                    submitted = submit(call.arguments, step, call.id)
                    if submitted is not None:
                        return submitted
                    continue

                tool_calls += 1
                sig = (call.name, json.dumps(call.arguments, sort_keys=True, ensure_ascii=False, default=str))
                if sig == last_tool_sig:
                    same_tool_streak += 1
                else:
                    last_tool_sig = sig
                    same_tool_streak = 1

                if same_tool_streak >= 3:
                    reason = (
                        f"Doom loop: đã gọi '{call.name}' với tham số giống hệt nhau 3 lần liên tiếp. "
                        f"Hãy đổi hướng, dùng tham số khác hoặc nộp kết quả bằng '{tool}'."
                    )
                    self.tracer.event("guard.block", tool=call.name, rule_id="doom_loop", reason=reason)
                    result = ToolResult.error(reason)
                elif allowed_to_finish is not None and all(
                    spec.name != call.name for spec in active_specs
                ):
                    reason = prompts["submission_tool_block"].format(
                        tools=", ".join(spec.name for spec in active_specs)
                    )
                    self.tracer.event("guard.block", tool=call.name, reason=reason)
                    result = ToolResult.error(reason)
                elif finish_repair_flag:
                    result = ToolResult.error(prompts["repair_completed"].format(tool=tool))
                else:
                    ctx = (
                        make_checkpoint_context(
                            call.id,
                            calls[idx + 1 :],
                            correcting_flag=correcting_flag,
                            finish_repair_flag=finish_repair_flag,
                            repair_credit=repair_credit,
                        )
                        if self.approval_gate is not None
                        else None
                    )
                    result = self._execute_tool(
                        call.name,
                        call.arguments,
                        repair_credit,
                        step=step,
                        checkpoint_context=ctx,
                    )
                if correcting_flag and (result.ok or not result.retryable):
                    repaired_with_tool = True
                if not result.ok and result.retryable:
                    rejection = result.content
                messages.append(Message("tool", result.content, tool_call_id=call.id))
                record_evidence(call.name, call.arguments, result)
            return None

        if resume_approval_id is not None:
            if self.approval_gate is None:
                raise ValueError("approval_gate is required to resume an approval checkpoint")
            saved_req = self.approval_gate.store.get_request(resume_approval_id)
            if saved_req.run_id != self.run_id:
                raise ValueError("Approval checkpoint belongs to a different run")
            if saved_req.status == ApprovalStatus.PENDING:
                raise ApprovalRequiredError(saved_req, saved_req.checkpoint)
            ctx = saved_req.checkpoint.context
            if not isinstance(ctx, dict) or "messages" not in ctx:
                raise ValueError("Approval checkpoint does not contain AgentLoop state")
            messages = _deserialize_messages(ctx["messages"])
            step = int(ctx.get("step", 1))
            tool_calls = int(ctx.get("tool_calls", 0))
            repairs = int(ctx.get("repairs", 0))
            output_limit_failures = int(ctx.get("output_limit_failures", 0))
            usage = Usage(**ctx.get("usage", {}))
            cost = ctx.get("cost")
            inspected_files = dict(ctx.get("inspected_files", {}))
            file_hashes = dict(ctx.get("file_hashes", {}))
            errors = list(ctx.get("errors", []))
            rejection = str(ctx.get("rejection", ""))
            repaired_with_tool = bool(ctx.get("repaired_with_tool", False))
            raw_allowed = ctx.get("allowed_to_finish")
            allowed_to_finish = set(raw_allowed) if raw_allowed is not None else None
            attempted_summaries = set(ctx.get("attempted_summaries", []))
            resumed_correcting = bool(ctx.get("correcting", False))
            resumed_finish_repair = bool(ctx.get("finish_repair", False))
            resumed_repair_credit = int(ctx.get("repair_credit", max(0, step - normal_steps)))
            paused_call_id = str(ctx.get("call_id", ""))
            resumed_calls = _deserialize_calls(ctx.get("remaining_calls", []))
            if allowed_to_finish is not None:
                resumed_specs = [spec for spec in specs if spec.name in allowed_to_finish]

            if saved_req.status in {ApprovalStatus.REJECTED, ApprovalStatus.BLOCKED}:
                reason_text = saved_req.reason
                resumed_result = ToolResult.error(
                    self.uc05_prompts["approval_rejected"].format(reason=reason_text, tool=tool)
                )
            else:
                captured: list[ToolResult] = []

                def _exec_resumed(
                    tool_name: str, tool_args: object, _checkpoint: ApprovalCheckpoint
                ) -> dict[str, object]:
                    if self.action_guard is not None:
                        self.action_guard()
                    tr = self._invoke_and_trace_tool(tool_name, tool_args)
                    captured.append(tr)
                    return {"ok": tr.ok, "content": tr.content, "truncated": tr.truncated}

                resumed = self.approval_gate.resume(resume_approval_id, _exec_resumed)
                if resumed.effect == PolicyEffect.DENY:
                    reason_text = resumed.request.reason if resumed.request else "blocked"
                    resumed_result = ToolResult.error(
                        self.uc05_prompts["approval_recheck_blocked"].format(
                            reason=reason_text, tool=tool
                        )
                    )
                elif captured:
                    resumed_result = captured[0]
                elif isinstance(resumed.execution_result, dict) and "content" in (
                    resumed.execution_result
                ):
                    resumed_result = ToolResult(
                        ok=bool(resumed.execution_result.get("ok", True)),
                        content=str(resumed.execution_result.get("content", "")),
                        truncated=bool(resumed.execution_result.get("truncated", False)),
                    )
                else:
                    resumed_result = ToolResult.success(str(resumed.execution_result or ""))

            if resumed_correcting and (resumed_result.ok or not resumed_result.retryable):
                repaired_with_tool = True
            if not resumed_result.ok and resumed_result.retryable:
                rejection = resumed_result.content
            messages.append(Message("tool", resumed_result.content, tool_call_id=paused_call_id))
            final_args = (
                saved_req.edited_arguments
                if saved_req.status == ApprovalStatus.EDITED_AND_APPROVED
                else saved_req.arguments
            )
            record_evidence(saved_req.tool_name, final_args, resumed_result)
            if resumed_calls:
                if self.approval_gate.store.claim_continuation(resume_approval_id):
                    done = run_tool_calls(
                        resumed_calls,
                        active_specs=resumed_specs,
                        correcting_flag=resumed_correcting,
                        finish_repair_flag=resumed_finish_repair,
                        repair_credit=resumed_repair_credit,
                    )
                    if done is not None:
                        return done
                else:
                    # The approved action itself is idempotent, but sibling calls from the
                    # same LLM response used to replay on a second resume. Fail closed for
                    # those calls while still allowing a saved output submission to finish.
                    for call in resumed_calls:
                        if call.name == self.output_tool_name:
                            done = run_tool_calls(
                                [call],
                                active_specs=resumed_specs,
                                correcting_flag=resumed_correcting,
                                finish_repair_flag=resumed_finish_repair,
                                repair_credit=resumed_repair_credit,
                            )
                            if done is not None:
                                return done
                            continue
                        reason = self.uc05_prompts["approval_replay_blocked"].format(
                            tool=call.name
                        )
                        self.tracer.event("guard.block", tool=call.name, reason=reason)
                        messages.append(Message("tool", reason, tool_call_id=call.id))
            finished = finish_from_tools()
            if finished is not None:
                return finished
            start_step = step + 1

        for next_step in range(start_step, normal_steps + self.extra_error_steps + 1):
            extra = next_step > normal_steps
            # After a successful repair tool, the only remaining work is to submit it.
            finish_repair = extra and repaired_with_tool and not rejection
            if extra and not (rejection or finish_repair):
                break
            step = next_step
            if self.extra_error_steps and self.action_guard:
                self.action_guard()
            if extra:
                self.tracer.event("agent.repair_turn", step=step, extra=step - normal_steps)
                messages.append(
                    Message(
                        "user",
                        prompts["repair_turn"].format(
                            step=step - normal_steps, total=self.extra_error_steps, tool=tool
                        ),
                    )
                )
            correcting = bool(rejection)
            repaired_with_tool = False
            rejection = ""
            if token_budget is not None and usage.total >= token_budget:
                raise TokenBudgetExceeded(
                    f"token budget exceeded ({usage.total} >= {token_budget})"
                )

            # Nếu đã hết lượt gọi tool hoặc ở bước cuối cùng, chỉ cho phép output tool
            repair_credit = max(0, step - normal_steps)
            if (
                correcting
                and not finish_repair
                and self.extra_error_steps > 0
                and len(self.finish_tools) > 1
                and self.policy.calls_made >= self.policy.max_tool_calls + repair_credit
                and self.policy.calls_made < self.policy.max_tool_calls + self.extra_error_steps
            ):
                repair_credit = (self.policy.calls_made - self.policy.max_tool_calls) + 1
                if allowed_to_finish is None:
                    allowed_to_finish = self.finish_tools
            current_specs = specs
            if (
                self.policy.calls_made >= self.policy.max_tool_calls + repair_credit
                or finish_repair
                or (step == normal_steps and not (self.extra_error_steps and correcting))
            ):
                current_specs = [self._output_spec]
            if self.tool_budget_warning:
                left = self.policy.max_tool_calls - self.policy.calls_made
                if not budget_warned and 0 < left <= self.tool_budget_warning:
                    budget_warned = True
                    self.tracer.event("agent.tool_budget_warning", step=step, calls_left=left)
                    messages.append(Message(
                        "user", prompts["tool_budget_warning"].format(left=left, tool=tool)
                    ))
                if (
                    not forced_notified
                    and current_specs == [self._output_spec]
                    and self.policy.calls_made >= self.policy.max_tool_calls
                ):
                    forced_notified = True
                    self.tracer.event("agent.forced_submission", step=step)
                    messages.append(Message("user", prompts["forced_submission"].format(tool=tool)))

            if step == normal_steps:
                messages.append(Message("user", prompts["last_step"].format(tool=tool)))
            elif step == self.limits.max_steps - 1:
                messages.append(
                    Message(
                        "user",
                        prompts["near_last_step"].format(step=step, total=normal_steps, tool=tool),
                    )
                )

            if self.compact_results:
                compacted_results = compact_tool_results(messages)
                if compacted_results != messages:
                    messages = compacted_results
                    _clear_tool_caches(self.tools._tools.values())
            if self.compact_at_tokens is not None or self.max_input_tokens is not None:
                # shortcut: approximate prompt size; use provider tokenization for an exact cap.
                before = after = estimate_tokens(messages, current_specs)
                if (
                    (self.compact_at_tokens is not None and before >= self.compact_at_tokens)
                    or (self.max_input_tokens is not None and before > self.max_input_tokens)
                ):
                    started = time.perf_counter()
                    summary_budget = (
                        token_budget - usage.total
                        if token_budget is not None
                        else (self.max_input_tokens or before) + 1
                    )
                    compacted, response = self._summarize_tool_history(
                        messages, current_specs, user, sources, attempted_summaries,
                        summary_budget,
                    )
                    if response is not None:
                        record_llm_call(
                            response, started, purpose="context_compaction",
                            context_tokens=response.context_tokens,
                        )
                        if token_budget is not None and usage.total >= token_budget:
                            raise TokenBudgetExceeded(
                                f"token budget exceeded ({usage.total} >= {token_budget})"
                            )
                        after = estimate_tokens(compacted, current_specs)
                        if after < before:
                            messages = compacted
                            _clear_tool_caches(self.tools._tools.values())
                            self.tracer.event(
                                "agent.context.compacted", step=step, before=before, after=after,
                                method="llm",
                            )
                        else:
                            self.tracer.event("agent.context.compaction_skipped", step=step)
                            after = before
                if self.max_input_tokens is not None and after > self.max_input_tokens:
                    raise TokenBudgetExceeded(
                        f"Đầu vào vượt giới hạn ngữ cảnh của model "
                        f"({after} > {self.max_input_tokens} tokens)"
                    )
            budget_reason = None
            if allowed_to_finish is None:
                if self.submit_when is not None and self.submit_when(messages, current_specs):
                    budget_reason = "token_budget"
                elif (
                    len(self.finish_tools) > 1
                    and self.policy.calls_made == self.policy.max_tool_calls - 1
                ):
                    budget_reason = "tool_budget"
            if budget_reason is not None:
                allowed_to_finish = self.finish_tools
                needs_edit = "apply_patch" in allowed_to_finish
                needs_test = "run_tests" in allowed_to_finish
                if needs_test:
                    event, prompt = "agent.test_only", "budget_test"
                elif needs_edit:
                    event, prompt = "agent.patch_only", "budget_patch"
                else:
                    event, prompt = "agent.submit_only", "budget_submission"
                self.tracer.event(event, step=step, reason=budget_reason)
                messages.append(Message("user", prompts[prompt].format(tool=tool)))
            if allowed_to_finish is not None:
                current_specs = [spec for spec in current_specs if spec.name in allowed_to_finish]
            reader = self.tools._tools.get("read_file")
            if reader is not None:
                reader.step = step
            invalid_arguments = ""
            invalid_tool = None
            truncated_output = False
            started = time.perf_counter()
            try:
                resp = self.llm.complete(messages, current_specs)
            except ToolArgumentsError as exc:
                invalid_arguments = str(exc)
                truncated_output = isinstance(exc, OutputLimitError)
                if any(spec.name == exc.tool_name for spec in current_specs):
                    invalid_tool = exc.tool_name
                resp = LLMResponse(
                    Message("assistant"), exc.usage, cost_usd=exc.cost_usd,
                    context_tokens=exc.context_tokens,
                    context_contents=exc.context_contents,
                )
            if resp.context_contents is None:
                resp = replace(resp, context_contents=context_contents(messages, current_specs))
            record_llm_call(
                resp, started, invalid_tool=invalid_tool, invalid_arguments=invalid_arguments,
                context_tokens=resp.context_tokens or context_breakdown(
                    messages, current_specs, resp.usage.input_tokens, sources
                ),
            )
            if invalid_arguments:
                reject(
                    invalid_arguments, step,
                    reason="output_limit" if truncated_output else "invalid_arguments",
                )
                if (
                    self.submit_when is not None
                    and invalid_tool == tool
                    and allowed_to_finish != {tool}
                ):
                    allowed_to_finish = {tool}
                    self.tracer.event(
                        "agent.submit_only",
                        step=step + 1,
                        reason="output_limit" if truncated_output else "invalid_submission",
                    )
                prompt = (
                    "invalid_submission_arguments"
                    if allowed_to_finish == {tool}
                    else "invalid_arguments"
                )
                feedback = prompts[prompt].format(tool=tool)
                safe_error = redact_secret_values(invalid_arguments)
                if truncated_output:
                    feedback = f"{safe_error}\n{feedback}"
                    if "output_limit" in prompts:
                        feedback = f"{safe_error}\n{prompts['output_limit'].format(tool=tool)}"
                    elif invalid_tool is None:
                        feedback = f"{safe_error}\n{prompts['text_reply'].format(tool=tool)}"
                else:
                    feedback = f"{safe_error}\n{feedback}"
                messages.append(Message("user", feedback))
                continue
            messages.append(resp.message)

            if not resp.message.tool_calls:
                # Text JSON must pass the same validators and repair budget as tool submissions.
                match = re.search(r"(\{.*\})", resp.message.content or "", re.DOTALL)
                if match:
                    try:
                        data = json.loads(match.group(1))
                    except json.JSONDecodeError:
                        data = match.group(1)
                    result = submit(data, step)
                    if result is not None:
                        return result
                    continue

                messages.append(Message("user", prompts["text_reply"].format(tool=tool)))
                continue

            done = run_tool_calls(
                resp.message.tool_calls,
                active_specs=current_specs,
                correcting_flag=correcting,
                finish_repair_flag=finish_repair,
                repair_credit=repair_credit,
            )
            if done is not None:
                return done
            finished = finish_from_tools()
            if finished is not None:
                return finished

        raise StepLimitExceeded(
            f"agent did not submit a result within {step} steps ({tool_calls} tool calls)"
            + (f". Last rejection: {rejection}" if rejection else "")
        )

    def _describe_tool(self, spec: ToolSpec) -> ToolSpec:
        description = self.prompts.get(f"tool_{spec.name}")
        if description is None:
            return spec
        # The prompt describes the arguments in the same language as the tool.
        properties = {
            name: {key: value for key, value in schema.items() if key != "description"}
            for name, schema in spec.input_schema.get("properties", {}).items()
        }
        return replace(
            spec,
            description=description,
            input_schema={**spec.input_schema, "properties": properties},
        )

    def _summarize_tool_history(
        self,
        messages: list[Message],
        specs: list[ToolSpec],
        task_input: str,
        sources: ContextSources,
        attempted: set[int],
        remaining_tokens: int,
    ) -> tuple[list[Message], LLMResponse | None]:
        positions = [index for index, message in enumerate(messages) if message.role == "tool"]
        selected = [
            index for index in positions
            if index not in attempted
            and not messages[index].content.startswith(PREVIOUS_RESULT_PREFIX)
        ]
        calls = {call.id: call for message in messages for call in message.tool_calls}
        max_summary_input = min(self.max_input_tokens or remaining_tokens, remaining_tokens - 1)
        while selected:
            history = {}
            for index in selected:
                message = messages[index]
                call = calls.get(message.tool_call_id or "")
                history[str(index)] = {
                    "tool": call.name if call else None,
                    "arguments": call.arguments if call else {},
                    "result": message.content,
                }
            summary_messages = [
                Message("system", self.prompts["context_compaction"]),
                Message(
                    "user",
                    task_input + "\n" + wrap_untrusted(
                        redact_secret_values(json.dumps(history, ensure_ascii=False)),
                        label="tool_history",
                    ),
                ),
            ]
            if estimate_tokens(summary_messages, [_SUMMARY_TOOL]) <= max_summary_input:
                break
            selected = selected[:len(selected) // 2]
        if not selected:
            return messages, None

        attempted.update(selected)
        try:
            response = self.llm.complete(summary_messages, [_SUMMARY_TOOL])
        except ToolArgumentsError as exc:
            response = LLMResponse(Message("assistant"), exc.usage, cost_usd=exc.cost_usd)
        summary_sources = ContextSources(
            chat=sources.chat,
            files=sources.files + sum(
                len(item["result"]) for item in history.values() if item["tool"] in FILE_TOOLS
            ),
        )
        response = replace(
            response,
            context_tokens=context_breakdown(
                summary_messages, [_SUMMARY_TOOL], response.usage.input_tokens, summary_sources
            ),
            context_contents=context_contents(summary_messages, [_SUMMARY_TOOL]),
        )
        output = response.message.tool_calls
        if len(output) != 1 or output[0].name != _SUMMARY_TOOL.name:
            return messages, response
        try:
            summaries = ToolHistorySummary.model_validate(output[0].arguments).summaries
        except ValidationError:
            return messages, response
        if summaries.keys() != history.keys():
            return messages, response

        compacted = list(messages)
        for index in selected:
            summary = redact_secret_values(summaries[str(index)].strip())
            content = f"{PREVIOUS_RESULT_PREFIX}] " + wrap_untrusted(summary, label="tool_summary")
            if summary and len(content) < len(messages[index].content):
                compacted[index] = replace(messages[index], content=content)

        latest = positions[-1]
        if compacted[latest] != messages[latest]:
            preserved = list(compacted)
            preserved[latest] = messages[latest]
            preserved_tokens = estimate_tokens(preserved, specs)
            if (self.compact_at_tokens is None or preserved_tokens < self.compact_at_tokens) and (
                self.max_input_tokens is None or preserved_tokens <= self.max_input_tokens
            ):
                attempted.discard(latest)
                return preserved, response
        return compacted, response

    def _invoke_and_trace_tool(self, name: str, arguments: object) -> ToolResult:
        started = time.perf_counter()
        result = self.tools.execute(name, arguments)
        if self.observe_tool_result is not None:
            self.observe_tool_result(name, arguments, result)
        self.tracer.event(
            "tool.call",
            name=name,
            arguments=arguments,
            ok=result.ok,
            truncated=result.truncated,
            duration_ms=round((time.perf_counter() - started) * 1000, 2),
            result=result.content,
        )
        if result.ok:
            for finding in scan(result.content):
                self.tracer.event(
                    "injection.suspected",
                    source="tool_output",
                    tool=name,
                    rule=finding.rule,
                    snippet=finding.snippet,
                )
        return result

    def _execute_tool(
        self,
        name: str,
        arguments: object,
        repair_credit: int,
        *,
        step: int = 0,
        checkpoint_context: dict[str, object] | None = None,
    ) -> ToolResult:
        if self.approval_gate is not None:
            captured: list[ToolResult] = []

            def _exec(
                tool_name: str, tool_args: object, _checkpoint: ApprovalCheckpoint
            ) -> dict[str, object]:
                tr = self._invoke_and_trace_tool(tool_name, tool_args)
                captured.append(tr)
                return {"ok": tr.ok, "content": tr.content, "truncated": tr.truncated}

            approval = self.approval_gate.evaluate_action(
                self.run_id,
                step,
                name,
                arguments,
                context=checkpoint_context,
                extra_calls=repair_credit,
                executor=_exec,
            )
            if approval.effect == PolicyEffect.ALLOW:
                return captured[0]
            if approval.effect == PolicyEffect.ASK and approval.request is not None:
                self.tracer.event(
                    "guard.ask",
                    tool=name,
                    arguments=arguments,
                    request_id=approval.request.request_id,
                    rule_id=approval.request.rule_id,
                    reason=approval.request.reason,
                )
                raise ApprovalRequiredError(approval.request, approval.checkpoint)
            reason = (
                approval.request.reason
                if approval.request is not None
                else "Action previously rejected in this run"
            )
            self.tracer.event("guard.block", tool=name, arguments=arguments, reason=reason)
            return ToolResult.error(
                self.prompts["denied_tool"].format(reason=reason, tool=self.output_tool_name)
            )

        decision = self.policy.check(name, arguments, extra_calls=repair_credit)
        if not decision.allowed:
            self.tracer.event("guard.block", tool=name, arguments=arguments, reason=decision.reason)
            return ToolResult.error(
                self.prompts["denied_tool"].format(
                    reason=decision.reason, tool=self.output_tool_name
                )
            )
        return self._invoke_and_trace_tool(name, arguments)


def _serialize_calls(calls: list[ToolCall]) -> list[dict[str, object]]:
    return [{"id": c.id, "name": c.name, "arguments": c.arguments} for c in calls]


def _deserialize_calls(raw: list[dict[str, object]]) -> list[ToolCall]:
    return [
        ToolCall(id=str(item["id"]), name=str(item["name"]), arguments=dict(item["arguments"]))
        for item in raw
    ]


def _serialize_messages(messages: list[Message]) -> list[dict[str, object]]:
    out: list[dict[str, object]] = []
    for msg in messages:
        entry: dict[str, object] = {
            "role": msg.role,
            "content": msg.content,
            "tool_calls": _serialize_calls(msg.tool_calls),
            "tool_call_id": msg.tool_call_id,
        }
        if msg.reasoning_details is not None:
            entry["reasoning_details"] = msg.reasoning_details
        out.append(entry)
    return out


def _deserialize_messages(raw: list[dict[str, object]]) -> list[Message]:
    return [
        Message(
            role=str(item["role"]),
            content=str(item.get("content", "")),
            tool_calls=_deserialize_calls(item.get("tool_calls", [])),
            tool_call_id=item.get("tool_call_id"),
            reasoning_details=item.get("reasoning_details"),
        )
        for item in raw
    ]


def _format_errors(exc: ValidationError) -> str:
    return "\n".join(
        f"- {'.'.join(str(p) for p in e['loc']) or '(root)'}: {validation_message(e)}"
        for e in exc.errors()
    )


def compact_tool_results(messages: list[Message], *, keep_latest: int = 3) -> list[Message]:
    """Shorten older tool results while preserving their matching call IDs."""
    positions = [i for i, m in enumerate(messages) if m.role == "tool"]
    calls = {c.id: c for m in messages for c in m.tool_calls}
    result = list(messages)
    for index in positions[: max(0, len(positions) - keep_latest)]:
        message = messages[index]
        if message.content.startswith(PREVIOUS_RESULT_PREFIX):
            continue
        call = calls.get(message.tool_call_id)
        label = (
            f"{call.name} {json.dumps(call.arguments, ensure_ascii=False)[:160]}"
            if call
            else "bài nộp"
        )
        lines = message.content.splitlines()
        important = [
            line.strip()
            for line in lines
            if any(
                key in line
                for key in (
                    "def ",
                    "class ",
                    "assert ",
                    "FAILED",
                    "ERROR",
                    "PASSED",
                    "THẤT BẠI",
                    "ĐẠT",
                    "LỖI",
                    "chưa hợp lệ",
                )
            )
        ]
        summary = " | ".join([*(lines[:1]), *important])[:600]
        content = f"{PREVIOUS_RESULT_PREFIX} {label}] {summary}"
        if len(content) < len(message.content):
            result[index] = replace(message, content=content)
    return result
