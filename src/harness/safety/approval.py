"""UC-05 pause/review/resume orchestration, independent of workflow and UI layers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from harness.schemas.approval import (
    ApprovalCheckpoint,
    ApprovalDecisionType,
    ApprovalRequest,
    ApprovalStatus,
    PolicyEffect,
)

from .policy import ToolPolicy, compute_action_fingerprint

if TYPE_CHECKING:
    from harness.state.approval_store import ApprovalStore
    from harness.tracing import Tracer


@dataclass
class ApprovalResult:
    effect: PolicyEffect
    request: ApprovalRequest | None = None
    execution_result: Any = None
    checkpoint: ApprovalCheckpoint | None = None
    already_executed: bool = False


class ApprovalGate:
    def __init__(self, policy: ToolPolicy, store: ApprovalStore, tracer: Tracer | None = None):
        self.policy = policy
        self.store = store
        self.tracer = tracer

    def _trace(self, request: ApprovalRequest) -> None:
        if self.tracer is not None:
            entries = self.store.get_audit_logs(request_id=request.request_id)
            start = sum(
                event.get("request_id") == request.request_id
                and event["kind"].startswith("approval.")
                and "timestamp" in event
                for event in self.tracer.events
            )
            for entry in entries[start:]:
                self.tracer.event("approval." + entry.action, **entry.model_dump(mode="json"))

    def _fingerprint(self, name, arguments):
        return compute_action_fingerprint(name, arguments, self.policy.workspace_root)

    def evaluate_action(
        self,
        run_id: str,
        step: str | int,
        tool_name: str,
        arguments: Any,
        *,
        context: Any = None,
        extra_calls: int = 0,
        executor=None,
    ) -> ApprovalResult:
        fingerprint = self._fingerprint(tool_name, arguments)
        rejected = self.store.is_rejected_fingerprint(run_id, fingerprint)
        if rejected:
            from harness.schemas.approval import AuditLogEntry

            previous = next(
                r
                for r in self.store.list_requests(run_id=run_id)
                if r.fingerprint == fingerprint and r.status == ApprovalStatus.REJECTED
            )
            self.store.append_audit_log(
                AuditLogEntry(
                    run_id=run_id,
                    request_id=previous.request_id,
                    action="rejected_action_blocked",
                    arguments=arguments,
                    reviewer="system",
                    effect=PolicyEffect.DENY,
                    risk_level=previous.risk_level,
                    reason="Action previously rejected in this run",
                )
            )
            self._trace(previous)
            return ApprovalResult(PolicyEffect.DENY)
        decision = self.policy.check(tool_name, arguments, extra_calls=extra_calls)
        checkpoint = ApprovalCheckpoint(
            run_id=run_id, step=step, tool_name=tool_name, arguments=arguments, context=context
        )
        if decision.effect == PolicyEffect.ALLOW:
            from .redaction import redact_data

            result = executor(tool_name, arguments, checkpoint) if executor is not None else None
            return ApprovalResult(
                PolicyEffect.ALLOW, execution_result=redact_data(result), checkpoint=checkpoint
            )
        request = self.store.create_request(
            ApprovalRequest(
                run_id=run_id,
                tool_name=tool_name,
                arguments=arguments,
                effect=decision.effect,
                risk_level=decision.risk_level,
                rule_id=decision.rule_id,
                reason=decision.reason,
                fingerprint=fingerprint,
                checkpoint=checkpoint,
                status=(
                    ApprovalStatus.PENDING
                    if decision.effect == PolicyEffect.ASK
                    else ApprovalStatus.BLOCKED
                ),
            )
        )
        self._trace(request)
        return ApprovalResult(decision.effect, request, checkpoint=checkpoint)

    def resolve_approval(
        self,
        request_id: str,
        decision: ApprovalDecisionType | str,
        reviewer: str,
        edited_arguments: Any = None,
        reason: str = "",
    ) -> ApprovalRequest:
        from harness.state.approval_store import ApprovalStateError

        decision = ApprovalDecisionType(decision)
        request = self.store.get_request(request_id)
        if request.status != ApprovalStatus.PENDING:
            raise ApprovalStateError("Only pending requests accept decisions")
        blocked = False
        fingerprint = None
        if decision == ApprovalDecisionType.EDIT_AND_APPROVE:
            if edited_arguments is None:
                raise ValueError("edited_arguments is required")
            fingerprint = self._fingerprint(request.tool_name, edited_arguments)
            checked = self.policy.preview(request.tool_name, edited_arguments)
            blocked = checked.effect == PolicyEffect.DENY
            if self.store.is_rejected_fingerprint(request.run_id, fingerprint):
                blocked = True
                reason = "Edited action was previously rejected in this run"
            elif blocked:
                reason = "Edited action blocked: " + checked.reason
        request = self.store.record_decision(
            request_id,
            decision,
            reviewer,
            edited_arguments=edited_arguments,
            reason=reason,
            blocked=blocked,
            fingerprint=fingerprint,
        )
        self._trace(request)
        return request

    def resume(self, request_id: str, executor) -> ApprovalResult:
        from harness.state.approval_store import ApprovalStateError

        request = self.store.get_request(request_id)
        if request.status == ApprovalStatus.EXECUTED:
            return ApprovalResult(
                PolicyEffect.ALLOW, request, request.execution_result, request.checkpoint, True
            )
        if request.status not in {ApprovalStatus.APPROVED, ApprovalStatus.EDITED_AND_APPROVED}:
            raise ApprovalStateError("Request is not approved")
        arguments = (
            request.edited_arguments
            if request.status == ApprovalStatus.EDITED_AND_APPROVED
            else request.arguments
        )

        # Redacted records cannot safely reconstruct original credentials. Never execute a
        # placeholder; the caller must submit a new action using non-secret references instead.
        def has_redaction(value):
            if isinstance(value, str):
                return "[REDACTED" in value
            if isinstance(value, dict):
                return any(has_redaction(k) or has_redaction(v) for k, v in value.items())
            if isinstance(value, (list, tuple)):
                return any(has_redaction(v) for v in value)
            return False

        checked = self.policy.preview(request.tool_name, arguments)
        current_fingerprint = self._fingerprint(request.tool_name, arguments)
        changed_target = current_fingerprint != request.fingerprint
        rejected = self.store.is_rejected_fingerprint(request.run_id, current_fingerprint)
        if (
            checked.effect == PolicyEffect.DENY
            or rejected
            or changed_target
            or has_redaction(arguments)
        ):
            reason = "Resume blocked: " + (
                checked.reason
                if checked.effect == PolicyEffect.DENY
                else "changed target, rejected action or redacted arguments cannot execute"
            )
            request = self.store.block_request(request_id, reason)
            self._trace(request)
            return ApprovalResult(PolicyEffect.DENY, request, checkpoint=request.checkpoint)
        try:
            request, already = self.store.claim_and_mark_executed(
                request_id, lambda saved: executor(saved.tool_name, arguments, saved.checkpoint)
            )
        finally:
            self._trace(self.store.get_request(request_id))
        return ApprovalResult(
            PolicyEffect.ALLOW, request, request.execution_result, request.checkpoint, already
        )
