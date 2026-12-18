"""Approval handoff shared by the repair and feature workflows."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from harness.safety import ApprovalGate, ToolPolicy
from harness.sandbox import Workspace
from harness.schemas.approval import ApprovalDecisionType, ApprovalRequest
from harness.state import ApprovalStore
from harness.tracing import Tracer


def approval_database(workspace: Workspace) -> Path:
    return workspace.path.parent / ".harness" / f"{workspace.run_id}.approvals.sqlite3"


@dataclass(frozen=True)
class WorkflowApproval:
    request: ApprovalRequest
    db_path: Path
    workspace_path: Path
    tracer: Tracer

    def resolve(
        self,
        decision: ApprovalDecisionType | str,
        reviewer: str,
        edited_arguments: dict[str, Any] | None = None,
        reason: str = "",
    ) -> ApprovalRequest:
        """Record a review. The workflow owns applying the reviewed action on resume."""
        policy = ToolPolicy({self.request.tool_name}, workspace_root=self.workspace_path)
        with ApprovalStore(self.db_path) as store:
            return ApprovalGate(policy, store, self.tracer).resolve_approval(
                self.request.request_id, decision, reviewer, edited_arguments, reason
            )
