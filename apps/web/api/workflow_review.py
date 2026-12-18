"""Publish review details without sending model checkpoints to the browser."""

from harness.schemas.approval import ApprovalStatus
from harness.schemas.review import ReviewVerdict
from harness.state import ApprovalStore
from harness.state.approval_store import ApprovalStateError

from .schemas import CodeReviewResponse


def code_review_payload(review, *, task_review=None):
    """Serialize UC-06 code review outcome and report for bugfix/feature responses."""
    if review is None:
        if task_review is None or task_review.report is None:
            return None
        if task_review.decision_message:
            status = "awaiting_review_decision"
            escalated = True
            message = task_review.decision_message
        elif task_review.report.verdict == ReviewVerdict.APPROVE:
            status = "approved"
            escalated = False
            message = task_review.report.summary
        else:
            status = "in_review"
            escalated = False
            message = task_review.report.summary
        return CodeReviewResponse(
            status=status,
            escalated=escalated,
            message=message,
            report=task_review.report,
        ).model_dump(mode="json")
    return CodeReviewResponse(
        status=review.status,
        escalated=review.status == "awaiting_review_decision",
        message=review.message,
        report=review.report,
    ).model_dump(mode="json")


def review_payload(db_path, run_id):
    if not db_path.is_file():
        return {"approval": None, "audit": []}
    with ApprovalStore(db_path) as store:
        requests = store.list_requests(run_id=run_id)
        request = next(
            (item for item in reversed(requests) if item.status == ApprovalStatus.PENDING), None
        )
        if request is None and requests:
            request = requests[-1]
        fields = {"request_id", "status", "tool_name", "arguments", "risk_level", "reason"}
        return {
            "approval": request.model_dump(mode="json", include=fields) if request else None,
            "audit": [
                entry.model_dump(mode="json", exclude={"arguments"})
                for entry in store.get_audit_logs(run_id=run_id)
            ],
        }


def resolve_review(approval, payload):
    from fastapi import HTTPException

    if (
        approval is None
        or approval.request.request_id != payload.request_id
        or approval.request.status != ApprovalStatus.PENDING
    ):
        raise HTTPException(409, "Yêu cầu duyệt đã thay đổi. Hãy tải lại trạng thái.")
    try:
        approval.resolve(
            payload.decision,
            "local-user",
            payload.edited_arguments.model_dump() if payload.edited_arguments else None,
            payload.reason,
        )
    except ApprovalStateError as exc:
        raise HTTPException(409, "Yêu cầu này đã được xử lý.") from exc
