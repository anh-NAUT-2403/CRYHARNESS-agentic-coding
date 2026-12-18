"""UC-05 approval records; no execution or persistence dependencies."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator


class PolicyEffect(StrEnum):
    ALLOW = "allow"
    ASK = "ask"
    DENY = "deny"


class RiskLevel(StrEnum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class ApprovalDecisionType(StrEnum):
    APPROVE = "approve"
    REJECT = "reject"
    EDIT_AND_APPROVE = "edit_and_approve"


class ApprovalStatus(StrEnum):
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"
    EDITED_AND_APPROVED = "edited_and_approved"
    EXECUTED = "executed"
    BLOCKED = "blocked"


def _utc_now() -> datetime:
    return datetime.now(UTC)


class _Record(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True, hide_input_in_errors=True)

    @field_validator("*")
    @classmethod
    def redact_text(cls, value: Any) -> Any:
        from harness.safety.redaction import redact_secret_values

        return redact_secret_values(value) if type(value) is str else value

    @field_validator(
        "arguments", "edited_arguments", "context", "execution_result", check_fields=False
    )
    @classmethod
    def redact_payload(cls, value: Any) -> Any:
        # Local import keeps schemas independent of safety module initialization.
        from harness.safety.redaction import redact_data

        return redact_data(value)

    @field_validator("created_at", "updated_at", "executed_at", "timestamp", check_fields=False)
    @classmethod
    def utc_timestamp(cls, value: datetime | None) -> datetime | None:
        if value is not None:
            if value.tzinfo is None or value.utcoffset() is None:
                raise ValueError("timestamp must include a timezone")
            return value.astimezone(UTC)
        return value


class ApprovalCheckpoint(_Record):
    run_id: str = Field(min_length=1)
    step: str | int
    tool_name: str = Field(min_length=1)
    arguments: Any = Field(default_factory=dict)
    context: Any = None


class ApprovalRequest(_Record):
    request_id: str = Field(default_factory=lambda: str(uuid4()), min_length=1)
    run_id: str = Field(min_length=1)
    status: ApprovalStatus = ApprovalStatus.PENDING
    tool_name: str = Field(min_length=1)
    arguments: Any = Field(default_factory=dict)
    edited_arguments: Any = None
    effect: PolicyEffect = PolicyEffect.ASK
    risk_level: RiskLevel = RiskLevel.MEDIUM
    rule_id: str = Field(min_length=1)
    reason: str = ""
    fingerprint: str = Field(min_length=1)
    checkpoint: ApprovalCheckpoint | None = None
    created_at: datetime = Field(default_factory=_utc_now)
    updated_at: datetime = Field(default_factory=_utc_now)
    executed_at: datetime | None = None
    execution_result: Any = None
    continuation_claimed: bool = False


class AuditLogEntry(_Record):
    timestamp: datetime = Field(default_factory=_utc_now)
    run_id: str = Field(min_length=1)
    request_id: str = Field(min_length=1)
    action: str = Field(min_length=1)
    arguments: Any = Field(default_factory=dict)
    reviewer: str | None = None
    decision: ApprovalDecisionType | None = None
    reason: str = ""
    effect: PolicyEffect
    risk_level: RiskLevel
