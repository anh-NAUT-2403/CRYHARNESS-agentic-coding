"""Durable UC-05 requests, rejection memory and append-only audit records."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from harness.schemas.approval import (
    ApprovalDecisionType,
    ApprovalRequest,
    ApprovalStatus,
    AuditLogEntry,
    PolicyEffect,
)


class ApprovalStateError(ValueError):
    """Missing request or invalid approval transition."""


def _clean(request: ApprovalRequest) -> ApprovalRequest:
    return ApprovalRequest.model_validate_json(request.model_dump_json())


class ApprovalStore:
    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(db_path), isolation_level=None, timeout=30)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._conn.execute("PRAGMA secure_delete=ON")
        self._conn.executescript("""
            CREATE TABLE IF NOT EXISTS approval_requests (
                request_id TEXT PRIMARY KEY, run_id TEXT NOT NULL, status TEXT NOT NULL,
                payload TEXT NOT NULL);
            CREATE INDEX IF NOT EXISTS approval_run_status ON approval_requests(run_id, status);
            CREATE TABLE IF NOT EXISTS rejected_fingerprints (
                run_id TEXT NOT NULL, fingerprint TEXT NOT NULL,
                PRIMARY KEY (run_id, fingerprint));
            CREATE TABLE IF NOT EXISTS audit_logs (
                id INTEGER PRIMARY KEY, run_id TEXT NOT NULL, request_id TEXT NOT NULL,
                payload TEXT NOT NULL,
                FOREIGN KEY(request_id) REFERENCES approval_requests(request_id));
            CREATE TRIGGER IF NOT EXISTS audit_no_update BEFORE UPDATE ON audit_logs
                BEGIN SELECT RAISE(ABORT, 'audit logs are append-only'); END;
            CREATE TRIGGER IF NOT EXISTS audit_no_delete BEFORE DELETE ON audit_logs
                BEGIN SELECT RAISE(ABORT, 'audit logs are append-only'); END;
        """)

    def __enter__(self) -> ApprovalStore:
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def close(self) -> None:
        self._conn.close()

    @contextmanager
    def _transaction(self):
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            yield
            self._conn.execute("COMMIT")
        except BaseException:
            self._conn.execute("ROLLBACK")
            raise

    def get_request(self, request_id: str) -> ApprovalRequest:
        row = self._conn.execute(
            "SELECT payload FROM approval_requests WHERE request_id=?", (request_id,)
        ).fetchone()
        if row is None:
            raise ApprovalStateError("Approval request not found")
        return ApprovalRequest.model_validate_json(row["payload"])

    def list_requests(self, *, run_id=None, status=None) -> list[ApprovalRequest]:
        return [
            r
            for row in self._conn.execute("SELECT payload FROM approval_requests ORDER BY rowid")
            if (r := ApprovalRequest.model_validate_json(row["payload"]))
            and (run_id is None or r.run_id == run_id)
            and (status is None or r.status == status)
        ]

    def _save(self, request: ApprovalRequest) -> ApprovalRequest:
        request.updated_at = datetime.now(UTC)
        request = _clean(request)
        self._conn.execute(
            "UPDATE approval_requests SET status=?,payload=? WHERE request_id=?",
            (request.status, request.model_dump_json(), request.request_id),
        )
        return request

    def _audit(self, request, action, reviewer="system", decision=None, reason="") -> None:
        self.append_audit_log(
            AuditLogEntry(
                run_id=request.run_id,
                request_id=request.request_id,
                action=action,
                arguments=(
                    request.edited_arguments
                    if request.edited_arguments is not None
                    else request.arguments
                ),
                reviewer=reviewer,
                decision=decision,
                reason=reason or request.reason,
                effect=request.effect,
                risk_level=request.risk_level,
            )
        )

    def create_request(self, request: ApprovalRequest) -> ApprovalRequest:
        request = _clean(request)
        with self._transaction():
            self._conn.execute(
                "INSERT INTO approval_requests VALUES (?,?,?,?)",
                (request.request_id, request.run_id, request.status, request.model_dump_json()),
            )
            self._audit(
                request, "requested" if request.status == ApprovalStatus.PENDING else "blocked"
            )
        return request

    def is_rejected_fingerprint(self, run_id: str, fingerprint: str) -> bool:
        return (
            self._conn.execute(
                "SELECT 1 FROM rejected_fingerprints WHERE run_id=? AND fingerprint=?",
                (run_id, fingerprint),
            ).fetchone()
            is not None
        )

    def record_decision(
        self,
        request_id: str,
        decision: ApprovalDecisionType | str,
        reviewer: str,
        *,
        edited_arguments: Any = None,
        reason: str = "",
        blocked: bool = False,
        fingerprint: str | None = None,
    ) -> ApprovalRequest:
        decision = ApprovalDecisionType(decision)
        if not reviewer.strip():
            raise ValueError("reviewer is required")
        if decision == ApprovalDecisionType.EDIT_AND_APPROVE and edited_arguments is None:
            raise ValueError("edited_arguments is required")
        with self._transaction():
            request = self.get_request(request_id)
            if request.status != ApprovalStatus.PENDING:
                raise ApprovalStateError("Only pending requests accept decisions")
            request.status = {
                ApprovalDecisionType.APPROVE: ApprovalStatus.APPROVED,
                ApprovalDecisionType.REJECT: ApprovalStatus.REJECTED,
                ApprovalDecisionType.EDIT_AND_APPROVE: ApprovalStatus.EDITED_AND_APPROVED,
            }[decision]
            if decision == ApprovalDecisionType.EDIT_AND_APPROVE:
                request.edited_arguments = edited_arguments
                if fingerprint is None:
                    raise ValueError("Edited approval requires a fingerprint")
                request.fingerprint = fingerprint
                blocked = blocked or self.is_rejected_fingerprint(request.run_id, fingerprint)
            if blocked:
                request.status = ApprovalStatus.BLOCKED
                request.effect = PolicyEffect.DENY
            if decision == ApprovalDecisionType.REJECT:
                self._conn.execute(
                    "INSERT OR IGNORE INTO rejected_fingerprints VALUES (?,?)",
                    (request.run_id, request.fingerprint),
                )
            request.reason = reason
            request = self._save(request)
            self._audit(request, "decision", reviewer, decision, reason)
        return request

    def block_request(self, request_id: str, reason: str) -> ApprovalRequest:
        with self._transaction():
            request = self.get_request(request_id)
            if request.status not in {ApprovalStatus.APPROVED, ApprovalStatus.EDITED_AND_APPROVED}:
                raise ApprovalStateError("Request is not approved")
            request.status = ApprovalStatus.BLOCKED
            request.effect = PolicyEffect.DENY
            request.reason = reason
            request = self._save(request)
            self._audit(request, "blocked")
        return request

    def claim_and_mark_executed(self, request_id: str, executor) -> tuple[ApprovalRequest, bool]:
        # Commit a fail-closed claim BEFORE external side effects. A crash/exception leaves
        # BLOCKED, never replayable. Exactly-once external effects require executor idempotency.
        with self._transaction():
            request = self.get_request(request_id)
            if request.status == ApprovalStatus.EXECUTED:
                return request, True
            if request.status not in {ApprovalStatus.APPROVED, ApprovalStatus.EDITED_AND_APPROVED}:
                raise ApprovalStateError("Request is not approved or was already claimed")
            if self.is_rejected_fingerprint(request.run_id, request.fingerprint):
                raise ApprovalStateError("Action was rejected in this run")
            request.status = ApprovalStatus.BLOCKED
            request.reason = "Execution claimed; interrupted actions must not be replayed"
            request = self._save(request)
            self._audit(request, "execution_claimed")
        result = executor(request)
        return self.complete_execution(request_id, result), False

    def complete_execution(self, request_id: str, result) -> ApprovalRequest:
        """Finish a claimed execution after its side effects are confirmed."""
        with self._transaction():
            request = self.get_request(request_id)
            if request.status != ApprovalStatus.BLOCKED:
                raise ApprovalStateError("Only a claimed execution can be completed")
            if self.get_audit_logs(request_id=request_id)[-1].action != "execution_claimed":
                raise ApprovalStateError("Request is blocked without an execution claim")
            request.execution_result = result
            request.executed_at = datetime.now(UTC)
            request.status = ApprovalStatus.EXECUTED
            request.reason = "Execution completed"
            request = self._save(request)
            self._audit(request, "executed")
        return request

    def claim_continuation(self, request_id: str) -> bool:
        """Claim the post-approval tool-call continuation at most once.

        The approved tool action has its own execution claim. AgentLoop may also need to
        process sibling tool calls from the same model response after resuming. Persisting
        this second claim prevents a repeated resume from replaying those side effects.
        """
        with self._transaction():
            request = self.get_request(request_id)
            if request.continuation_claimed:
                self._audit(request, "continuation_replay_blocked")
                return False
            if request.status not in {
                ApprovalStatus.EXECUTED,
                ApprovalStatus.REJECTED,
                ApprovalStatus.BLOCKED,
            }:
                raise ApprovalStateError("Approval decision must be resolved before continuation")
            request.continuation_claimed = True
            request = self._save(request)
            self._audit(request, "continuation_claimed")
        return True

    def append_audit_log(self, entry: AuditLogEntry) -> None:
        entry = AuditLogEntry.model_validate_json(entry.model_dump_json())
        self._conn.execute(
            "INSERT INTO audit_logs(run_id,request_id,payload) VALUES (?,?,?)",
            (entry.run_id, entry.request_id, entry.model_dump_json()),
        )

    def get_audit_logs(self, *, run_id=None, request_id=None) -> list[AuditLogEntry]:
        return [
            entry
            for row in self._conn.execute("SELECT payload FROM audit_logs ORDER BY id")
            if (entry := AuditLogEntry.model_validate_json(row["payload"]))
            and (run_id is None or entry.run_id == run_id)
            and (request_id is None or entry.request_id == request_id)
        ]
