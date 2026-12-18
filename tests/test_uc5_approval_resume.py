"""Durable approvals: restart, edits, rejection memory, at-most-once and audit."""

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from threading import Event

import pytest

from harness.safety import ApprovalGate, ToolPolicy
from harness.schemas import ApprovalRequest
from harness.state import ApprovalStateError, ApprovalStore
from harness.tracing import Tracer, read_trace


def gate(tmp_path, store, tracer=None):
    return ApprovalGate(
        ToolPolicy(
            {"bash", "write_file", "read_file"}, workspace_root=tmp_path, command_allowlist={"echo"}
        ),
        store,
        tracer,
    )


def pending(g, command="pip install demo", run="run"):
    result = g.evaluate_action(
        run, "step-2", "bash", {"command": command}, context={"iteration": 2, "state": ["prepared"]}
    )
    assert result.effect == "ask"
    assert result.request.status == "pending"
    return result.request.request_id


def test_restart_approve_resume_idempotent(tmp_path):
    db = tmp_path / "approval.sqlite3"
    with ApprovalStore(db) as store:
        request_id = pending(gate(tmp_path, store))
        assert store._conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        assert store._conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1
        assert store._conn.execute("PRAGMA secure_delete").fetchone()[0] == 1
    calls = []
    with ApprovalStore(db) as store:
        g = gate(tmp_path, store)
        request = g.resolve_approval(
            request_id, "approve", "reviewer", reason="Reviewed dependency"
        )
        assert request.status == "approved"

        def execute(name, arguments, checkpoint):
            calls.append((name, arguments, checkpoint))
            return {"ok": True}

        first = g.resume(request_id, execute)
        assert not first.already_executed
        assert first.execution_result == {"ok": True}
        assert calls[0][:2] == ("bash", {"command": "pip install demo"})
        assert calls[0][2].context == {"iteration": 2, "state": ["prepared"]}
        assert first.request.executed_at.utcoffset().total_seconds() == 0
    with ApprovalStore(db) as store:
        second = gate(tmp_path, store).resume(request_id, execute)
        assert second.already_executed
        assert second.execution_result == first.execution_result
        assert second.checkpoint == first.checkpoint
        assert len(calls) == 1
        assert len(store.list_requests(run_id="run", status="executed")) == 1
        assert not store.list_requests(run_id="other")
        assert not store.list_requests(status="pending")


def test_agent_continuation_claim_is_durable_and_single_use(tmp_path):
    db = tmp_path / "approval.sqlite3"
    with ApprovalStore(db) as store:
        g = gate(tmp_path, store)
        request_id = pending(g)
        g.resolve_approval(request_id, "approve", "reviewer")
        g.resume(request_id, lambda *args: {"ok": True})
        assert store.claim_continuation(request_id)

    with ApprovalStore(db) as store:
        assert store.get_request(request_id).continuation_claimed
        assert not store.claim_continuation(request_id)
        actions = [entry.action for entry in store.get_audit_logs(request_id=request_id)]
        assert "continuation_claimed" in actions
        assert "continuation_replay_blocked" in actions


def test_rejected_default_cwd_cannot_be_retried_after_restart(tmp_path):
    db = tmp_path / "db"
    with ApprovalStore(db) as store:
        g = gate(tmp_path, store)
        request_id = pending(g)
        g.resolve_approval(request_id, "reject", "reviewer")
    with ApprovalStore(db) as store:
        g = gate(tmp_path, store)
        for cwd in (".", "./", str(tmp_path)):
            result = g.evaluate_action(
                "run", 1, "bash", {"command": "pip install demo", "cwd": cwd}
            )
            assert result.effect == "deny"
            assert result.request is None
        assert len(store.list_requests()) == 1
        assert g.policy.calls_made == 0


def test_rejected_symlink_alias_blocked_after_restart(tmp_path):
    (tmp_path / "src").mkdir()
    try:
        (tmp_path / "alias").symlink_to(tmp_path / "src", target_is_directory=True)
    except OSError:
        pytest.skip("OS does not permit unprivileged symlinks")
    db = tmp_path / "db"
    with ApprovalStore(db) as store:
        g = gate(tmp_path, store)
        request = g.evaluate_action(
            "run", 1, "write_file", {"path": "src/policy.py", "content": "safe"}
        ).request
        g.resolve_approval(request.request_id, "reject", "reviewer")
    with ApprovalStore(db) as store:
        result = gate(tmp_path, store).evaluate_action(
            "run", 1, "write_file", {"path": "alias/policy.py", "content": "safe"}
        )
        assert result.effect == "deny"
        assert result.request is None
        assert len(store.list_requests()) == 1


def test_rejected_shell_bare_symlink_after_restart(tmp_path):
    (tmp_path / "policy.py").write_text("old", encoding="utf-8")
    try:
        (tmp_path / "alias.py").symlink_to(tmp_path / "policy.py")
    except OSError:
        pytest.skip("OS does not permit unprivileged symlinks")
    db = tmp_path / "db"
    with ApprovalStore(db) as store:
        g = gate(tmp_path, store)
        request_id = pending(g, "sed -i s/a/b/ policy.py")
        g.resolve_approval(request_id, "reject", "reviewer")
    with ApprovalStore(db) as store:
        g = gate(tmp_path, store)
        result = g.evaluate_action("run", 1, "bash", {"command": "sed -i s/a/b/ alias.py"})
        assert result.effect == "deny"
        assert result.request is None
        assert len(store.list_requests()) == 1


@pytest.mark.parametrize("reject_destination", [False, True])
def test_resume_blocks_retargeted_symlink(tmp_path, reject_destination):
    for name in ("a", "b"):
        (tmp_path / name).mkdir()
    alias = tmp_path / "alias"
    try:
        alias.symlink_to(tmp_path / "a", target_is_directory=True)
    except OSError:
        pytest.skip("OS does not permit unprivileged symlinks")
    db = tmp_path / "db"
    with ApprovalStore(db) as store:
        g = gate(tmp_path, store)
        if reject_destination:
            rejected = g.evaluate_action(
                "run", 1, "write_file", {"path": "b/policy.py", "content": "safe"}
            ).request
            g.resolve_approval(rejected.request_id, "reject", "reviewer")
        approved = g.evaluate_action(
            "run", 1, "write_file", {"path": "alias/policy.py", "content": "safe"}
        ).request
        g.resolve_approval(approved.request_id, "approve", "reviewer")
    alias.unlink()
    alias.symlink_to(tmp_path / "b", target_is_directory=True)
    with ApprovalStore(db) as store:
        result = gate(tmp_path, store).resume(
            approved.request_id, lambda *args: pytest.fail("retargeted action must not run")
        )
        assert result.effect == "deny"
        assert result.request.status == "blocked"


def test_headers_and_placeholder_suffix_never_persist(tmp_path):
    db = tmp_path / "db"
    payload = {
        "headers": {
            "Authorization": "Bearer fictional-auth",
            "Proxy-Authorization": "Basic fictional-proxy",
            "Cookie": "session=fictional-cookie",
            "Set-Cookie": "id=fictional-setcookie",
        },
        "note": "password='[REDACTED] fictional-suffix'",
        "header_text": "Authorization: Bearer fictional-text\nCookie: id=fictional-textcookie",
    }
    with ApprovalStore(db) as store:
        tracer = Tracer.to_dir(tmp_path / "traces")
        g = gate(tmp_path, store, tracer)
        request = g.evaluate_action(
            "run", 1, "bash", {"command": "pip install demo", "metadata": payload}, context=payload
        ).request
        g.resolve_approval(
            request.request_id,
            "edit_and_approve",
            "reviewer",
            edited_arguments={"command": "echo done"},
            reason=payload["note"],
        )
        g.resume(request.request_id, lambda *args: payload)
        persisted = " ".join(
            row[0]
            for row in store._conn.execute(
                "SELECT payload FROM approval_requests UNION ALL SELECT payload FROM audit_logs"
            )
        )
        assert "fictional-" not in persisted
        assert "fictional-" not in tracer.path.read_text(encoding="utf-8")
        assert b"fictional-" not in db.read_bytes()
        wal = tmp_path / "db-wal"
        if wal.exists():
            assert b"fictional-" not in wal.read_bytes()
        saved = store.get_request(request.request_id)
        assert saved.checkpoint.context["headers"]["Authorization"] == "[REDACTED]"
        assert saved.execution_result["headers"]["Cookie"] == "[REDACTED]"


def test_escaped_quotes_and_pkcs8_absent_from_all_storage(tmp_path):
    payload = {
        "note": r'''password="[REDACTED]\"fictional-escaped-assignment"''',
        "header_note": r'''Authorization: "fake\"fictional-escaped-header"''',
        "result_note": "-----BEGIN PRIVATE KEY-----\nfictional-pkcs8\n-----END PRIVATE KEY-----",
    }
    db = tmp_path / "db"
    with ApprovalStore(db) as store:
        tracer = Tracer.to_dir(tmp_path / "traces")
        g = gate(tmp_path, store, tracer)
        request = g.evaluate_action(
            "run", 1, "bash", {"command": "pip install demo", "metadata": payload}, context=payload
        ).request
        g.resolve_approval(
            request.request_id,
            "edit_and_approve",
            "reviewer",
            edited_arguments={"command": "echo done"},
            reason=payload["note"],
        )
        g.resume(request.request_id, lambda *args: payload)
        for row in store._conn.execute(
            "SELECT payload FROM approval_requests UNION ALL SELECT payload FROM audit_logs"
        ):
            assert "fictional-" not in row[0]
        assert "fictional-" not in tracer.path.read_text(encoding="utf-8")
        for path in (db, tmp_path / "db-wal"):
            if path.exists():
                assert b"fictional-" not in path.read_bytes()
        saved = store.get_request(request.request_id)
        assert "fictional-" not in saved.checkpoint.model_dump_json()
        assert saved.execution_result["result_note"] == "[REDACTED_PRIVATE_KEY]"


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_incomplete_credentials_absent_from_storage(tmp_path, newline):
    payload = {
        "note": 'password="[REDACTED] fictional-second' + newline + "next",
        "result": "-----BEGIN PRIVATE KEY-----" + newline + "fictional-truncated-body",
    }
    db = tmp_path / "db"
    with ApprovalStore(db) as store:
        tracer = Tracer.to_dir(tmp_path / "traces")
        g = gate(tmp_path, store, tracer)
        request = g.evaluate_action(
            "run", 1, "bash", {"command": "pip install demo", "metadata": payload}, context=payload
        ).request
        g.resolve_approval(
            request.request_id,
            "edit_and_approve",
            "reviewer",
            edited_arguments={"command": "echo done"},
            reason=payload["note"],
        )
        g.resume(request.request_id, lambda *args: payload)
        for row in store._conn.execute(
            "SELECT payload FROM approval_requests UNION ALL SELECT payload FROM audit_logs"
        ):
            assert "fictional-" not in row[0]
        assert "fictional-" not in tracer.path.read_text(encoding="utf-8")
        for path in (db, tmp_path / "db-wal"):
            if path.exists():
                assert b"fictional-" not in path.read_bytes()
        saved = store.get_request(request.request_id)
        assert saved.execution_result["result"] == "[REDACTED_PRIVATE_KEY]"
        assert "fictional-" not in saved.checkpoint.model_dump_json()


@pytest.mark.parametrize("ending", ["\n", "\r\n", ""])
@pytest.mark.parametrize("quote", ['"', "'"])
def test_trailing_backslash_credentials_absent_from_storage(tmp_path, ending, quote):
    payload = {
        "note": f"password={quote}[REDACTED] fictional-tail" + "\\" + ending,
        "header": f"Authorization: {quote}fictional-header" + "\\" + ending,
    }
    db = tmp_path / "db"
    with ApprovalStore(db) as store:
        tracer = Tracer.to_dir(tmp_path / "traces")
        g = gate(tmp_path, store, tracer)
        request = g.evaluate_action(
            "run", 1, "bash", {"command": "pip install demo", "metadata": payload}, context=payload
        ).request
        g.resolve_approval(
            request.request_id,
            "edit_and_approve",
            "reviewer",
            edited_arguments={"command": "echo done"},
            reason=payload["note"],
        )
        g.resume(request.request_id, lambda *args: payload)
        for row in store._conn.execute(
            "SELECT payload FROM approval_requests UNION ALL SELECT payload FROM audit_logs"
        ):
            assert "fictional-" not in row[0]
        assert "fictional-" not in tracer.path.read_text(encoding="utf-8")
        for path in (db, tmp_path / "db-wal"):
            if path.exists():
                assert b"fictional-" not in path.read_bytes()
        saved = store.get_request(request.request_id)
        assert "fictional-" not in saved.checkpoint.model_dump_json()
        assert "fictional-" not in str(saved.execution_result)


def test_reject_pending_and_repeated_decision(tmp_path):
    with ApprovalStore(tmp_path / "db") as store:
        g = gate(tmp_path, store)
        request_id = pending(g)

        def never(*args):
            pytest.fail("Executor must not run")

        with pytest.raises(ApprovalStateError):
            g.resume(request_id, never)
        request = g.resolve_approval(request_id, "reject", "reviewer", reason="Not needed")
        assert request.status == "rejected"
        assert store.is_rejected_fingerprint("run", request.fingerprint)
        with pytest.raises(ApprovalStateError):
            g.resume(request_id, never)
        with pytest.raises(ApprovalStateError):
            g.resolve_approval(request_id, "approve", "reviewer")
        with pytest.raises(ApprovalStateError):
            store.get_request("missing")


def test_equivalent_rejection_persists_without_new_request(tmp_path):
    db = tmp_path / "db"
    with ApprovalStore(db) as store:
        g = gate(tmp_path, store)
        request = g.evaluate_action(
            "run", 1, "write_file", {"path": "src/policy.py", "content": "safe text"}
        ).request
        g.resolve_approval(request.request_id, "reject", "reviewer")
    with ApprovalStore(db) as store:
        g = gate(tmp_path, store)
        for path in (r"src\policy.py", "src/./policy.py", "./src/policy.py"):
            result = g.evaluate_action(
                "run", 1, "write_file", {"content": "safe text", "path": path}
            )
            assert result.effect == "deny"
            assert result.request is None
        assert len(store.list_requests()) == 1
        assert (
            g.evaluate_action(
                "other", 1, "write_file", {"path": "src/policy.py", "content": "safe text"}
            ).effect
            == "ask"
        )
        request_id = pending(g, "pip  install demo")
        g.resolve_approval(request_id, "reject", "reviewer")
        assert (
            g.evaluate_action("run", 1, "bash", {"command": "pip install   demo"}).effect == "deny"
        )
        assert g.policy.calls_made == 0


@pytest.mark.parametrize("edited", ["echo done", "pip install other"])
def test_edit_approve_valid_allow_or_ask(tmp_path, edited):
    with ApprovalStore(tmp_path / "db") as store:
        g = gate(tmp_path, store)
        request_id = pending(g)
        before = g.policy.calls_made
        request = g.resolve_approval(
            request_id, "edit_and_approve", "reviewer", edited_arguments={"command": edited}
        )
        assert request.status == "edited_and_approved"
        calls = []
        g.resume(request_id, lambda name, args, cp: calls.append(args))
        assert calls == [{"command": edited}]
        assert g.policy.calls_made == before


@pytest.mark.parametrize(
    "tool,args",
    [
        ("bash", {"command": "git push origin main"}),
        ("read_file", {"path": ".env"}),
        ("write_file", {"path": "../outside", "content": "data"}),
    ],
)
def test_edited_deny_is_blocked(tmp_path, tool, args):
    with ApprovalStore(tmp_path / "db") as store:
        g = gate(tmp_path, store)
        # A read action can be pending in persisted checkpoints from a stricter earlier policy.
        from harness.safety import compute_action_fingerprint

        request = store.create_request(
            ApprovalRequest(
                run_id="run",
                tool_name=tool,
                arguments={"path": "safe.txt"},
                rule_id="review",
                fingerprint=compute_action_fingerprint(tool, {"path": "safe.txt"}),
            )
        )
        result = g.resolve_approval(
            request.request_id, "edit_and_approve", "reviewer", edited_arguments=args
        )
        assert result.status == "blocked"
        assert result.effect == "deny"
        with pytest.raises(ApprovalStateError):
            g.resume(request.request_id, lambda *args: pytest.fail("must not execute"))


def test_edited_rejected_action_blocked(tmp_path):
    with ApprovalStore(tmp_path / "db") as store:
        g = gate(tmp_path, store)
        rejected = pending(g)
        g.resolve_approval(rejected, "reject", "reviewer")
        request_id = pending(g, "pip install other")
        result = g.resolve_approval(
            request_id,
            "edit_and_approve",
            "reviewer",
            edited_arguments={"command": "pip  install demo"},
        )
        assert result.status == "blocked"


def test_resume_defense_in_depth_after_policy_change(tmp_path):
    with ApprovalStore(tmp_path / "db") as store:
        g = gate(tmp_path, store)
        request_id = pending(g)
        g.resolve_approval(
            request_id, "edit_and_approve", "reviewer", edited_arguments={"command": "echo done"}
        )
        g.policy.allowed_tools = frozenset()
        result = g.resume(request_id, lambda *args: pytest.fail("must not execute"))
        assert result.effect == "deny"
        assert store.get_request(request_id).status == "blocked"


def test_missing_edit_and_reviewer_validation(tmp_path):
    with ApprovalStore(tmp_path / "db") as store:
        g = gate(tmp_path, store)
        request_id = pending(g)
        with pytest.raises(ValueError, match="edited_arguments"):
            g.resolve_approval(request_id, "edit_and_approve", "reviewer")
        with pytest.raises(ValueError, match="reviewer"):
            g.resolve_approval(request_id, "approve", " ")
        assert store.get_request(request_id).status == "pending"


def test_allow_and_deny_no_executor_for_deny(tmp_path):
    with ApprovalStore(tmp_path / "db") as store:
        tracer = Tracer.to_dir(tmp_path / "traces")
        g = gate(tmp_path, store, tracer)
        result = g.evaluate_action(
            "run", 1, "bash", {"command": "echo done"}, executor=lambda *args: {"ok": True}
        )
        assert result.effect == "allow"
        assert result.execution_result == {"ok": True}
        assert g.policy.calls_made == 1
        denied = g.evaluate_action(
            "run",
            1,
            "read_file",
            {"path": ".env"},
            executor=lambda *args: pytest.fail("must not execute"),
        )
        assert denied.effect == "deny"
        assert store.get_audit_logs()[0].effect == "deny"
        assert store.get_audit_logs()[0].reviewer == "system"
        assert read_trace(tracer.path)[0]["effect"] == "deny"


def test_audit_and_sqlite_never_persist_secrets(tmp_path):
    db = tmp_path / "db"
    # Synthetic test values, not credentials read from the environment.
    secrets = {
        "api_key": "sk-ant-fictional123456789",
        "password": "fictional-password",
        "token": "fictional-token",
        "private_key": "fictional-private-key",
    }
    with ApprovalStore(db) as store:
        tracer = Tracer.to_dir(tmp_path / "traces")
        g = gate(tmp_path, store, tracer)
        request = g.evaluate_action(
            "run",
            1,
            "bash",
            {"command": "pip install demo", "metadata": secrets},
            context={"state": secrets},
        ).request
        assert not any(value in request.model_dump_json() for value in secrets.values())
        g.resolve_approval(
            request.request_id,
            "edit_and_approve",
            "reviewer",
            edited_arguments={"command": "echo done"},
            reason="password=fictional-reason",
        )
        g.resume(request.request_id, lambda *args: {"nested": secrets})
        logs = store.get_audit_logs(run_id="run", request_id=request.request_id)
        assert [entry.action for entry in logs] == [
            "requested",
            "decision",
            "execution_claimed",
            "executed",
        ]
        for entry in logs:
            assert entry.reviewer
            assert (
                datetime.fromisoformat(entry.model_dump(mode="json")["timestamp"])
                .utcoffset()
                .total_seconds()
                == 0
            )
        assert logs[1].decision == "edit_and_approve"
        persisted = " ".join(
            row[0]
            for row in store._conn.execute(
                "SELECT payload FROM approval_requests UNION ALL SELECT payload FROM audit_logs"
            )
        )
        trace = tracer.path.read_text(encoding="utf-8")
        assert [row["action"] for row in read_trace(tracer.path)] == [
            entry.action for entry in logs
        ]
        for secret in [*secrets.values(), "fictional-reason"]:
            assert secret not in persisted
            assert secret not in trace
            assert secret.encode() not in db.read_bytes()
        assert (
            store.get_request(request.request_id).execution_result["nested"]["token"]
            == "[REDACTED]"
        )
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            store._conn.execute("DELETE FROM audit_logs")
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            store._conn.execute("UPDATE audit_logs SET run_id='other'")


def test_redacted_arguments_fail_closed_on_resume(tmp_path):
    with ApprovalStore(tmp_path / "db") as store:
        g = gate(tmp_path, store)
        result = g.evaluate_action(
            "run", 1, "bash", {"command": "pip install demo", "password": "fictional-password"}
        )
        g.resolve_approval(result.request.request_id, "approve", "reviewer")
        assert (
            g.resume(result.request.request_id, lambda *args: pytest.fail("must not run")).effect
            == "deny"
        )


def test_atomic_decision_rolls_back_on_audit_failure(tmp_path, monkeypatch):
    with ApprovalStore(tmp_path / "db") as store:
        g = gate(tmp_path, store)
        request_id = pending(g)

        def fail(*args):
            raise RuntimeError("injected audit failure")

        monkeypatch.setattr(store, "append_audit_log", fail)
        with pytest.raises(RuntimeError, match="audit failure"):
            g.resolve_approval(request_id, "reject", "reviewer")
        request = store.get_request(request_id)
        assert request.status == "pending"
        assert not store.is_rejected_fingerprint(request.run_id, request.fingerprint)


def test_failed_executor_claim_survives_restart(tmp_path):
    db = tmp_path / "db"
    with ApprovalStore(db) as store:
        g = gate(tmp_path, store)
        request_id = pending(g)
        g.resolve_approval(request_id, "approve", "reviewer")

        def fail(*args):
            raise RuntimeError("uncertain external result")

        with pytest.raises(RuntimeError):
            g.resume(request_id, fail)
    with ApprovalStore(db) as store:
        with pytest.raises(ApprovalStateError):
            gate(tmp_path, store).resume(request_id, lambda *args: pytest.fail("no replay"))


def test_completion_audit_failure_never_replays_external_side_effect(tmp_path, monkeypatch):
    db = tmp_path / "db"
    calls = []
    with ApprovalStore(db) as store:
        g = gate(tmp_path, store)
        request_id = pending(g)
        g.resolve_approval(request_id, "approve", "reviewer")
        original = store.append_audit_log

        def fail_completion(entry):
            if entry.action == "executed":
                raise RuntimeError("audit completion failed")
            original(entry)

        monkeypatch.setattr(store, "append_audit_log", fail_completion)
        with pytest.raises(RuntimeError, match="completion failed"):
            g.resume(request_id, lambda *args: calls.append(1))
        assert store.get_request(request_id).status == "blocked"
        assert not store.get_request(request_id).executed_at
    with ApprovalStore(db) as store:
        with pytest.raises(ApprovalStateError):
            gate(tmp_path, store).resume(request_id, lambda *args: calls.append(2))
    assert calls == [1]


def test_create_and_claim_roll_back_with_audit(tmp_path, monkeypatch):
    with ApprovalStore(tmp_path / "db") as store:
        g = gate(tmp_path, store)
        original = store.append_audit_log

        def fail(entry):
            raise RuntimeError("audit failed")

        monkeypatch.setattr(store, "append_audit_log", fail)
        with pytest.raises(RuntimeError):
            pending(g)
        assert store.list_requests() == []
        monkeypatch.setattr(store, "append_audit_log", original)
        request_id = pending(g)
        g.resolve_approval(request_id, "approve", "reviewer")
        monkeypatch.setattr(store, "append_audit_log", fail)
        with pytest.raises(RuntimeError):
            g.resume(request_id, lambda *args: pytest.fail("claim was not committed"))
        assert store.get_request(request_id).status == "approved"


def test_two_store_instances_do_not_execute_twice(tmp_path):
    db = tmp_path / "db"
    with ApprovalStore(db) as store:
        g = gate(tmp_path, store)
        request_id = pending(g)
        g.resolve_approval(request_id, "approve", "reviewer")
    started, release = Event(), Event()
    calls = []

    def worker():
        with ApprovalStore(db) as store:

            def execute(*args):
                calls.append(1)
                started.set()
                assert release.wait(10)
                return "done"

            return gate(tmp_path, store).resume(request_id, execute)

    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(worker)
        try:
            assert started.wait(10)
            with ApprovalStore(db) as store:
                with pytest.raises(ApprovalStateError):
                    gate(tmp_path, store).resume(request_id, lambda *args: pytest.fail("duplicate"))
        finally:
            release.set()
        assert future.result().execution_result == "done"
    assert calls == [1]
