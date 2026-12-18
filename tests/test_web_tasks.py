"""Web handoffs exercised with real workflows and deterministic model replies."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from threading import Event

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from apps.web.api import routes, task_routes
from apps.web.app import create_app
from harness.llm import FakeLLM, reply_tools, tool_call
from harness.sandbox.runner import ModuleCoverage
from harness.workflows import BugfixDeps, FeatureDeps, UnitTestDeps
from test_bugfix_workflow import iteration, reproduction
from test_bugfix_workflow import report as bugfix_report
from test_feature_workflow import counter_patch, make_repo, passed_runner, plan_reply, step_reply
from test_review_workflow import approving_reviewer
from test_unit_test_generation import MODULE, NODE, TEST, read_source, report, submit
from test_web import frames


def feature_ticket(*, requested=True, missing_info=()):
    return [
        reply_tools(tool_call("read_file", path="counter.py")),
        reply_tools(tool_call(
            "submit_ticket", ticket=dict(type="feature", priority="P2", priority_reason="New API",
            summary="Implement a counter", affected_files=["counter.py"],
                             acceptance_criteria=["The counter can be incremented"],
                             implementation_requested=requested, missing_info=list(missing_info),
                             clarifying_questions=["What should the counter do?"] if missing_info else []),
        )),
    ]


@pytest.fixture(autouse=True)
def prepare(monkeypatch):
    monkeypatch.setattr(task_routes, "prepare_test_image", lambda tracer: None)
    monkeypatch.setattr("apps.web.api.routes.prepare_test_image", lambda tracer: None)
    monkeypatch.setattr(task_routes, "FeatureDeps", lambda *a, **kw: FeatureDeps(
        *a, **kw, runner_fn=passed_runner, review_llm=approving_reviewer(),
    ))


def web(trace_dir, factory):
    return TestClient(create_app(traces_dir=trace_dir, llm_factory=factory), base_url="http://localhost")


def triage(client, source):
    response = client.post("/api/chat", json={
        "project_path": str(source), "message": "Implement a counter.\nKeep the existing API.",
    })
    return frames(response)[-1][1]["run_id"]


@pytest.mark.parametrize(("requested", "missing", "allowed"), [
    (True, (), True),
    (False, (), True),
    (True, ("Expected counter behavior",), False),
])
def test_feature_handoff_requires_an_explicit_complete_request(tmp_path, requested, missing, allowed):
    source = make_repo(tmp_path)
    model = FakeLLM([*feature_ticket(requested=requested, missing_info=missing),
                     plan_reply(1), step_reply(0)])
    with web(tmp_path / "traces", lambda: model) as client:
        ticket = frames(client.post("/api/chat", json={
            "project_path": str(source), "message": "Implement a counter.",
        }))[-1][1]
        task_id = ticket["run_id"]
        assert ticket["feature_offered"] is allowed
        response = client.get(f"/api/features/{task_id}")
        assert response.status_code == 404
        result = client.post("/api/features", json={"triage_run_id": task_id})
        if allowed:
            assert frames(result)[-1][1]["status"] == "success"
        else:
            assert result.status_code == 404
            assert len(model.calls) == 2


@pytest.mark.parametrize("decision", ["approve", "reject", "edit_and_approve", "blocked_edit"])
def test_uc4_uc5_review_resumes_after_restart(tmp_path, decision):
    source = make_repo(tmp_path)
    requirements = source / "requirements.txt"
    requirements.write_bytes(b"# baseline\n")
    patch = "--- a/requirements.txt\n+++ b/requirements.txt\n@@ -1 +1 @@\n-# baseline\n+# proposed\n"
    model = FakeLLM([*feature_ticket(), plan_reply(1), step_reply(0, patch)])
    trace_dir = tmp_path / "traces"
    with web(trace_dir, lambda: model) as client:
        task_id = triage(client, source)
        output = frames(client.post("/api/features", json={"triage_run_id": task_id}))
        waiting = output[-1][1]
        assert waiting["status"] == "awaiting_approval", waiting
        assert waiting["task"]["steps"][0]["status"] == "doing"
        assert "execution" not in waiting["task"]["steps"][0]
        assert "checkpoint" not in waiting["approval"]
        workspace = Path(waiting["workspace_path"])
        assert (workspace / requirements.name).read_bytes() == b"# baseline\n"
        plan_call = model.calls[2]
        assert "Keep the existing API." in plan_call.messages[1].content
    empty = FakeLLM([])
    with web(trace_dir, lambda: empty) as client:
        url = f"/api/features/{task_id}"
        assert client.get(url).json()["approval"] == waiting["approval"]
        request = {
            "request_id": waiting["approval"]["request_id"],
            "decision": "edit_and_approve" if decision == "blocked_edit" else decision,
            "reason": "Reviewed locally",
        }
        if decision == "edit_and_approve":
            request["edited_arguments"] = {"patch": patch.replace("# proposed", "# edited")}
        elif decision == "blocked_edit":
            request["edited_arguments"] = {"patch": patch.replace("requirements.txt", ".env")}
        finished = frames(client.post(url + "/review", json=request))[-1][1]
        assert finished["audit"][-1]["run_id"]
        assert any(entry["reviewer"] == "local-user" for entry in finished["audit"])
        assert client.post(url + "/review", json=request).status_code == 409
        assert client.get(url).json() == finished

    assert finished["status"] == (
        "stopped" if decision in {"reject", "blocked_edit"} else "success"
    ), finished
    assert not empty.calls
    assert requirements.read_bytes() == b"# baseline\n"
    assert (workspace / requirements.name).read_bytes() == {
        "approve": b"# proposed\n", "edit_and_approve": b"# edited\n",
        "reject": b"# baseline\n", "blocked_edit": b"# baseline\n",
    }[decision]
    assert not (workspace / ".env").exists()


@pytest.mark.parametrize("during_plan", [True, False])
def test_uc4_stops_before_inflight_model_returns_and_can_resume(tmp_path, during_plan):
    source = make_repo(tmp_path)
    entered, release = Event(), Event()

    def inflight(_messages):
        entered.set()
        assert release.wait(15)
        return plan_reply(2) if during_plan else step_reply(1, counter_patch(1))

    script = [inflight] if during_plan else [plan_reply(2), step_reply(0), inflight]
    model = FakeLLM([*feature_ticket(), *script])
    with web(tmp_path / "traces", lambda: model) as client, ThreadPoolExecutor(1) as pool:
        task_id = triage(client, source)
        url = f"/api/features/{task_id}"
        response = pool.submit(client.post, "/api/features", json={"triage_run_id": task_id})
        try:
            assert entered.wait(10)
            assert client.get(url).json()["status"] == "running"
            assert client.post(url + "/stop").status_code == 204
            result = frames(response.result(3))[-1][1]
            assert result["status"] == "stopped", result
            assert [step["status"] for step in result["task"]["steps"]] == (
                [] if during_plan else ["done", "doing"]
            )
            workspace = Path(result["workspace_path"])
            assert (workspace / "counter.py").read_bytes() == (
                b"count = 0\n" if during_plan else b"count = 1\n"
            )
        finally:
            release.set()
    resume_script = [plan_reply(2), step_reply(0)] if during_plan else []
    resumed = FakeLLM([*resume_script, step_reply(1, counter_patch(1))])
    with web(tmp_path / "traces", lambda: resumed) as client:
        result = frames(client.post(url + "/resume"))[-1][1]
        assert result["status"] == "success", result
        assert [step["status"] for step in result["task"]["steps"]] == ["done", "done"]
        assert len(resumed.calls) == (3 if during_plan else 1)
    assert (source / "counter.py").read_bytes() == b"count = 0\n"


@pytest.mark.parametrize("workflow", ["chat", "bugfix", "unit-tests"])
def test_stop_interrupts_each_web_workflow(tmp_path, monkeypatch, workflow):
    source = make_repo(tmp_path)
    entered, release = Event(), Event()

    def pending_model(_messages):
        entered.set()
        assert release.wait(10)
        return reply_tools(tool_call("submit_ticket", reply="Late response"))

    run_id = "20261129-120000-abc123"
    ids = iter(["20261129-120000-abc124", run_id] if workflow == "bugfix" else [run_id])
    monkeypatch.setattr(routes, "new_run_id", lambda: next(ids))
    monkeypatch.setattr(task_routes, "new_run_id", lambda: run_id)
    chat = {"project_path": str(source), "message": "Sửa lỗi tính sai kết quả."}
    if workflow == "bugfix":
        monkeypatch.setattr(routes, "BugfixDeps", lambda *args, **kwargs: BugfixDeps(
            *args, **kwargs, runner_fn=lambda **_: bugfix_report(),
        ))
        triage_model = FakeLLM([
            reply_tools(tool_call("read_file", path="counter.py")),
            reply_tools(tool_call("submit_ticket", ticket={
                "type": "bug", "priority": "P2", "priority_reason": "Wrong result",
                "summary": "Wrong count", "affected_files": ["counter.py"],
                "acceptance_criteria": ["Count is correct"], "repair_requested": True,
            })),
        ])
    if workflow == "unit-tests":
        monkeypatch.setattr(task_routes, "UnitTestDeps", lambda *args, **kwargs: UnitTestDeps(
            *args, **kwargs, runner_fn=lambda **_: report(coverage=ModuleCoverage(0, 2)),
        ))
    model = FakeLLM([pending_model])
    clients = iter([triage_model, model] if workflow == "bugfix" else [model])
    with web(tmp_path / "traces", lambda: next(clients)) as client, ThreadPoolExecutor(1) as pool:
        path, payload = "/api/chat", chat
        if workflow == "bugfix":
            ticket = frames(client.post(path, json=chat))[-1][1]
            path, payload = "/api/bugfix", {"triage_run_id": ticket["run_id"], "decision": "approve"}
        elif workflow == "unit-tests":
            path, payload = "/api/unit-tests", {"project_path": str(source), "module": "counter.py"}
        pending = pool.submit(client.post, path, json=payload)
        try:
            assert entered.wait(6)
            assert client.post(f"/api/runs/{run_id}/stop").status_code == 204
            response = pending.result(3)
            assert response.headers["x-run-id"] == run_id
            assert frames(response)[-1][1]["status"] == "stopped"
            assert client.post(f"/api/runs/{run_id}/stop").status_code == 409
        finally:
            release.set()


def test_uc7_checks_generated_assertions_and_reports_coverage(tmp_path, monkeypatch):
    source = tmp_path / "selected"
    (source / "src").mkdir(parents=True)
    (source / MODULE).write_text(
        "def price(amount, eligible):\n    return amount * 9 // 10 if eligible else amount\n",
        encoding="utf-8",
    )
    # The test-owned fixture has no existing tests and no prepared answer in the project.
    sandbox_reports = iter([
        report(coverage=ModuleCoverage(0, 2)),
        report((NODE, "passed"), coverage=ModuleCoverage(2, 2)),
    ])
    calls = []

    def runner(**kwargs):
        calls.append(kwargs)
        return next(sandbox_reports)

    monkeypatch.setattr(task_routes, "UnitTestDeps", lambda *args, **kwargs: replace(
        UnitTestDeps(*args, **kwargs), runner_fn=runner,
    ))
    model = FakeLLM([read_source(), submit("def test_bad():\n    assert True\n"), read_source(), submit()])
    with web(tmp_path / "traces", lambda: model) as client:
        payload = {"project_path": str(source), "module": MODULE}
        outside = client.post("/api/unit-tests", json=payload | {"module": "../private.py"})
        assert outside.status_code == 400
        response = client.post("/api/unit-tests", json=payload)
        output = frames(response)
        result = output[-1][1]
        assert result["status"] == "success", result
        assert result["coverage"] == {
            "before": 0.0, "after": 100.0, "delta": 100.0,
            "meets_target": True, "empty_baseline": False,
        }
        assert result["quality"] == {"passed": 1, "rejected": 0}
        assert any(event.get("rejected") == 1 for kind, event in output if kind == "trace")
        assert client.get("/api/unit-tests/" + response.headers["x-run-id"]).json() == result
        assert result["module"] == MODULE and TEST in result["diff"]
        assert "assert True" not in result["diff"]
    assert len(calls) == 2
    assert not (source / TEST).exists()


def test_uc3_web_approval_continues_one_run(tmp_path, monkeypatch):
    source = tmp_path / "fresh-repo"
    (source / "tests").mkdir(parents=True)
    (source / "calc.py").write_bytes(b"def add(a, b):\n    return a - b\n")
    (source / "tests/test_calc.py").write_bytes(b"def test_add():\n    assert 2 + 1 == 3\n")
    (source / "requirements.txt").write_bytes(b"demo==1\n")
    triage_replies = [
        reply_tools(tool_call("read_file", path="calc.py")),
        reply_tools(tool_call(
            "submit_ticket", ticket=dict(type="bug", priority="P1", priority_reason="Wrong result",
            summary="Wrong add result", affected_files=["calc.py"],
            reproduction_steps=["Call add(2, 1)"], acceptance_criteria=["Returns 3"],
            repair_requested=True),
        )),
    ]
    change = dict(path="requirements.txt", old="demo==1", new="demo==2")
    model = FakeLLM([
        *triage_replies, *reproduction(), *iteration(change),
    ])
    reports = iter([bugfix_report(), bugfix_report(), bugfix_report("passed")])
    monkeypatch.setattr(routes, "BugfixDeps", lambda *args, **kwargs: BugfixDeps(
        *args, **kwargs, runner_fn=lambda **_: next(reports), review_llm=approving_reviewer(),
    ))
    with web(tmp_path / "traces", lambda: model) as client:
        ticket = frames(client.post("/api/chat", json={
            "project_path": str(source), "message": "Wrong addition.\nCalling add(2, 1) returns 1.",
        }))[-1][1]
        task_id = ticket["run_id"]
        waiting = frames(client.post("/api/bugfix", json={"triage_run_id": task_id, "decision": "approve"}))[-1][1]
        assert waiting["status"] == "awaiting_approval", waiting
        url = f"/api/bugfix/{task_id}"
        request = {"request_id": waiting["approval"]["request_id"], "decision": "approve"}
        output = frames(client.post(url + "/review", json=request))
        done = output[-1][1]
        assert done["status"] == "success", done
        assert done["run_id"] == waiting["run_id"]
        assert any(event["kind"] == "approval.decision" for kind, event in output if kind == "trace")
        calls = [event for kind, event in output if kind == "trace" and event["kind"] == "llm.call"]
        assert [event["requested_tools"] for event in calls] == [["submit_review"]]
        assert client.get(url).json()["result"] == done
        assert client.post(url + "/review", json=request).status_code == 409
    assert (source / "requirements.txt").read_bytes() == b"demo==1\n"


def test_uc4_reject_with_instruction_feeds_guidance_to_agent(tmp_path):
    source = make_repo(tmp_path)
    requirements = source / "requirements.txt"
    requirements.write_bytes(b"# baseline\n")
    risky_patch = "--- a/requirements.txt\n+++ b/requirements.txt\n@@ -1 +1 @@\n-# baseline\n+# proposed\n"
    safe_patch = counter_patch(0)
    model = FakeLLM([*feature_ticket(), plan_reply(1), step_reply(0, risky_patch), step_reply(0, safe_patch)])
    with web(tmp_path / "traces", lambda: model) as client:
        task_id = triage(client, source)
        waiting = frames(client.post("/api/features", json={"triage_run_id": task_id}))[-1][1]
        assert waiting["status"] == "awaiting_approval"
        guidance = "Không sửa requirements.txt, hãy sửa counter.py thay thế."
        resumed = frames(
            client.post(
                f"/api/features/{task_id}/review",
                json={
                    "request_id": waiting["approval"]["request_id"],
                    "decision": "reject",
                    "reason": guidance,
                    "instruction": guidance,
                },
            )
        )[-1][1]
        assert resumed["status"] == "success", resumed
        assert guidance in model.calls[-1].messages[1].content
        workspace = Path(resumed["workspace_path"])
        assert (workspace / "requirements.txt").read_bytes() == b"# baseline\n"
        assert (workspace / "counter.py").read_bytes() == b"count = 1\n"


def test_pick_unit_test_module_returns_relative_path_and_blocks_outside(tmp_path, monkeypatch):
    from apps.web.api import task_routes

    repo = make_repo(tmp_path)
    outside = tmp_path / "outside.py"
    outside.write_text("x = 1\n", encoding="utf-8")

    with web(tmp_path / "traces", lambda: FakeLLM([])) as client:
        monkeypatch.setattr(task_routes, "pick_python_file", lambda _initial: str(repo / "counter.py"))
        ok = client.post("/api/unit-tests/pick-module", json={"path": str(repo)})
        assert ok.status_code == 200
        assert ok.json() == {"module": "counter.py"}

        monkeypatch.setattr(task_routes, "pick_python_file", lambda _initial: None)
        cancelled = client.post("/api/unit-tests/pick-module", json={"path": str(repo)})
        assert cancelled.status_code == 204

        monkeypatch.setattr(task_routes, "pick_python_file", lambda _initial: str(outside))
        blocked = client.post("/api/unit-tests/pick-module", json={"path": str(repo)})
        assert blocked.status_code == 400
