"""Tests for Docker-sandboxed RunCommand tool and UC-05 approval integration."""

from __future__ import annotations

import subprocess

import pytest

from harness.safety import ApprovalGate, PathJail, ToolPolicy
from harness.schemas import IssueInput
from harness.schemas.approval import PolicyEffect
from harness.state import ApprovalStore, FeatureStore
from harness.tools import DEFAULT_COMMAND_ALLOWLIST, RunCommand, RunCommandArgs, is_pip_command
from harness.tools.command import is_pip_install, with_pip_target
from harness.tracing import Tracer
from harness.workflows import FeatureDeps, run_feature
from harness.llm import FakeLLM, reply_tools, tool_call
from test_feature_workflow import counter_patch, make_repo, passed_runner, plan_reply
from test_review_workflow import approving_reviewer


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        (["pip", "install", "requests"], True),
        (["pip3", "install", "click"], True),
        (["python", "-m", "pip", "install", "pytest"], True),
        (["python3.12", "-m", "pip", "list"], True),
        (["git", "status"], False),
        (["curl", "https://example.com"], False),
        (["rm", "-rf", "build"], False),
        (["python", "-m", "pytest"], False),
        (["pip", "install", "a", "&&", "curl", "evil"], False),
    ],
)
def test_is_pip_command_only_allows_direct_pip(argv, expected):
    assert is_pip_command(argv) is expected


def test_run_command_network_policy_and_sandbox_isolation(tmp_path):
    jail = PathJail(tmp_path)
    recorded: list[list[str]] = []

    def fake_runner(argv, *, timeout):
        recorded.append(list(argv))
        return subprocess.CompletedProcess(argv, 0, stdout="API_KEY=secret123 ok\n", stderr="")

    tool = RunCommand(jail, docker_image="python:3.12-slim", runner_fn=fake_runner)

    # Non-pip command MUST pass --network none
    res = tool.run(RunCommandArgs(command="git status"))
    assert res.ok
    assert "--network" in recorded[0] and "none" in recorded[0]
    assert "network=none" in res.content
    assert "secret123" not in res.content

    # Pip command is the ONLY command allowed to omit --network none and targets /workspace/.deps
    res_pip = tool.run(RunCommandArgs(command="python -m pip install demo"))
    assert res_pip.ok
    assert "--network" not in recorded[1]
    assert "--target" in recorded[1] and "/workspace/.deps" in recorded[1]
    assert "PYTHONPATH=/workspace/.deps:/workspace/src:/workspace" in recorded[1]
    assert "PYTHONDONTWRITEBYTECODE=1" in recorded[1]
    assert "network=pip" in res_pip.content

    # Shell chaining and path traversal are rejected before invoking Docker
    assert not tool.run(RunCommandArgs(command="pip install demo && echo hi")).ok
    assert not tool.run(RunCommandArgs(command="git status", cwd="../outside")).ok
    assert len(recorded) == 2


def test_run_command_fails_closed_when_docker_missing(tmp_path):
    jail = PathJail(tmp_path)

    def missing_docker(_argv, *, timeout):
        raise FileNotFoundError("docker")

    tool = RunCommand(jail, docker_image="python:3.12-slim", runner_fn=missing_docker)
    res = tool.run(RunCommandArgs(command="git status"))
    assert not res.ok
    assert "Docker" in res.content


def test_run_command_enforces_uc5_allowlist_approval_and_denials(tmp_path):
    policy = ToolPolicy(
        {"run_command"},
        workspace_root=tmp_path,
        command_allowlist=DEFAULT_COMMAND_ALLOWLIST,
    )
    with ApprovalStore(tmp_path / "approvals.sqlite3") as store:
        gate = ApprovalGate(policy, store)

        # Allowlisted command runs without asking
        allow = gate.evaluate_action("run-1", 1, "run_command", {"command": "git status"})
        assert allow.effect == PolicyEffect.ALLOW

        # pip install requires approval
        ask_pip = gate.evaluate_action("run-1", 2, "run_command", {"command": "pip install demo"})
        assert ask_pip.effect == PolicyEffect.ASK
        assert ask_pip.request is not None

        # Rejecting blocks retries
        gate.resolve_approval(ask_pip.request.request_id, "reject", "local-user")
        retry = gate.evaluate_action("run-1", 3, "run_command", {"command": "pip install demo"})
        assert retry.effect == PolicyEffect.DENY

        # Secrets and protected branch pushes are hard-denied
        assert (
            gate.evaluate_action("run-1", 4, "run_command", {"command": "cat .env"}).effect
            == PolicyEffect.DENY
        )
        assert (
            gate.evaluate_action(
                "run-1", 5, "run_command", {"command": "git push origin main"}
            ).effect
            == PolicyEffect.DENY
        )


def test_pip_target_injection_helpers():
    assert is_pip_install(["pip", "install", "demo"])
    assert is_pip_install(["python", "-m", "pip", "install", "demo"])
    assert not is_pip_install(["pip", "list"])
    assert with_pip_target(["pip", "install", "demo"]) == [
        "pip",
        "install",
        "--target",
        "/workspace/.deps",
        "demo",
    ]
    # Never duplicate --target when already provided
    assert with_pip_target(["pip", "install", "--target", "/tmp/x", "demo"]) == [
        "pip",
        "install",
        "--target",
        "/tmp/x",
        "demo",
    ]


def _step_with_commands(patch: str, commands: list[str]):
    return reply_tools(
        tool_call(
            "submit_feature_step",
            summary="Step with command",
            patch=patch,
            explanation="Apply patch and run command",
            test_targets=[],
            commands=commands,
        )
    )


def test_uc4_allowlisted_command_runs_without_approval(tmp_path):
    source = make_repo(tmp_path)
    recorded: list[list[str]] = []

    def fake_cmd(argv, *, timeout):
        recorded.append(list(argv))
        return subprocess.CompletedProcess(argv, 0, stdout="On branch main\n", stderr="")

    model = FakeLLM([plan_reply(1), _step_with_commands(counter_patch(0), ["git status"])])
    with FeatureStore(tmp_path / "features.sqlite3") as store:
        outcome = run_feature(
            IssueInput(title="Implement counter", body="Implement counter"),
            FeatureDeps(
                model,
                source,
                Tracer(),
                store,
                workspace_dir=tmp_path / "ws",
                memory_db_path=tmp_path / "mem.sqlite3",
                runner_fn=passed_runner,
                command_runner_fn=fake_cmd,
                review_llm=approving_reviewer(),
            ),
            task_id="uc4-allowlist-cmd",
        )
    assert outcome.status == "success", outcome
    assert len(recorded) == 1
    assert "--network" in recorded[0] and "none" in recorded[0]


def test_uc4_pip_install_requires_uc5_approval_and_persists_deps(tmp_path):
    source = make_repo(tmp_path)
    recorded: list[list[str]] = []
    ws_dir = tmp_path / "ws"

    def fake_cmd(argv, *, timeout):
        recorded.append(list(argv))
        # Simulate pip writing package files into workspace/.deps
        mount_arg = argv[argv.index("-v") + 1]
        host_ws = mount_arg.rsplit(":/workspace", 1)[0]
        deps_dir = tmp_path / "ws"
        from pathlib import Path

        p = Path(host_ws) / ".deps" / "demo_pkg"
        p.mkdir(parents=True, exist_ok=True)
        (p / "__init__.py").write_text("VALUE = 42\n", encoding="utf-8")
        return subprocess.CompletedProcess(argv, 0, stdout="Successfully installed demo_pkg\n", stderr="")

    model = FakeLLM([plan_reply(1), _step_with_commands(counter_patch(0), ["pip install demo_pkg"])])
    db = tmp_path / "features.sqlite3"
    mem = tmp_path / "mem.sqlite3"
    with FeatureStore(db) as store:
        waiting = run_feature(
            IssueInput(title="Implement counter", body="Implement counter"),
            FeatureDeps(
                model,
                source,
                Tracer(),
                store,
                workspace_dir=ws_dir,
                memory_db_path=mem,
                runner_fn=passed_runner,
                command_runner_fn=fake_cmd,
            ),
            task_id="uc4-pip-cmd",
        )
    assert waiting.status == "awaiting_approval"
    assert waiting.approval is not None
    assert waiting.approval.request.tool_name == "run_command"
    assert not recorded

    waiting.approval.resolve("approve", "local-user")
    with FeatureStore(db) as store:
        done = run_feature(
            None,
            FeatureDeps(
                FakeLLM([]),
                source,
                Tracer(),
                store,
                workspace_dir=ws_dir,
                memory_db_path=mem,
                runner_fn=passed_runner,
                command_runner_fn=fake_cmd,
                review_llm=approving_reviewer(),
            ),
            task_id="uc4-pip-cmd",
        )
    assert done.status == "success", done
    assert len(recorded) == 1
    assert "--network" not in recorded[0]
    assert "--target" in recorded[0] and "/workspace/.deps" in recorded[0]
    assert (done.workspace_path / ".deps" / "demo_pkg" / "__init__.py").is_file()
    assert ".deps/" not in done.diff


def test_uc4_failed_command_rolls_back_git_and_preserves_deps(tmp_path):
    source = make_repo(tmp_path)
    ws_dir = tmp_path / "ws"

    def failing_dirty_cmd(argv, *, timeout):
        from pathlib import Path

        mount_arg = argv[argv.index("-v") + 1]
        host_ws = Path(mount_arg.rsplit(":/workspace", 1)[0])
        # Pre-existing .deps must survive rollback; dirty edits must be rolled back
        (host_ws / ".deps").mkdir(exist_ok=True)
        (host_ws / ".deps" / "keep.py").write_text("ok = True\n", encoding="utf-8")
        (host_ws / "counter.py").write_text("CORRUPTED\n", encoding="utf-8")
        (host_ws / "junk.tmp").write_text("dirty\n", encoding="utf-8")
        return subprocess.CompletedProcess(argv, 1, stdout="", stderr="ruff failed")

    model = FakeLLM([plan_reply(1), _step_with_commands(counter_patch(0), ["ruff check ."])])
    with FeatureStore(tmp_path / "features.sqlite3") as store:
        stopped = run_feature(
            IssueInput(title="Implement counter", body="Implement counter"),
            FeatureDeps(
                model,
                source,
                Tracer(),
                store,
                workspace_dir=ws_dir,
                memory_db_path=tmp_path / "mem.sqlite3",
                runner_fn=passed_runner,
                command_runner_fn=failing_dirty_cmd,
            ),
            task_id="uc4-fail-rollback",
        )
    assert stopped.status == "stopped"
    assert (stopped.workspace_path / "counter.py").read_text(encoding="utf-8") == "count = 1\n"
    assert not (stopped.workspace_path / "junk.tmp").exists()
    assert (stopped.workspace_path / ".deps" / "keep.py").is_file()


def test_uc4_interrupted_command_rolls_back_and_resumes_cleanly(tmp_path):
    source = make_repo(tmp_path)
    ws_dir = tmp_path / "ws"
    db = tmp_path / "features.sqlite3"
    mem = tmp_path / "mem.sqlite3"
    calls = 0

    def interrupt_once(argv, *, timeout):
        nonlocal calls
        calls += 1
        from pathlib import Path

        mount_arg = argv[argv.index("-v") + 1]
        host_ws = Path(mount_arg.rsplit(":/workspace", 1)[0])
        if calls == 1:
            (host_ws / "counter.py").write_text("PARTIAL_CRASH\n", encoding="utf-8")
            raise RuntimeError("simulated crash mid-command")
        return subprocess.CompletedProcess(argv, 0, stdout="ok\n", stderr="")

    model = FakeLLM([plan_reply(1), _step_with_commands(counter_patch(0), ["git status"])])
    with FeatureStore(db) as store:
        crashed = run_feature(
            IssueInput(title="Implement counter", body="Implement counter"),
            FeatureDeps(
                model,
                source,
                Tracer(),
                store,
                workspace_dir=ws_dir,
                memory_db_path=mem,
                runner_fn=passed_runner,
                command_runner_fn=interrupt_once,
            ),
            task_id="uc4-crash-resume",
        )
    assert crashed.status == "error"
    assert (crashed.workspace_path / "counter.py").read_text(encoding="utf-8") == "count = 1\n"

    # Resume after crash: finishes cleanly without re-calling LLM
    with FeatureStore(db) as store:
        resumed = run_feature(
            None,
            FeatureDeps(
                FakeLLM([]),
                source,
                Tracer(),
                store,
                workspace_dir=ws_dir,
                memory_db_path=mem,
                runner_fn=passed_runner,
                command_runner_fn=interrupt_once,
                review_llm=approving_reviewer(),
            ),
            task_id="uc4-crash-resume",
        )
    assert resumed.status == "success", resumed
    assert calls == 2
    assert (resumed.workspace_path / "counter.py").read_text(encoding="utf-8") == "count = 1\n"


def test_prepare_step_rejects_policy_denied_command_before_approval(tmp_path):
    from harness.agents.feature_implementer import prepare_step
    from harness.schemas.feature import FeatureStepResult

    repo = make_repo(tmp_path)
    step = FeatureStepResult(
        summary="Update counter",
        patch=counter_patch(0),
        commands=['python -c "import tomllib; tomllib.load(open(\'pyproject.toml\', \'rb\'))"'],
    )
    with pytest.raises(ValueError, match="Inline interpreter code"):
        prepare_step(step, PathJail(repo))


def test_with_pip_target_strips_editable_flag():
    assert with_pip_target(["pip", "install", "-e", "."]) == [
        "pip",
        "install",
        "--target",
        "/workspace/.deps",
        ".",
    ]
    assert with_pip_target(["python", "-m", "pip", "install", "--editable=."]) == [
        "python",
        "-m",
        "pip",
        "install",
        "--target",
        "/workspace/.deps",
        ".",
    ]
