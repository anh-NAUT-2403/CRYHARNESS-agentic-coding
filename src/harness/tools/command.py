"""Docker-sandboxed shell command tool governed by ToolPolicy and ApprovalGate (UC-05)."""

from __future__ import annotations

import re
import shlex
import subprocess
from collections.abc import Callable, Sequence
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from harness.prompts import load_messages
from harness.safety.path_jail import PathJail, PathViolation
from harness.safety.redaction import redact_secret_values
from harness.sandbox.runner import (
    _format_docker_mount_path,
    get_default_docker_image,
    validate_docker_image,
)

from .base import Scope, Tool, ToolResult

DEFAULT_COMMAND_ALLOWLIST: frozenset[str] = frozenset(
    {
        "git status",
        "git diff",
        "git log",
        "ruff",
        "mypy",
        "pytest",
        "python -m pytest",
        "python3 -m pytest",
    }
)

_SHELL_META = re.compile(r"[;&|<>`$\r\n]")
_PYTHON_BIN = re.compile(r"^python(?:\d+(?:\.\d+)*)?(?:\.exe)?$", re.I)
_PIP_BIN = re.compile(r"^pip(?:\d+(?:\.\d+)*)?(?:\.exe)?$", re.I)


def is_pip_command(argv: Sequence[str]) -> bool:
    """Return True only for direct pip / python -m pip invocations without shell chaining."""
    if not argv or any(_SHELL_META.search(token) for token in argv):
        return False
    head = Path(argv[0]).name.lower()
    if _PIP_BIN.fullmatch(head):
        return True
    return bool(
        _PYTHON_BIN.fullmatch(head)
        and len(argv) >= 3
        and argv[1] == "-m"
        and argv[2].lower() == "pip"
    )


def is_pip_install(argv: Sequence[str]) -> bool:
    """Return True when argv is a direct pip install command."""
    if not is_pip_command(argv):
        return False
    head = Path(argv[0]).name.lower()
    sub_idx = 1 if _PIP_BIN.fullmatch(head) else 3
    for token in argv[sub_idx:]:
        if token.startswith("-"):
            continue
        return token.lower() == "install"
    return False


def with_pip_target(argv: Sequence[str], target: str = "/workspace/.deps") -> list[str]:
    """Install approved pip packages into workspace/.deps so later containers can import them."""
    args = list(argv)
    if not is_pip_install(args):
        return args
    if any(tok in {"-t", "--target"} or tok.startswith("--target=") for tok in args):
        return args
    head = Path(args[0]).name.lower()
    sub_idx = 1 if _PIP_BIN.fullmatch(head) else 3
    for idx in range(sub_idx, len(args)):
        if args[idx].lower() == "install":
            tail: list[str] = []
            for tok in args[idx + 1 :]:
                if tok in {"-e", "--editable"}:
                    continue
                if tok.startswith("--editable="):
                    tail.append(tok.split("=", 1)[1])
                    continue
                tail.append(tok)
            return [*args[: idx + 1], "--target", target, *tail]
    return args


_TOOL_PROMPTS = load_messages("tools.yaml")


class RunCommandArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    command: str = Field(min_length=1, max_length=2000, description=_TOOL_PROMPTS["run_command_cmd"])
    cwd: str = Field(default=".", max_length=500, description=_TOOL_PROMPTS["run_command_cwd"])
    timeout_seconds: int = Field(default=60, ge=1, le=120, description=_TOOL_PROMPTS["run_command_timeout"])


class RunCommand(Tool):
    """Execute a CLI command strictly inside a Docker container mounted at the workspace."""

    name = "run_command"
    description = _TOOL_PROMPTS["run_command"]
    scope = Scope.EXEC
    input_model = RunCommandArgs

    def __init__(
        self,
        jail: PathJail,
        *,
        docker_image: str | None = None,
        max_output_chars: int = 8_000,
        runner_fn: Callable[..., subprocess.CompletedProcess[str]] | None = None,
    ) -> None:
        self.jail = jail
        self.image = validate_docker_image(docker_image) if docker_image else get_default_docker_image()
        self.max_output_chars = max_output_chars
        self._runner = runner_fn

    def build_docker_argv(self, argv: Sequence[str], rel_cwd: str) -> list[str]:
        container_cwd = "/workspace" if rel_cwd in {"", "."} else f"/workspace/{rel_cwd}"
        allow_network = is_pip_command(argv)
        container_argv = with_pip_target(argv) if allow_network else list(argv)
        return [
            "docker",
            "run",
            "--rm",
            *([] if allow_network else ["--network", "none"]),
            "-v",
            f"{_format_docker_mount_path(self.jail.root)}:/workspace",
            "-w",
            container_cwd,
            "-e",
            "PYTHONPATH=/workspace/.deps:/workspace/src:/workspace",
            # Giống bộ chạy test: không ghi __pycache__ vào workspace.
            "-e",
            "PYTHONDONTWRITEBYTECODE=1",
            self.image,
            *container_argv,
        ]

    def run(self, args: RunCommandArgs) -> ToolResult:
        if _SHELL_META.search(args.command):
            return ToolResult.error("Không cho phép chuỗi lệnh hoặc ký tự shell động.")
        try:
            argv = shlex.split(args.command, posix=True)
        except ValueError as exc:
            return ToolResult.error(f"Cú pháp lệnh không hợp lệ: {exc}")
        if not argv:
            return ToolResult.error("Lệnh rỗng.")

        try:
            target_cwd = self.jail.resolve(args.cwd)
        except PathViolation as exc:
            return ToolResult.error(str(exc))
        if not target_cwd.is_dir():
            return ToolResult.error(f"Thư mục làm việc không tồn tại: {args.cwd}")

        rel_cwd = self.jail.relative(target_cwd)
        docker_argv = self.build_docker_argv(argv, rel_cwd)
        try:
            if self._runner is not None:
                completed = self._runner(docker_argv, timeout=args.timeout_seconds)
            else:
                completed = subprocess.run(
                    docker_argv,
                    capture_output=True,
                    text=True,
                    timeout=args.timeout_seconds,
                    check=False,
                )
        except FileNotFoundError:
            return ToolResult.error(
                "Docker chưa sẵn sàng. Không chạy lệnh trực tiếp trên máy host."
            )
        except subprocess.TimeoutExpired:
            return ToolResult.error(f"Lệnh vượt quá thời gian cho phép ({args.timeout_seconds}s).")
        except OSError as exc:
            return ToolResult.error(f"Không thể khởi chạy Docker sandbox: {exc}")

        combined = "\n".join(part for part in (completed.stdout, completed.stderr) if part).strip()
        combined = redact_secret_values(combined)
        truncated = len(combined) > self.max_output_chars
        if truncated:
            combined = combined[: self.max_output_chars] + "\n...[output truncated]"
        header = f"exit_code={completed.returncode} network={'pip' if is_pip_command(argv) else 'none'}"
        body = f"{header}\n{combined}" if combined else header
        if completed.returncode != 0:
            return ToolResult.error(body)
        return ToolResult.success(body, truncated=truncated)
