"""Runtime allow/ask/deny policy. Only allowed actions consume the tool budget."""

from __future__ import annotations

import ast
import hashlib
import json
import posixpath
import re
import shlex
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
from typing import Any

from harness.schemas.approval import PolicyEffect, RiskLevel

from .path_jail import ALLOW_NAME_PATTERNS, PathJail, PathViolation, is_denied_relative


@dataclass(frozen=True)
class PolicyDecision:
    allowed: bool
    reason: str = ""
    effect: PolicyEffect | None = None
    risk_level: RiskLevel = RiskLevel.LOW
    rule_id: str = ""

    def __post_init__(self) -> None:
        effect = (
            PolicyEffect(self.effect)
            if self.effect is not None
            else (PolicyEffect.ALLOW if self.allowed else PolicyEffect.DENY)
        )
        object.__setattr__(self, "effect", effect)
        object.__setattr__(self, "allowed", effect == PolicyEffect.ALLOW)
        object.__setattr__(self, "risk_level", RiskLevel(self.risk_level))

    @classmethod
    def allow(cls, reason="", *, risk_level=RiskLevel.LOW, rule_id="allow"):
        return cls(True, reason, PolicyEffect.ALLOW, risk_level, rule_id)

    @classmethod
    def ask(cls, reason="", *, risk_level=RiskLevel.HIGH, rule_id="ask"):
        return cls(False, reason, PolicyEffect.ASK, risk_level, rule_id)

    @classmethod
    def deny(cls, reason="", *, risk_level=RiskLevel.CRITICAL, rule_id="deny"):
        return cls(False, reason, PolicyEffect.DENY, risk_level, rule_id)


_COMMAND_TOOLS = {"run_command", "run_shell", "bash", "shell", "exec", "execute_command"}
_COMMAND_KEYS = {"command", "cmd", "script", "args", "argv"}
_PATH_KEYS = {
    "path",
    "paths",
    "file",
    "files",
    "filename",
    "file_path",
    "file_paths",
    "directory",
    "cwd",
    "source",
    "destination",
    "src",
    "dest",
    "old_path",
    "new_path",
    "target",
    "targets",
}
_READ_TOOLS = {"read_file", "list_dir", "search", "grep", "find", "list_files"}
_DELETE_TOOLS = {"delete_file", "rename_file", "remove_file", "move_file", "delete_directory"}
_CONFIG = re.compile(
    r"(^|/)(\.github/workflows/|pyproject\.toml$|uv\.lock$|requirements[^/]*\.txt$|"
    r"package(?:-lock)?\.json$|poetry\.lock$|yarn\.lock$|pnpm-lock\.yaml$|\.env[^/]*$|"
    r"(?:security|policy)\.[^/]+$|\.pre-commit-config\.yaml$|dockerfile(?:\.[^/]*)?$)",
    re.I,
)


def _tokens(command: str) -> list[str]:
    # Preserve Windows separators; POSIX shlex would silently erase traversal backslashes.
    lexer = shlex.shlex(command, posix=True, punctuation_chars=";&|<>")
    lexer.whitespace_split = True
    lexer.commenters = ""
    lexer.escape = ""
    return list(lexer)


def _commands(arguments: Any) -> list[str]:
    if isinstance(arguments, str):
        return [arguments]
    if isinstance(arguments, list):
        return [shlex.join(str(item) for item in arguments)]
    if isinstance(arguments, dict):
        return [
            command
            for key, value in arguments.items()
            if key in _COMMAND_KEYS
            for command in _commands(value)
        ]
    return []


def _patch_path(value: str) -> str:
    value = value.rstrip("\r\n").split("\t", 1)[0]
    if value.startswith('"'):
        value = ast.literal_eval(value)
    if not isinstance(value, str) or not value:
        raise ValueError("Invalid patch path")
    return value


def _paths(arguments: Any) -> list[str]:
    paths = []
    if isinstance(arguments, dict):
        for key, value in arguments.items():
            if key in _PATH_KEYS:
                values = value if isinstance(value, (list, tuple)) else [value]
                paths.extend(str(item) for item in values if isinstance(item, (str, Path)))
                if isinstance(value, dict):
                    paths.extend(str(item) for item in value)
                paths.extend(_paths(value))
            elif isinstance(value, (dict, list, tuple)):
                paths.extend(_paths(value))
            if key in {"patch", "diff"} and isinstance(value, str):
                for line in value.splitlines():
                    for prefix in (
                        "--- ",
                        "+++ ",
                        "rename from ",
                        "rename to ",
                        "*** Update File: ",
                        "*** Add File: ",
                        "*** Delete File: ",
                    ):
                        if line.startswith(prefix):
                            path = _patch_path(line[len(prefix) :])
                            if path != "/dev/null":
                                paths.append(re.sub(r"^[ab]/", "", path))
    elif isinstance(arguments, (list, tuple)):
        for value in arguments:
            paths.extend(_paths(value))
    return paths


def _normalize_path(value: str, root: Path | None) -> str:
    value = value.replace("\\", "/")
    path = Path(value)
    if root is not None:
        try:
            value = (
                (path if path.is_absolute() else root / path).resolve().relative_to(root).as_posix()
            )
        except (ValueError, OSError, RuntimeError):
            pass
    return posixpath.normpath(value)


def compute_action_fingerprint(
    tool_name: str, arguments: Any, workspace_root: str | Path | None = None
) -> str:
    """Canonical JSON action digest; never redact before hashing distinct secret values."""
    root = Path(workspace_root).resolve() if workspace_root is not None else None

    command_root = root
    if root is not None and tool_name in _COMMAND_TOOLS and isinstance(arguments, dict):
        command_root = (root / str(arguments.get("cwd", ".")).replace("\\", "/")).resolve()

    def normalize_command_token(token):
        if token.startswith("-"):
            return token
        if "/" in token or "\\" in token:
            return _normalize_path(token, command_root)
        if command_root is not None and (command_root / token).is_symlink():
            return _normalize_path(token, command_root)
        return token

    def normalize(value, key=""):
        if isinstance(value, dict):
            return {k: normalize(v, k) for k, v in value.items()}
        if isinstance(value, (tuple, list)):
            return [normalize(v, key) for v in value]
        if isinstance(value, Path):
            return _normalize_path(str(value), root)
        if isinstance(value, str):
            if key in _PATH_KEYS:
                return _normalize_path(value, root)
            if key in _COMMAND_KEYS or (not key and tool_name in _COMMAND_TOOLS):
                try:
                    return shlex.join(normalize_command_token(token) for token in _tokens(value))
                except ValueError:
                    return value.strip()
        return value

    if tool_name in _COMMAND_TOOLS and isinstance(arguments, dict):
        arguments = {"cwd": ".", **arguments}
    payload = json.dumps(
        [tool_name, normalize(arguments)],
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )
    return hashlib.sha256(payload.encode()).hexdigest()


class ToolPolicy:
    def __init__(
        self,
        allowed_tools: frozenset[str] | set[str],
        max_tool_calls: int = 12,
        workspace_root: str | Path | None = None,
        command_allowlist: frozenset[str] | set[str] | None = None,
        max_files_without_approval: int = 5,
    ) -> None:
        self.allowed_tools = frozenset(allowed_tools)
        self.max_tool_calls = max_tool_calls
        self.workspace_root = Path(workspace_root).resolve() if workspace_root is not None else None
        self.jail = PathJail(self.workspace_root) if self.workspace_root is not None else None
        self.command_allowlist = frozenset(command_allowlist or ())
        if max_files_without_approval < 0:
            raise ValueError("max_files_without_approval must be nonnegative")
        self.max_files_without_approval = max_files_without_approval
        self._calls = 0

    def _path_denial(self, value: str, writing: bool) -> PolicyDecision | None:
        value = value.replace("\\", "/")
        parts = value.lower().split("/")
        if ".." in parts or "\x00" in value:
            return PolicyDecision.deny("Path traversal", rule_id="workspace")
        sample_write = writing and any(part in ALLOW_NAME_PATTERNS for part in parts)
        if (
            is_denied_relative(value.lower().lstrip("~/"))
            or "/.git/config" in "/" + value.lower()
            or sample_write
        ):
            return PolicyDecision.deny("Secret access", rule_id="secret")
        if value.startswith("~"):
            return PolicyDecision.deny("Home path outside workspace", rule_id="workspace")
        if self.jail is not None:
            try:
                path = Path(value)
                if path.is_absolute():
                    value = path.relative_to(self.workspace_root).as_posix()
                elif PureWindowsPath(value).drive:
                    return PolicyDecision.deny("Foreign absolute path", rule_id="workspace")
                self.jail.resolve(value)
            except (PathViolation, ValueError, OSError, RuntimeError):
                return PolicyDecision.deny("Unsafe workspace path", rule_id="workspace")
        return None

    def check(self, name: str, arguments: Any = None, *, extra_calls: int = 0) -> PolicyDecision:
        if name not in self.allowed_tools:
            return PolicyDecision.deny(
                f"tool '{name}' không được phép với agent này", rule_id="tool_allowlist"
            )
        limit = self.max_tool_calls + extra_calls
        if self._calls >= limit:
            return PolicyDecision.deny(
                f"đã hết lượt gọi tool ({limit}); nộp kết quả ngay", rule_id="budget"
            )
        commands = _commands(arguments) if name in _COMMAND_TOOLS else []
        if name in _COMMAND_TOOLS and not commands:
            return PolicyDecision.deny("Missing command", rule_id="command_syntax")
        # ponytail: static shell syntax only; a sandbox is required for actual execution.
        if any(re.search(r"\$|`|[\r\n]", command) for command in commands):
            return PolicyDecision.deny(
                "Dynamic shell syntax is not inspectable", rule_id="command_syntax"
            )
        try:
            paths = _paths(arguments)
        except (ValueError, SyntaxError):
            return PolicyDecision.deny("Malformed patch path", rule_id="workspace")
        cwd = arguments.get("cwd", ".") if isinstance(arguments, dict) else "."
        if not isinstance(cwd, str):
            return PolicyDecision.deny("Invalid command cwd", rule_id="workspace")
        cwd_denial = self._path_denial(cwd, False)
        if commands and cwd_denial:
            return cwd_denial
        command_paths = []
        if name not in _COMMAND_TOOLS and isinstance(arguments, str):
            paths.append(arguments)
        segments = []
        try:
            for command in commands:
                current = []
                for token in _tokens(command):
                    if re.fullmatch(r"[;&|<>]+", token):
                        if current:
                            segments.append(current)
                        current = []
                    else:
                        current.append(token)
                        # Include bare filenames and option=value paths, not only slash paths.
                        operand = token.split("=", 1)[-1]
                        command_paths.append(operand)
                        if not Path(operand).is_absolute():
                            operand = posixpath.join(cwd.replace("\\", "/"), operand)
                        paths.append(operand)
                if current:
                    segments.append(current)
        except ValueError:
            return PolicyDecision.deny("Malformed command", rule_id="command_syntax")
        for tokens in segments:
            low = [token.lower() for token in tokens]
            # Inline code cannot be safely interpreted as file operands by a static policy.
            interpreters = {
                "python",
                "python3",
                "python3.11",
                "python3.12",
                "python3.13",
                "python3.14",
                "py",
                "node",
                "ruby",
                "perl",
                "php",
                "sh",
                "bash",
                "zsh",
                "cmd",
                "powershell",
                "pwsh",
            }
            interpreter_indexes = [
                i for i, token in enumerate(low) if Path(token).stem in interpreters
            ]
            if interpreter_indexes and (
                any(re.search(r"[|<]", command) for command in commands)
                or any(not low[i + 1 :] or low[i + 1 :] == ["-"] for i in interpreter_indexes)
            ):
                return PolicyDecision.deny(
                    "Interpreter stdin is not inspectable", rule_id="command_syntax"
                )
            if interpreter_indexes and any(
                token in {"-c", "-e", "-r", "-command", "-encodedcommand", "/c", "/k"}
                or token.startswith(("--eval", "--command", "-encodedcommand"))
                or (
                    token.startswith("-")
                    and not token.startswith("--")
                    and any(flag in token[1:] for flag in "cer")
                )
                for token in low
            ):
                return PolicyDecision.deny("Inline interpreter code", rule_id="command_syntax")
            if any(
                re.fullmatch(r"(?:python(?:\d+(?:\.\d+)*)?|py)(?:\.exe)?", Path(token).name)
                for token in low
            ):
                for index, token in enumerate(low):
                    module = None
                    if token.startswith("-") and not token.startswith("--") and "m" in token[1:]:
                        suffix = token[token.index("m", 1) + 1 :]
                        module = suffix or (low[index + 1] if index + 1 < len(low) else "")
                    # ponytail: only known non-inline module entry points are supported;
                    # extend after reviewing a module's argument/execution semantics.
                    if module is not None and module not in {"pytest", "pip"}:
                        return PolicyDecision.deny(
                            "Unreviewed interpreter module", rule_id="command_syntax"
                        )
            if low and low[0] in {"cd", "pushd", "popd"}:
                return PolicyDecision.deny(
                    "Shell cwd changes are not inspectable", rule_id="workspace"
                )
        writing = name not in _READ_TOOLS
        if commands and segments:
            writing = any(
                not tokens or tokens[0].lower() not in {"cat", "type", "head", "tail", "ls", "pwd"}
                for tokens in segments
            ) or any(re.search(r">", command) for command in commands)
        if any(re.search(r"[*?\[\]{}]", operand) for operand in command_paths):
            return PolicyDecision.deny(
                "Shell glob expansion is not inspectable", rule_id="workspace"
            )
        for path in paths:
            denial = self._path_denial(path, writing)
            if denial:
                return denial
        # Inspect every git occurrence, including global flags and chained/nested commands.
        for tokens in segments:
            low = [t.lower() for t in tokens]
            for i, token in enumerate(low):
                if Path(token).stem != "git" or "push" not in low[i + 1 :]:
                    continue
                tail = low[low.index("push", i + 1) + 1 :]
                if any(re.search(r"(?:^|:|/)\+?(?:main|master)$", t.lstrip("+")) for t in tail):
                    return PolicyDecision.deny("Push to protected branch", rule_id="protected_push")
                operands = []
                skip_value = False
                for argument in tail:
                    if skip_value:
                        skip_value = False
                    elif argument in {"--receive-pack", "--exec", "--repo", "-o", "--push-option"}:
                        skip_value = True
                    elif argument.startswith("-"):
                        option = argument.split("=", 1)[0]
                        if option not in {
                            "--receive-pack",
                            "--exec",
                            "--repo",
                            "--push-option",
                            "--force",
                            "-f",
                            "--force-with-lease",
                            "--force-if-includes",
                            "--dry-run",
                            "-n",
                            "--verbose",
                            "-v",
                            "--quiet",
                            "-q",
                            "--set-upstream",
                            "-u",
                            "--atomic",
                            "--porcelain",
                            "--progress",
                            "--no-verify",
                            "--signed",
                            "--no-signed",
                            "--follow-tags",
                            "--tags",
                            "--all",
                            "--mirror",
                            "--delete",
                            "-d",
                            "--",
                        }:
                            return PolicyDecision.deny(
                                "Unparsed Git push option", rule_id="protected_push"
                            )
                    else:
                        operands.append(argument)
                if (
                    len(operands) < 2
                    or "--all" in tail
                    or "--mirror" in tail
                    or any(
                        t.lstrip("+").split(":")[-1] in {"head", "@", ""}
                        or "*" in t
                        or "~" in t
                        or "^" in t
                        for t in tail
                    )
                ):
                    return PolicyDecision.deny(
                        "Push destination is ambiguous", rule_id="protected_push"
                    )
        ask = None
        if commands:
            interpreters = {
                "python",
                "python3",
                "python3.11",
                "python3.12",
                "python3.13",
                "python3.14",
                "py",
                "node",
                "ruby",
                "perl",
                "php",
                "sh",
                "bash",
                "zsh",
                "cmd",
                "powershell",
                "pwsh",
            }
            for tokens in segments:
                low = [t.lower() for t in tokens]
                joined = " ".join(low)
                if not tokens or not (
                    tokens[0] in self.command_allowlist
                    or shlex.join(tokens) in self.command_allowlist
                ):
                    ask = PolicyDecision.ask(
                        "Command outside allowlist", rule_id="command_allowlist"
                    )
                if tokens and Path(low[0]).stem in interpreters:
                    is_python = bool(
                        re.fullmatch(
                            r"(?:python(?:\d+(?:\.\d+)*)?|py)(?:\.exe)?",
                            Path(low[0]).name,
                        )
                    )
                    safe_python = False
                    if is_python:
                        raw_rest = tokens[1:]
                        rest = low[1:]
                        if raw_rest in (["--version"], ["-V"]):
                            safe_python = True
                        else:
                            for idx, tok in enumerate(rest):
                                if tok == "-m" and idx + 1 < len(rest):
                                    if rest[idx + 1] == "pytest":
                                        safe_python = True
                                    break
                                if tok.startswith("-m") and tok[2:] == "pytest":
                                    safe_python = True
                                    break
                                if not tok.startswith("-"):
                                    break
                    if not safe_python and shlex.join(tokens) not in self.command_allowlist:
                        ask = PolicyDecision.ask(
                            "Arbitrary interpreter script execution requires approval",
                            rule_id="interpreter_script",
                        )
                if re.search(
                    r"\b(?:pip(?:3)?|uv|npm|yarn|pnpm|poetry|pipenv)\b.*"
                    r"\b(?:install|add|sync|i|ci|update|upgrade)\b",
                    joined,
                ):
                    ask = PolicyDecision.ask("Dependency change", rule_id="dependency")
                if any(
                    t in {"rm", "del", "rmdir", "mv", "ren", "rename", "remove-item", "move-item"}
                    for t in low
                ):
                    ask = PolicyDecision.ask("Delete or rename", rule_id="delete_rename")
                if any(Path(t).stem == "git" for t in low) and any(
                    t in {"commit", "push"} for t in low
                ):
                    ask = PolicyDecision.ask("Git publication", rule_id="git_publish")
        patch = (
            arguments.get("patch", arguments.get("diff", "")) if isinstance(arguments, dict) else ""
        )
        decoded_deletion = isinstance(patch, str) and any(
            _patch_path(line[4:]) == "/dev/null"
            for line in patch.splitlines()
            if line.startswith("+++ ")
        )
        if (
            name in _DELETE_TOOLS
            or decoded_deletion
            or (
                isinstance(patch, str)
                and re.search(
                    r'(?m)^(?:\+\+\+\s+"?/dev/null"?(?:\s|$)|rename (?:from|to) |'
                    r"\*\*\* Delete File: )",
                    patch,
                )
            )
        ):
            ask = PolicyDecision.ask("Delete or rename", rule_id="delete_rename")
        unique_paths = {_normalize_path(p, self.workspace_root) for p in paths}
        if commands:
            # ponytail: unknown command operands count conservatively as files;
            # add command-specific parsing only when a supported command needs it.
            file_operands = []
            for tokens in segments:
                operands = tokens[1:]
                if tokens and Path(tokens[0]).stem.lower() == "sed":
                    script_seen = False
                    skip_next = False
                    targets = []
                    for operand in operands:
                        if skip_next:
                            skip_next = False
                            continue
                        if operand in {"-e", "--expression", "-f", "--file"}:
                            script_seen = True
                            skip_next = True
                        elif operand.startswith(("--expression=", "--file=", "-e", "-f")):
                            script_seen = True
                        elif operand.startswith("-"):
                            continue
                        elif not script_seen:
                            script_seen = True
                        else:
                            targets.append(operand)
                    operands = targets
                file_operands.extend(p for p in operands if not p.startswith("-"))
            unique_paths = {_normalize_path(p, self.workspace_root) for p in file_operands}
        if writing and len(unique_paths) > self.max_files_without_approval:
            ask = PolicyDecision.ask("Too many files", rule_id="file_count")
        normalized_paths = {_normalize_path(p, self.workspace_root) for p in paths}
        if commands:
            normalized_paths.update(
                _normalize_path(posixpath.join(cwd.replace("\\", "/"), p), self.workspace_root)
                for p in command_paths
                if not Path(p).is_absolute()
            )
        if self.workspace_root is not None:
            normalized_paths.update(
                (self.workspace_root / p).resolve().relative_to(self.workspace_root).as_posix()
                for p in normalized_paths.copy()
                if (self.workspace_root / p).resolve().is_relative_to(self.workspace_root)
            )
        if writing and any(_CONFIG.search(p) for p in normalized_paths):
            ask = PolicyDecision.ask("Sensitive configuration change", rule_id="configuration")
        if ask is not None:
            return ask
        self._calls += 1
        return PolicyDecision.allow()

    def preview(self, name: str, arguments: Any = None, *, extra_calls: int = 0) -> PolicyDecision:
        """Evaluate with an independent counter; approval checks never consume budget."""
        from copy import copy

        return copy(self).check(name, arguments, extra_calls=extra_calls)

    @property
    def calls_made(self) -> int:
        return self._calls
