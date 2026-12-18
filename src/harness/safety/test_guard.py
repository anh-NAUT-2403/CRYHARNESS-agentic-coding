"""Protect existing tests and pytest configuration; allow new tests."""

from __future__ import annotations

import ast
import configparser
import re
import tomllib
from collections import Counter
from dataclasses import dataclass
from pathlib import PurePosixPath

from .unified_diff import parse_unified_diff

PROTECTED_CONFIG_FILENAMES = {"conftest.py", "pytest.ini", "tox.ini", ".pytest.ini"}
SKIP_NAMES = {"skip", "skipif", "xfail", "skipTest", "expectedFailure"}


@dataclass(frozen=True)
class TestGuardResult:
    safe: bool
    violation: str | None


def _is_test_path(path: str) -> bool:
    parts = PurePosixPath(path).parts
    name = parts[-1]
    return (
        name.startswith("test_")
        or name.endswith("_test.py")
        or (name.endswith(".py") and any(part in {"tests", "test"} for part in parts[:-1]))
    )


def _pytest_config(path: str, text: str) -> object:
    if path.endswith("pyproject.toml"):
        return tomllib.loads(text).get("tool", {}).get("pytest", {})
    config = configparser.ConfigParser(interpolation=None)
    config.read_string(text)
    return {s: dict(config[s]) for s in config.sections() if s in {"tool:pytest", "pytest"}}


def _test_functions(tree: ast.AST, prefix: str = "") -> dict[str, list[str]]:
    functions: dict[str, list[str]] = {}
    for node in ast.iter_child_nodes(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            name = f"{prefix}{node.name}"
            if isinstance(node, ast.ClassDef):
                functions.update(_test_functions(node, name + "."))
            elif node.name.startswith("test_"):
                functions.setdefault(name, []).append(ast.dump(node))
    return functions


def _skip_references(tree: ast.AST) -> Counter[str]:
    aliases: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                aliases[alias.asname or alias.name] = f"{node.module}.{alias.name}"
        elif isinstance(node, ast.Import):
            for alias in node.names:
                aliases[alias.asname or alias.name] = alias.name

    def name(node: ast.AST) -> str:
        if isinstance(node, ast.Name):
            return aliases.get(node.id, node.id)
        if isinstance(node, ast.Attribute):
            return f"{name(node.value)}.{node.attr}"
        return ""

    return Counter(
        name(node)
        for node in ast.walk(tree)
        if isinstance(node, (ast.Name, ast.Attribute)) and name(node).split(".")[-1] in SKIP_NAMES
    )


def validate_file_safety(path: str, before: str, after: str | None) -> TestGuardResult:
    """Validate the real path and complete contents, not agent-supplied diff labels."""
    reason = None
    filename = PurePosixPath(path).name
    try:
        if filename in PROTECTED_CONFIG_FILENAMES:
            reason = "Không được phép sửa file cấu hình kiểm thử hoặc conftest"
        elif filename in {"pyproject.toml", "setup.cfg"}:
            if _pytest_config(path, before) != _pytest_config(path, after or ""):
                reason = "Không được sửa cấu hình pytest"
        elif _is_test_path(path):
            if after is None:
                reason = "Không được xoá hàm test hoặc file test có sẵn"
            else:
                old_tree, new_tree = ast.parse(before), ast.parse(after)
                old_asserts = Counter(
                    ast.dump(n) for n in ast.walk(old_tree) if isinstance(n, ast.Assert)
                )
                new_asserts = Counter(
                    ast.dump(n) for n in ast.walk(new_tree) if isinstance(n, ast.Assert)
                )
                old_tests, new_tests = _test_functions(old_tree), _test_functions(new_tree)
                if _skip_references(new_tree) - _skip_references(old_tree):
                    reason = "Không được phép thêm marker hoặc lệnh skip/xfail"
                elif old_asserts - new_asserts:
                    reason = "Không được xoá hoặc sửa câu lệnh assert"
                elif any(new_tests.get(name) != body for name, body in old_tests.items()):
                    reason = "Không được xoá hàm test hoặc sửa hàm test có sẵn; hãy thêm test mới"
    except (SyntaxError, ValueError, configparser.Error) as exc:
        reason = f"Không xác minh được cấu trúc test/config: {exc}"
    return TestGuardResult(reason is None, f"Chặn patch '{path}': {reason}" if reason else None)


def validate_patch_safety(patch_text: str) -> TestGuardResult:
    """Conservative preview without repository contents; writes use validate_file_safety."""
    try:
        for patch in parse_unified_diff(patch_text):
            path = patch.path
            if PurePosixPath(path).name in PROTECTED_CONFIG_FILENAMES | {
                "pyproject.toml",
                "setup.cfg",
            }:
                return TestGuardResult(False, f"Không được phép sửa file cấu hình pytest: {path}")
            if not _is_test_path(path):
                continue
            for hunk in patch.hunks:
                for line in hunk.lines:
                    if line.startswith("-") and line[1:].strip():
                        return TestGuardResult(
                            False,
                            "Không được xoá hoặc sửa câu lệnh assert "
                            "hoặc xoá hàm test khi chưa có nội dung gốc",
                        )
                    if line.startswith("+") and re.search(
                        r"\b(skip|skipif|xfail|skipTest|expectedFailure)\b", line
                    ):
                        return TestGuardResult(
                            False, "Không được phép thêm marker hoặc lệnh skip/xfail"
                        )
    except (ValueError, SyntaxError) as exc:
        return TestGuardResult(False, f"Unified diff không hợp lệ: {exc}")
    return TestGuardResult(True, None)

