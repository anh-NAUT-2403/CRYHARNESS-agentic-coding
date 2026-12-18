from collections.abc import Callable
from pathlib import Path

from harness.rag.retriever import CodebaseRetriever
from harness.safety.path_jail import PathJail

from .base import Scope, Tool, ToolResult, ToolSpec
from .command import DEFAULT_COMMAND_ALLOWLIST, RunCommand, RunCommandArgs, is_pip_command
from .fs import ListDir, ReadFile
from .patch import ApplyPatch
from .rag_search import RagSearch, RagSearchArgs
from .registry import ToolRegistry
from .search import SearchCode
from .test_runner import RunTests


def read_only_registry(jail: PathJail, use_ripgrep: bool = True) -> ToolRegistry:
    """Registry chỉ có tool scope `read` — đủ cho Triager (UC-01)."""
    tools = [ListDir(jail), ReadFile(jail), SearchCode(jail, use_ripgrep=use_ripgrep)]
    return ToolRegistry(tools, allowed_scopes=[Scope.READ])


def qa_registry(
    jail: PathJail, retriever: CodebaseRetriever, use_ripgrep: bool = True
) -> ToolRegistry:
    """Registry chỉ đọc cho Codebase Q&A (UC-02): rag_search + search_code + read_file + list_dir."""
    tools = [
        RagSearch(retriever),
        SearchCode(jail, use_ripgrep=use_ripgrep),
        ReadFile(jail),
        ListDir(jail),
    ]
    return ToolRegistry(tools, allowed_scopes=[Scope.READ])


def coding_agent_registry(
    jail: PathJail,
    workspace_root: str | Path | None = None,
    use_ripgrep: bool = True,
    runner_fn: Callable | None = None,
    *,
    include_command: bool = False,
) -> ToolRegistry:
    """Registry đầy đủ cho Coding Agent (UC-03): đọc, tìm kiếm, sửa code và chạy test."""
    root = Path(workspace_root or jail.root)
    runner_kwargs = {"runner_fn": runner_fn} if runner_fn is not None else {}
    tools: list[Tool] = [
        ListDir(jail),
        ReadFile(jail),
        SearchCode(jail, use_ripgrep=use_ripgrep),
        ApplyPatch(jail),
        RunTests(root, **runner_kwargs),
    ]
    if include_command:
        tools.append(RunCommand(jail))
    return ToolRegistry(tools, allowed_scopes=[Scope.READ, Scope.WRITE, Scope.EXEC])


__all__ = [
    "ApplyPatch",
    "DEFAULT_COMMAND_ALLOWLIST",
    "ListDir",
    "RagSearch",
    "RagSearchArgs",
    "ReadFile",
    "RunCommand",
    "RunCommandArgs",
    "RunTests",
    "Scope",
    "SearchCode",
    "Tool",
    "ToolRegistry",
    "ToolResult",
    "ToolSpec",
    "coding_agent_registry",
    "is_pip_command",
    "qa_registry",
    "read_only_registry",
]

