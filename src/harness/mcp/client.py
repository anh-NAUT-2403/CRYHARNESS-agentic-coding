"""MCP client của nhóm: agent gọi tool qua server `repo-tools` thay vì gọi hàm Python trực tiếp.

`McpRepoClient` khởi động server (stdio) trong một luồng riêng có event loop riêng, nên code đồng
bộ như `AgentLoop` gọi được. `McpToolRegistry` có cùng giao diện với `ToolRegistry`
(`names`, `specs()`, `execute()`), nên agent không cần biết tool chạy ở đâu.
"""

from __future__ import annotations

import asyncio
import os
import re
import sys
import threading
from collections.abc import Iterable, Sequence
from concurrent.futures import Future
from contextlib import AsyncExitStack
from pathlib import Path
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from harness.safety.path_jail import PathJail
from harness.schemas.tooling import ToolSpec
from harness.tools.base import Tool, ToolResult
from harness.tools.registry import ToolRegistry

CONNECT_TIMEOUT_SECONDS = 30.0
CALL_TIMEOUT_SECONDS = 150.0  # > timeout chạy test tối đa của server
_ENVELOPE = re.compile(
    r"\A(?P<notice>\[Cảnh báo:[^\n]*\]\n)?"
    r"<(?P<tag>untrusted_[a-z_]+_[0-9a-f]+)>\n(?P<body>.*)\n</(?P=tag)>\Z",
    re.DOTALL,
)


class McpConnectionError(RuntimeError):
    pass


def unwrap_untrusted(text: str) -> str:
    """Bóc vỏ <untrusted_...> mà server thêm cho client ngoài.

    AgentLoop của nhóm đã tự coi kết quả tool là dữ liệu và cần đọc đúng định dạng gốc của
    read_file/search_code. Cảnh báo injection (nếu có) vẫn được giữ ở cuối.
    """
    m = _ENVELOPE.match(text)
    if not m:
        return text
    body = m.group("body")
    if m.group("notice"):
        body += "\n" + m.group("notice").strip()
    return body


class McpRepoClient:
    def __init__(
        self,
        repo_root: str | Path,
        scopes: Sequence[str] = ("read",),
        *,
        client_label: str = "nhom21-agent",
        run_id: str | None = None,
        run_dir: str | Path | None = None,
        extra_args: Sequence[str] = (),
        python: str = sys.executable,
        stderr_log: str | Path | None = None,
    ) -> None:
        self.repo_root = Path(repo_root).resolve()
        args = [
            "-m",
            "harness.mcp.server",
            "--repo",
            str(self.repo_root),
            "--scope",
            ",".join(scopes),
            "--client-label",
            client_label,
        ]
        if run_id:
            args += ["--run-id", run_id]
        if run_dir:
            args += ["--run-dir", str(run_dir)]
        args += list(extra_args)
        env = {k: v for k, v in os.environ.items()}
        env["PYTHONIOENCODING"] = "utf-8"
        self.params = StdioServerParameters(command=python, args=args, env=env)
        default_log = Path(__file__).resolve().parents[3] / "runs" / "mcp" / "server-stderr.log"
        self.stderr_log = Path(stderr_log) if stderr_log else default_log
        self.tools: list[Any] = []
        self.server_trace: str | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._session: ClientSession | None = None
        self._closed: asyncio.Event | None = None
        self._ready: Future[None] = Future()

    # ---------------------------------------------------------------- vòng đời

    def __enter__(self) -> McpRepoClient:
        self.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._thread_main, name="mcp-client", daemon=True)
        self._thread.start()
        try:
            self._ready.result(timeout=CONNECT_TIMEOUT_SECONDS)
        except Exception as exc:
            self.close()
            raise McpConnectionError(f"Không kết nối được MCP server: {exc}") from exc

    def _thread_main(self) -> None:
        loop = asyncio.new_event_loop()
        self._loop = loop
        try:
            loop.run_until_complete(self._session_main())
        except BaseException as exc:  # lỗi kết nối phải báo về luồng gọi start()
            if not self._ready.done():
                self._ready.set_exception(exc)
        finally:
            loop.close()

    async def _session_main(self) -> None:
        self._closed = asyncio.Event()
        async with AsyncExitStack() as stack:
            self.stderr_log.parent.mkdir(parents=True, exist_ok=True)
            errlog = self.stderr_log.open("a", encoding="utf-8")
            stack.callback(errlog.close)
            read, write = await stack.enter_async_context(stdio_client(self.params, errlog=errlog))
            session = await stack.enter_async_context(ClientSession(read, write))
            await session.initialize()
            listed = await session.list_tools()
            self.tools = list(listed.tools)
            self._session = session
            self._ready.set_result(None)
            await self._closed.wait()

    def close(self) -> None:
        loop, closed = self._loop, self._closed
        if loop is not None and closed is not None and not loop.is_closed():
            loop.call_soon_threadsafe(closed.set)
        if self._thread is not None:
            self._thread.join(timeout=10)
        self._thread = None
        self._session = None

    # ---------------------------------------------------------------- gọi

    def _run(self, coro: Any, timeout: float) -> Any:
        if self._loop is None or self._session is None:
            raise McpConnectionError("MCP client chưa kết nối")
        return asyncio.run_coroutine_threadsafe(coro, self._loop).result(timeout=timeout)

    def call_tool(self, name: str, arguments: dict[str, Any]) -> tuple[bool, str]:
        result = self._run(
            self._session.call_tool(name, arguments),  # type: ignore[union-attr]
            CALL_TIMEOUT_SECONDS,
        )
        text = "\n".join(getattr(block, "text", "") for block in result.content)
        return (not result.isError), text

    def list_resources(self) -> list[str]:
        listed = self._run(self._session.list_resources(), CONNECT_TIMEOUT_SECONDS)  # type: ignore[union-attr]
        return [str(r.uri) for r in listed.resources]

    def read_resource(self, uri: str) -> str:
        result = self._run(self._session.read_resource(uri), CONNECT_TIMEOUT_SECONDS)  # type: ignore[union-attr]
        return "\n".join(getattr(c, "text", "") for c in result.contents)


class _RemoteTool:
    """Đại diện cục bộ cho một tool MCP.

    AgentLoop đọc `cache`/`step` của read_file và dùng `jail` để băm file đã đọc làm bằng chứng
    (chỉ đọc cục bộ cùng repo, không thay cho lời gọi MCP).
    """

    def __init__(self, name: str, jail: PathJail) -> None:
        self.name = name
        self.jail = jail
        self.cache: dict[Any, Any] = {}
        self.step = 0


class McpToolRegistry(ToolRegistry):
    """Tool repo đi qua MCP; `local_tools` (vd. rag_search) vẫn chạy trong tiến trình."""

    def __init__(
        self,
        client: McpRepoClient,
        allowed: Iterable[str],
        *,
        local_tools: Iterable[Tool] = (),
        jail: PathJail | None = None,
    ) -> None:
        allowed_set = set(allowed)
        jail = jail or PathJail(client.repo_root)
        self.client = client
        self._remote_specs: dict[str, ToolSpec] = {}
        for tool in client.tools:
            if tool.name in allowed_set:
                self._remote_specs[tool.name] = ToolSpec(
                    tool.name, tool.description or "", dict(tool.inputSchema or {})
                )
        missing = allowed_set - set(self._remote_specs)
        if missing:
            raise McpConnectionError(f"MCP server thiếu tool: {', '.join(sorted(missing))}")
        local = list(local_tools)
        self._local = {tool.name: tool for tool in local}
        self._local_registry = ToolRegistry(local, allowed_scopes={t.scope for t in local})
        self._tools = {
            **{name: _RemoteTool(name, jail) for name in self._remote_specs},
            **self._local,
        }

    @property
    def names(self) -> list[str]:
        return sorted(self._tools)

    def specs(self) -> list[ToolSpec]:
        out = []
        for name in self.names:
            remote = self._remote_specs.get(name)
            out.append(remote if remote is not None else self._local[name].spec())
        return out

    def execute(self, name: str, raw_args: Any) -> ToolResult:
        if name in self._local:
            return self._local_registry.execute(name, raw_args)
        if name not in self._remote_specs:
            available = ", ".join(self.names)
            return ToolResult.error(f"tool không tồn tại '{name}'. Các tool được cấp: {available}")
        if not isinstance(raw_args, dict):
            return ToolResult.error("tham số tool phải là JSON object")
        try:
            ok, text = self.client.call_tool(name, raw_args)
        except Exception as exc:
            return ToolResult.error(f"gọi MCP '{name}' thất bại: {type(exc).__name__}: {exc}")
        text = unwrap_untrusted(text)
        if ok:
            return ToolResult.success(text)
        return ToolResult(False, text if text.startswith("ERROR:") else f"ERROR: {text}")


QA_REMOTE_TOOLS = ("search_code", "read_file", "list_dir")


def qa_registry_via_mcp(client: McpRepoClient, retriever: Any) -> McpToolRegistry:
    """Registry của UC-02: tool đọc repo đi qua MCP, rag_search (index cục bộ) chạy tại chỗ."""
    from harness.tools import RagSearch

    return McpToolRegistry(client, QA_REMOTE_TOOLS, local_tools=[RagSearch(retriever)])
