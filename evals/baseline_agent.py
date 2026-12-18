"""Agent cơ bản (baseline) dùng làm "bản đầu tiên" trong regression evaluation (đề mục 6.3).

Đây là phiên bản tối giản nhất có thể dựng từ harness của dự án: một vòng lặp LLM + tool duy nhất.
Nó cố ý KHÔNG có các cải tiến của bản chính:

    - không có bước tái hiện lỗi bắt buộc, không baseline toàn bộ test suite trước khi sửa
    - không có hint định vị (hints.py), không RAG, không bộ nhớ dài hạn
    - không lập kế hoạch nhiều bước, không checkpoint / resume, không compaction
    - không rollback khi sửa hỏng, không nhiều vòng sửa có giả thuyết bị loại
    - không reviewer, không guard chặn sửa test có sẵn

Các lớp an toàn cơ bản (path jail, denylist, sandbox chạy test) vẫn giữ để so sánh công bằng.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from harness.agents.loop import AgentLoop, LoopError, LoopLimits
from harness.llm import LLMClient
from harness.safety import PathJail, ToolPolicy
from harness.tools import coding_agent_registry
from harness.tracing import Tracer

SYSTEM = (
    "You are a coding agent working inside a Python repository. "
    "Use the tools to read code, edit files with apply_patch (unified diff) and run tests. "
    "When you are done, call submit_report with a short summary."
)


class BaselineReport(BaseModel):
    summary: str = Field(default="", max_length=4000)


@dataclass
class BaselineResult:
    status: str  # "finished" | "stopped"
    summary: str = ""
    steps: int = 0
    tool_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float | None = None
    duration_s: float = 0.0
    error: str = ""
    details: dict[str, Any] = field(default_factory=dict)


def run_baseline(
    task: str,
    *,
    llm: LLMClient,
    workspace: str | Path,
    tracer: Tracer,
    runner_fn=None,
    max_steps: int = 25,
) -> BaselineResult:
    """Giao ``task`` cho agent cơ bản, sửa trực tiếp trong ``workspace``."""
    root = Path(workspace).resolve()
    tools = coding_agent_registry(PathJail(root), root, use_ripgrep=False, runner_fn=runner_fn)
    loop = AgentLoop(
        llm=llm,
        tools=tools,
        policy=ToolPolicy(set(tools.names), max_tool_calls=max_steps * 4, workspace_root=root),
        output_model=BaselineReport,
        output_tool_name="submit_report",
        output_tool_description="Kết thúc tác vụ và tóm tắt những gì đã làm.",
        tracer=tracer,
        limits=LoopLimits(max_steps=max_steps),
    )
    started = time.perf_counter()
    tracer.event("baseline.start", max_steps=max_steps)
    try:
        run = loop.run(SYSTEM, task)
    except LoopError as exc:
        totals = tracer.totals()
        return BaselineResult(
            status="stopped",
            error=f"{type(exc).__name__}: {exc}"[:500],
            input_tokens=totals.input_tokens,
            output_tokens=totals.output_tokens,
            cost_usd=totals.cost_usd,
            duration_s=round(time.perf_counter() - started, 2),
        )
    return BaselineResult(
        status="finished",
        summary=run.output.summary,
        steps=run.steps,
        tool_calls=run.tool_calls,
        input_tokens=run.usage.input_tokens,
        output_tokens=run.usage.output_tokens,
        cost_usd=run.cost_usd,
        duration_s=round(time.perf_counter() - started, 2),
    )
