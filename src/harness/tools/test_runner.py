"""Tool run_tests: bọc run_pytest của Long thành tool cho agent.

Đặc điểm:
1. Không nhận cờ pytest tuỳ ý (chặn -s, -k, --pdb, v.v.).
2. Chỉ nhận target là đường dẫn file test hoặc node ID cụ thể.
3. Chạy qua safe runner (cô lập mạng, timeout, dọn dẹp tiến trình).
4. Kết quả trả về cho agent được rút gọn (summary pass/fail, trích xuất lỗi quan trọng,
   cắt ngắn để tránh làm tràn context window).
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import ClassVar

from pydantic import BaseModel, ConfigDict, Field

from harness.prompts import load_messages
from harness.sandbox.runner import TestReport, run_pytest
from harness.tools.base import Scope, Tool, ToolResult

MAX_SUMMARY_CHARS: int = 4000
_PROMPTS = load_messages("tools.yaml")


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


MAX_TEST_TARGETS = 10


class RunTestsArgs(_Strict):
    target: str | None = Field(
        default=None,
        description=_PROMPTS["test_target"],
    )
    targets: list[str] | None = Field(
        default=None,
        max_length=MAX_TEST_TARGETS,
        description=_PROMPTS["test_targets"],
    )
    timeout_seconds: float = Field(
        default=120.0,
        ge=1.0,
        le=120.0,
        description=_PROMPTS["test_timeout"],
    )


def _format_test_summary(report: TestReport) -> str:
    """Rút gọn và format kết quả kiểm thử từ TestReport."""
    lines: list[str] = []

    # 1. Dòng tổng kết số lượng
    summary = (
        f"[TỔNG KẾT] Tổng: {report.total} | Đạt: {report.passed} | "
        f"Thất bại: {report.failed} | Lỗi: {report.error} | "
        f"Bỏ qua: {report.skipped} ({report.duration:.2f} giây)"
    )
    lines.append(summary)

    # 2. Cảnh báo timeout
    if report.timed_out:
        lines.append(f"\n[CẢNH BÁO TIMEOUT] Bộ kiểm thử bị timeout sau {report.duration:.2f}s.")

    # 3. Thông báo lỗi runner chung (nếu có)
    if report.error_message:
        lines.append(f"\n[LỖI THỰC THI]: {report.error_message.strip()[:400]}")
    if not report.cleanup_success or report.cleanup_error:
        lines.append(f"\n[LỖI DỌN DẸP]: {(report.cleanup_error or 'Dọn dẹp thất bại')[:400]}")

    # 4. Trích xuất chi tiết các test bị failed hoặc error
    failed_tests = [t for t in report.tests if t.status in ("failed", "error")]
    if failed_tests:
        lines.append("\n[CHI TIẾT TEST THẤT BẠI]:")
        for t in failed_tests:
            msg_snippet = t.message.strip()
            if len(msg_snippet) > 800:
                # Keep both the test header and the final E-line assertion details.
                msg_snippet = (
                    msg_snippet[:300] + "\n  ... [cắt bớt] ...\n  " + msg_snippet[-500:]
                )
            status = "THẤT BẠI" if t.status == "failed" else "LỖI"
            lines.append(f"- [{status}] {t.node_id}")
            if msg_snippet:
                lines.append(f"  {msg_snippet}")

    full_text = "\n".join(lines)
    if len(full_text) > MAX_SUMMARY_CHARS:
        cut_msg = f"\n... [đã rút gọn {len(full_text)} ký tự còn {MAX_SUMMARY_CHARS} ký tự]"
        full_text = full_text[:MAX_SUMMARY_CHARS] + cut_msg

    return full_text


class RunTests(Tool):
    name: ClassVar[str] = "run_tests"
    description: ClassVar[str] = _PROMPTS["run_tests"]
    scope: ClassVar[Scope] = Scope.EXEC
    input_model = RunTestsArgs

    def __init__(
        self,
        workspace_root: str | Path,
        runner_fn: Callable[..., TestReport] = run_pytest,
        *,
        coverage_module: str | None = None,
    ) -> None:
        self.workspace_root = Path(workspace_root).resolve()
        self.runner_fn = runner_fn
        self.coverage_module = coverage_module

    def run(self, args: RunTestsArgs) -> ToolResult:
        # [Vấn đề 3] Kiểm tra workspace_root tồn tại và là thư mục hợp lệ
        if not self.workspace_root.is_dir():
            return ToolResult.error(
                f"workspace_root '{self.workspace_root}' không tồn tại hoặc không phải thư mục. "
                "Hãy đảm bảo workspace đã được khởi tạo trước khi chạy tests."
            )

        requested = [*([args.target] if args.target else []), *(args.targets or [])]
        targets: list[str] | None = None
        for raw in requested:
            t = raw.strip()
            if not t:
                continue
            # Chặn ký tự đặc biệt nguy hiểm của shell
            if any(c in t for c in [";", "&", "|", ">", "<", "$", "`"]):
                return ToolResult.error(
                    f"Target '{t}' chứa ký tự không hợp lệ. Chỉ dùng đường dẫn file hoặc node id."
                )
            # Chặn cờ dòng lệnh pytest tuỳ ý
            if t.startswith("-") or " -" in t:
                return ToolResult.error(
                    f"Từ chối cờ pytest '{t}'. Không nhận cờ tuỳ ý, chỉ nhận đường dẫn target."
                )
            targets = [*(targets or []), t] if t not in (targets or []) else targets
        if targets is not None and len(targets) > MAX_TEST_TARGETS:
            return ToolResult.error(f"Tối đa {MAX_TEST_TARGETS} target mỗi lần chạy.")

        try:
            options = (
                {} if self.coverage_module is None else {"coverage_module": self.coverage_module}
            )
            report = self.runner_fn(
                root=self.workspace_root,
                targets=targets,
                timeout_seconds=args.timeout_seconds,
                raise_on_target_error=False,
                **options,
            )
        except Exception as exc:
            return ToolResult.error(f"Lỗi khi khởi chạy runner: {type(exc).__name__}: {exc}")

        summary_body = _format_test_summary(report)
        if report.is_success:
            return ToolResult.success(f"KIỂM THỬ ĐẠT\n{summary_body}")
        return ToolResult.error(
            f"KIỂM THỬ THẤT BẠI (mã thoát {report.exit_code})\n{summary_body}",
            retryable=not (
                report.exit_code == 1
                and report.failed
                and not report.timed_out
                and not report.error_message
                and report.cleanup_success
                and not report.cleanup_error
            ),
        )
