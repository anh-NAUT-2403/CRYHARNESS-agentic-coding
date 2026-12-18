"""Apply unified diffs after validating every path, hunk, test guard and budget."""

from __future__ import annotations

from pathlib import Path
from typing import ClassVar

from pydantic import BaseModel, ConfigDict, Field

from harness.safety.diff_budget import check_diff_budget
from harness.safety.path_jail import PathJail, PathViolation
from harness.safety.test_guard import validate_file_safety
from harness.safety.unified_diff import apply_hunks, parse_unified_diff
from harness.tools.base import Scope, Tool, ToolResult


class ApplyPatchArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    patch: str = Field(description="Unified diff with ---/+++ headers and @@ hunks.")
    explanation: str = Field(default="", description="Required above 3 files or 100 changed lines.")


class ApplyPatch(Tool):
    name: ClassVar[str] = "apply_patch"
    description: ClassVar[str] = (
        "Apply a unified diff inside the workspace. Tests and pytest config are protected. "
        "On a context mismatch, current code with line numbers is returned for a corrected diff."
    )
    scope: ClassVar[Scope] = Scope.WRITE
    input_model = ApplyPatchArgs

    def __init__(self, jail: PathJail, *, baseline_root: Path | None = None) -> None:
        self.jail = jail
        self.baseline_root = baseline_root.resolve() if baseline_root is not None else None

    def run(self, args: ApplyPatchArgs) -> ToolResult:
        try:
            patches = parse_unified_diff(args.patch)
        except (ValueError, SyntaxError) as exc:
            return ToolResult.error(f"apply_patch chỉ nhận unified diff hợp lệ: {exc}")

        budget = check_diff_budget(patches)
        if budget.exceeded and not args.explanation.strip():
            return ToolResult.error(
                f"Diff vượt ngân sách ({budget.reason}): {budget.flag}. "
                "Hãy cung cấp explanation để giải trình."
            )

        pending: dict[Path, str | None] = {}
        for patch in patches:
            try:
                target = self.jail.resolve(patch.path)
            except PathViolation as exc:
                return ToolResult.error(f"Đường dẫn vi phạm PathJail '{patch.path}': {exc}")
            if target in pending:
                return ToolResult.error(f"Diff chứa nhiều mục cho cùng file: {patch.path}")
            if patch.old_path is None and target.exists():
                return ToolResult.error(f"Không thể tạo mới file đã tồn tại: {patch.path}")
            if patch.old_path is not None and not target.is_file():
                return ToolResult.error(f"File nguồn không tồn tại: {patch.path}")
            try:
                before = target.read_bytes().decode("utf-8") if target.exists() else ""
            except (OSError, UnicodeError) as exc:
                return ToolResult.error(f"Không thể đọc file UTF-8 '{patch.path}': {exc}")
            try:
                after = apply_hunks(before, patch.hunks)
                if patch.new_path is None and after:
                    raise ValueError("Diff xoá file phải xoá toàn bộ nội dung")
            except ValueError as exc:
                numbered = "\n".join(
                    f"{index:4d} | {line}" for index, line in enumerate(before.splitlines(), 1)
                )
                return ToolResult.error(
                    f"Áp patch thất bại cho '{patch.path}': {exc}\n"
                    f"--- Nội dung hiện tại của '{patch.path}' (kèm số dòng) ---\n"
                    f"{numbered or '(file rỗng hoặc file mới)'}\nHãy tạo lại unified diff đúng."
                )
            after = None if patch.new_path is None else after
            rel = self.jail.relative(target)
            if self.baseline_root is not None:
                base_file = self.baseline_root / rel
                guard_before = base_file.read_bytes().decode("utf-8") if base_file.is_file() else ""
            else:
                guard_before = before
            guard = validate_file_safety(rel, guard_before, after)
            if not guard.safe:
                return ToolResult.error(guard.violation or "Vi phạm test guard")
            pending[target] = after

        # No file is changed if any path, hunk or guard above fails.
        for target, content in pending.items():
            if content is None:
                target.unlink()
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(content.encode("utf-8"))
        files = ", ".join(p.path for p in patches)
        summary = f"Áp patch thành công cho {len(pending)} file: {files}."
        if budget.flag:
            summary += f" [Cảnh báo budget: {budget.flag} - Lý do: {args.explanation}]"
        return ToolResult.success(summary)

