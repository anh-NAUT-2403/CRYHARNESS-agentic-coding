"""Count changed files and added/deleted lines from validated unified diffs."""

from __future__ import annotations

from dataclasses import dataclass

from .unified_diff import FilePatch, parse_unified_diff

MAX_FILES_ALLOWED = 3
MAX_LINES_ALLOWED = 100
FLAG_EXPLANATION_REQUIRED = "cần giải thích"


@dataclass(frozen=True)
class DiffBudgetResult:
    files_changed: int
    lines_changed: int
    files: list[str]
    exceeded: bool
    flag: str | None
    reason: str | None


def check_diff_budget(patch_text: str | list[FilePatch]) -> DiffBudgetResult:
    patches = parse_unified_diff(patch_text) if isinstance(patch_text, str) else patch_text
    files = sorted({patch.path for patch in patches})
    lines = sum(line[0] in "+-" for patch in patches for h in patch.hunks for line in h.lines)
    reasons = []
    if len(files) > MAX_FILES_ALLOWED:
        reasons.append(f"đổi {len(files)} file (giới hạn {MAX_FILES_ALLOWED})")
    if lines > MAX_LINES_ALLOWED:
        reasons.append(f"đổi {lines} dòng (giới hạn {MAX_LINES_ALLOWED})")
    return DiffBudgetResult(
        len(files),
        lines,
        files,
        bool(reasons),
        FLAG_EXPLANATION_REQUIRED if reasons else None,
        "; ".join(reasons) or None,
    )

