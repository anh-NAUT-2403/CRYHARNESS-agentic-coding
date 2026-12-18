"""Four UC-03 agents sharing AgentLoop; workflow retries belong to phase 4."""

from __future__ import annotations

import ast
import copy
import difflib
import json
import re
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path, PurePosixPath
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator

from harness.llm import LLMClient, LLMResponse, Message, ToolCall
from harness.llm.base import ToolArgumentsError
from harness.llm.budgets import DIAGNOSE_OUTPUT_TOKENS
from harness.llm.context import ContextSources, context_breakdown, context_contents
from harness.prompts import load_messages, read_prompt
from harness.rag.retriever import CodebaseRetriever
from harness.safety import ApprovalGate, PathJail, ToolPolicy, redact_secret_values, wrap_untrusted
from harness.safety.diff_budget import MAX_FILES_ALLOWED, MAX_LINES_ALLOWED, check_diff_budget
from harness.safety.path_jail import PathViolation
from harness.safety.unified_diff import NO_NEWLINE
from harness.sandbox.runner import TestReport, run_pytest
from harness.schemas import IssueInput, IssueTicket, Route, ToolSpec
from harness.schemas.approval import ApprovalStatus
from harness.schemas.bugfix import (
    DiagnoseResult,
    LocalizeResult,
    PatchResult,
    PlanResult,
    RepoFile,
    ReproduceResult,
)
from harness.schemas.issue import NonEmptyStr
from harness.skills import load_skill
from harness.state.approval_store import ApprovalStore
from harness.tools import (
    DEFAULT_COMMAND_ALLOWLIST,
    ApplyPatch,
    ListDir,
    RagSearch,
    ReadFile,
    RunCommand,
    RunTests,
    SearchCode,
    Tool,
    ToolRegistry,
    ToolResult,
)
from harness.tools.fs import MAX_FILE_BYTES, READ_CACHE_PREFIX
from harness.tools.patch import ApplyPatchArgs
from harness.tools.test_runner import MAX_TEST_TARGETS
from harness.tracing import Tracer

from .hints import load_agents_md, load_line_windows, repo_overview
from .loop import AgentLoop, AgentRun, ApprovalRequiredError, LoopError, LoopLimits

BugfixStage = Literal["reproduce", "localize", "plan", "patch", "diagnose"]
BugfixResult = ReproduceResult | LocalizeResult | PlanResult | PatchResult | DiagnoseResult


class BugfixStagePaused(ApprovalRequiredError):
    def __init__(
        self,
        pause: ApprovalRequiredError,
        resume: Callable[[], AgentRun[BugfixResult]],
    ) -> None:
        super().__init__(pause.request, pause.checkpoint)
        self.resume = resume

# Chuyền gậy diagnose -> patch: nạp sẵn ±FOCUS_RADIUS dòng quanh từng vị trí lỗi.
FOCUS_RADIUS = 20
FOCUS_MAX_CHARS = 8_000
# Chuyền gậy UC1 -> diagnose: dòng gợi ý do web ghép vào issue, liệt kê vùng mã UC1 đã đọc.
TRIAGE_CODE_PREFIX = "Vùng mã UC1 đã đọc:"
_TRIAGE_RANGE_RE = re.compile(r"([\w./-]+\.\w+):L(\d+)-L(\d+)")
TRIAGE_CODE_MAX_LINES = 80


EXAMPLE_TEST_LINES = 40


def _is_test_path(path: str) -> bool:
    parts = path.replace("\\", "/").split("/")
    return "tests" in parts[:-1] or "test" in parts[:-1] or parts[-1].startswith("test_")


def example_test_windows(
    issue: IssueInput | IssueTicket,
    retriever: CodebaseRetriever | None,
    tracer: Tracer,
) -> list[tuple[str, int, int]]:
    """Một test có sẵn gần nhất với issue, để bước reproduce viết test đúng phong cách repo.

    Ưu tiên vùng test mà UC1 đã đọc; nếu không có thì lấy hit test đầu tiên từ RAG.
    """
    for path, start, end in triage_code_windows(issue):
        if _is_test_path(path):
            return [(path, start, min(end, start + EXAMPLE_TEST_LINES - 1))]
    if retriever is None:
        return []
    query = (
        f"{issue.title}\n{issue.body[:1000]}" if isinstance(issue, IssueInput) else issue.summary
    )
    try:
        result = retriever.retrieve(query, top_k=10)
    except Exception as exc:  # gợi ý tuỳ chọn: lỗi RAG không được chặn bước tái hiện
        tracer.event("rag.error", stage="reproduce-example", error=type(exc).__name__)
        return []
    for hit in result.hits:
        chunk = hit.chunk
        if _is_test_path(chunk.file_path) and chunk.kind in ("function", "method"):
            end = min(chunk.end_line, chunk.start_line + EXAMPLE_TEST_LINES - 1)
            return [(chunk.file_path, chunk.start_line, end)]
    return []


# Lỗi import/cú pháp trong tệp test làm pytest báo status "error" lúc thu thập; ImportError
# hay NameError khi test chạy có thể chính là bug của thư viện nên không bị coi là test hỏng.
_BROKEN_TEST_MARKERS = ("fixture '",)


# Thư mục/tệp ở gốc repo không phải code thư viện: import chúng không chứng minh test gọi vào repo.
_NON_LIBRARY_DIRS = {"test", "tests", "testing", "docs", "doc", "examples", "scripts", "benchmarks"}
_NON_LIBRARY_MODULES = {"setup", "conftest", "noxfile", "tasks", "manage"}


def repo_packages(jail: PathJail) -> set[str]:
    """Tên module Python cấp cao nhất của repo (ở gốc hoặc trong src/).

    Gồm cả package (thư mục có __init__.py, như click) lẫn module một tệp (như bottle.py).
    """
    packages: set[str] = set()
    for base in (jail.root, jail.root / "src"):
        if not base.is_dir():
            continue
        for child in base.iterdir():
            name = child.name if child.is_dir() else child.stem
            if child.is_dir() and (child / "__init__.py").is_file():
                if name not in _NON_LIBRARY_DIRS:
                    packages.add(name)
            elif (
                child.suffix == ".py"
                and name.isidentifier()
                and name not in _NON_LIBRARY_MODULES
                and not name.startswith("test")
            ):
                packages.add(name)
    return packages


def _imported_roots(source: str) -> set[str]:
    names: list[str] = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            names.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            names.append(node.module)
    # `from src.mod import f` (repo không cài package) được tính là import `mod`.
    return {name.removeprefix("src.").split(".", 1)[0] for name in names}


def written_test_problems(
    jail: PathJail,
    failing: list[str],
    new_files: set[str],
    statuses: dict[str, str],
    failure_messages: dict[str, str],
) -> list[str]:
    """Kiểm tra test do agent tự viết: đỏ vì assert hành vi và có gọi vào package của repo."""
    problems: list[str] = []
    packages = repo_packages(jail)
    checked_files: set[str] = set()
    for node in failing:
        path = node.split("::", 1)[0]
        if path not in new_files:
            continue
        message = failure_messages.get(node, "")
        if statuses.get(node) == "error" or any(m in message for m in _BROKEN_TEST_MARKERS):
            problems.append(f"{node}: đỏ vì lỗi import/cú pháp/fixture, không phải assert hành vi")
        if packages and path not in checked_files:
            checked_files.add(path)
            try:
                roots = _imported_roots(jail.resolve(path).read_text(encoding="utf-8"))
            except (SyntaxError, OSError, UnicodeError, PathViolation):
                continue
            if not roots & packages:
                problems.append(
                    f"{path}: không import package nào của repo ({', '.join(sorted(packages))})"
                )
    return problems


def _relative_or_none(jail: PathJail, raw: str) -> str | None:
    try:
        return jail.relative(jail.resolve(raw.strip()))
    except (PathViolation, OSError, ValueError):
        return None


def triage_code_windows(issue: IssueInput | IssueTicket) -> list[tuple[str, int, int]]:
    """Đọc các khoảng `path:Lx-Ly` trên dòng gợi ý của UC1 trong issue (nếu có)."""
    if not isinstance(issue, IssueInput):
        return []
    windows: list[tuple[str, int, int]] = []
    for line in issue.body.splitlines():
        if line.startswith(TRIAGE_CODE_PREFIX):
            for path, start, end in _TRIAGE_RANGE_RE.findall(line):
                windows.append((path, int(start), int(end)))
    return windows

_STAGES = {
    "diagnose": DiagnoseResult,
    "reproduce": ReproduceResult,
    "localize": LocalizeResult,
    "plan": PlanResult,
    "patch": PatchResult,
}


class _BaselineReview(BaseModel):
    model_config = ConfigDict(extra="forbid")
    failing_tests: list[NonEmptyStr]
    reason: NonEmptyStr
    uncovered_behaviors: list[NonEmptyStr] = Field(
        description="List each reported behavior without a matching failing baseline test, "
        "even when there are matching tests for other symptoms. Return [] if none are uncovered."
    )

    def reproduction(self) -> ReproduceResult:
        return ReproduceResult(
            failing_tests=self.failing_tests,
            relevant_tests=self.failing_tests,
            relevance_reason=self.reason,
            summary=self.reason,
        )


def review_baseline(
    issue: IssueInput | IssueTicket,
    *,
    llm: LLMClient,
    tracer: Tracer,
    baseline_failures: dict[str, str],
    limits: LoopLimits | None = None,
    action_guard: Callable[[], None] | None = None,
    propose_for_user: bool = False,
) -> AgentRun[_BaselineReview]:
    messages = load_messages("uc3/messages.yaml")

    def validate_review(review: _BaselineReview, inspected: dict[str, str]) -> None:
        targets = set(review.failing_tests)
        if not targets <= baseline_failures.keys():
            raise ValueError(messages["baseline_mismatch"])
        if targets:
            tracer.event("bugfix.reproduction_evidence", source="baseline", targets=sorted(targets))

    review_loop = AgentLoop(
        llm=llm,
        tools=ToolRegistry([]),
        policy=ToolPolicy(set()),
        output_model=_BaselineReview,
        output_tool_name="review_baseline",
        output_tool_description=messages["review_tool"],
        tracer=tracer,
        limits=limits,
        output_validator=validate_review,
        action_guard=action_guard,
        extra_error_steps=2,
        output_limit_retries=1,
    )
    description = issue.model_dump(
        include={
            "title",
            "body",
            "summary",
            "reproduction_steps",
            "acceptance_criteria",
        }
    )
    review_input = json.dumps(
        {"issue": description, "baseline_failures": baseline_failures}, ensure_ascii=False
    )
    system = read_prompt("uc3/review_baseline.md").format(
        purpose="suggest_for_user" if propose_for_user else "confirm_issue"
    )
    return review_loop.run(
        system,
        wrap_untrusted(redact_secret_values(review_input), label="baseline_input"),
        context_sources=ContextSources(
            chat=len(redact_secret_values(issue.title + issue.body))
            if isinstance(issue, IssueInput) else 0,
        ),
    )


class _EditArgs(BaseModel):
    # Flat schema (no root oneOf) so OpenRouter/DeepSeek tool-call grammars never drop path or old/new.
    model_config = ConfigDict(extra="forbid")
    path: RepoFile
    content: str | None = Field(default=None, description="Whole contents for a new file only.")
    old: str | None = Field(
        default=None, description="Exact nonempty code to replace, without line labels."
    )
    new: str | None = Field(
        default=None, description="Replacement code. Use an empty string only to delete the match."
    )
    explanation: str = Field(
        default="",
        description=f"Explain why the repair needs more than {MAX_FILES_ALLOWED} files "
        f"or {MAX_LINES_ALLOWED} added and deleted lines in total.",
    )
    reuse_test: str | None = None

    @model_validator(mode="after")
    def validate_operation(self) -> _EditArgs:
        if self.reuse_test is not None or self.content is not None:
            if (
                self.old is not None or self.new is not None
                or (self.reuse_test is not None and (not self.reuse_test or self.content is not None))
            ):
                raise ValueError("Chỉ gửi content để tạo tệp hoặc reuse_test để lấy test đã lưu.")
        elif not self.old or self.new is None:
            raise ValueError(_EDIT_REQUIRED_MESSAGE)
        return self


_EDIT_REQUIRED_MESSAGE = (
    "Để sửa tệp hiện có, gửi old là đoạn mã cũ nguyên văn và new là đoạn thay thế. "
    "old không được rỗng; cả hai phải là chuỗi."
)


class _PatchStageArgs(BaseModel):
    """Edit-only schema for the patch stage.

    In ``_EditArgs`` old/new are optional ``anyOf[string, null]`` with only ``path`` required,
    and DeepSeek-style tool grammars follow the schema and often emit ``{"path": ...}`` alone.
    Here old/new are plain strings listed as required, so the grammar always emits them.
    Creating a new file stays possible: send ``content`` (old/new empty or omitted).
    """

    model_config = ConfigDict(extra="forbid")
    path: RepoFile
    old: str = Field(
        description="Exact nonempty code to replace, copied verbatim without line labels."
    )
    new: str = Field(description="Replacement code. Use an empty string only to delete the match.")
    content: str | None = Field(
        default=None,
        description="Only to create a new file: its whole contents (then send old='' and new='').",
    )
    explanation: str = Field(
        default="",
        description=f"Explain why the repair needs more than {MAX_FILES_ALLOWED} files "
        f"or {MAX_LINES_ALLOWED} added and deleted lines in total.",
    )

    @model_validator(mode="before")
    @classmethod
    def require_edit(cls, data: object) -> object:
        if not isinstance(data, dict):
            return data
        if data.get("content") is not None:
            if data.get("old") or data.get("new"):
                raise ValueError("Tạo tệp mới chỉ gửi content; để old và new rỗng.")
            return {**data, "old": "", "new": ""}
        old, new = data.get("old"), data.get("new")
        if not isinstance(old, str) or not old or not isinstance(new, str):
            raise ValueError(_EDIT_REQUIRED_MESSAGE)
        return data

    def to_edit(self) -> _EditArgs:
        if self.content is not None:
            return _EditArgs(path=self.path, content=self.content, explanation=self.explanation)
        return _EditArgs(
            path=self.path, old=self.old, new=self.new, explanation=self.explanation
        )


class _StagePatch(ApplyPatch):
    input_model = _EditArgs

    @classmethod
    def spec(cls) -> ToolSpec:
        return replace(super().spec(), description=load_messages("uc3/messages.yaml")["edit_tool"])

    def __init__(
        self,
        jail: PathJail,
        stage: BugfixStage,
        recent_tests: dict[str, tuple[str, str]],
        messages: dict[str, str],
        baseline_root: Path | None = None,
    ) -> None:
        # baseline_root = repo gốc: guard chỉ khoá test có sẵn của repo, không khoá test
        # mà agent vừa tự viết trong lượt này.
        super().__init__(jail, baseline_root=baseline_root)
        self.stage = stage
        self.recent_tests = recent_tests
        self.messages = messages
        self.before: dict[str, bytes | None] = {}
        self.applied: dict[str, bytes] = {}
        self.net_diffs: dict[str, str] = {}
        self.budget_notes: list[str] = []
        self.failures = 0

    @staticmethod
    def _diff(name: str, before: str | None, after: str) -> str:
        lines = difflib.unified_diff(
            (before or "").splitlines(keepends=True),
            after.splitlines(keepends=True),
            "/dev/null" if before is None else f"a/{name}",
            f"b/{name}",
        )
        patch = "".join(
            line if line.endswith("\n") else f"{line}\n{NO_NEWLINE}\n" for line in lines
        )
        # difflib emits no lines for a new empty file.
        return patch or (f"--- /dev/null\n+++ b/{name}\n" if before is None else "")

    def _apply(self, args: _EditArgs) -> ToolResult:
        if args.reuse_test is not None:
            saved = self.recent_tests.get(args.reuse_test)
            if saved is None or saved[0] != args.path:
                raise ValueError(self.messages["reuse_path"])
            args = args.model_copy(update={"content": saved[1]})
        path = self.jail.resolve(args.path)
        name = self.jail.relative(path)
        if any(part.casefold() == ".git" for part in path.relative_to(self.jail.root).parts):
            raise ValueError(self.messages["git_protected"])
        if any(not char.isprintable() for char in name):
            raise ValueError(self.messages["bad_path_characters"])
        create = args.content is not None
        if self.stage == "reproduce":
            if (
                args.content is None
                or path.suffix != ".py"
                or not (path.name.startswith("test_") or path.name.endswith("_test.py"))
            ):
                raise ValueError(self.messages["new_test_only"])
            if not args.content.strip():
                raise ValueError(self.messages["empty_reproduction_test"].format(path=name))
        if create:
            if path.exists():
                raise ValueError(self.messages["file_exists"].format(path=name))
            before, after = "", args.content
        else:
            assert args.old and args.new is not None
            if args.old == args.new:
                return ToolResult.error(
                    self.messages["unchanged"].format(path=name), retryable=False
                )
            before = path.read_bytes().decode("utf-8")
            old, new = args.old, args.new
            if "\r\n" in before and "\n" not in before.replace("\r\n", ""):
                old, new = (v.replace("\r\n", "\n").replace("\n", "\r\n") for v in (old, new))
            if old not in before:
                # A model may copy the line label displayed by read_file into a one-line edit.
                line_label = r"[ :]*(\d{1,7})\t([^\r\n]+)"
                labeled_old = re.fullmatch(line_label, old)
                labeled_new = re.fullmatch(line_label, new)
                if labeled_old and labeled_new and labeled_old[1] == labeled_new[1]:
                    lines = before.splitlines()
                    index = int(labeled_old[1]) - 1
                    if 0 <= index < len(lines) and lines[index] == labeled_old[2]:
                        old, new = labeled_old[2], labeled_new[2]
            start = before.find(old)
            if start < 0:
                raise ValueError(self.messages["old_not_found"].format(path=name))
            if before.find(old, start + 1) >= 0:
                raise ValueError(self.messages["old_ambiguous"].format(path=name))
            after = before.replace(old, new, 1)
            if after == before:
                return ToolResult.error(
                    self.messages["unchanged"].format(path=name), retryable=False
                )

        prior = None if create else before
        patch = self._diff(name, prior, after)
        before_bytes = None if create else before.encode("utf-8")
        projected_diffs = self.net_diffs.copy()
        note = None
        if self.stage == "patch":
            # Compare against the start of the round so repeated edits count only once.
            original = self.before.get(name, before_bytes)
            initial_text = original.decode("utf-8") if original is not None else None
            net_diff = patch if original == before_bytes else self._diff(name, initial_text, after)
            if net_diff:
                projected_diffs[name] = net_diff
            else:
                projected_diffs.pop(name, None)
            budget = (
                check_diff_budget("".join(projected_diffs.values())) if projected_diffs else None
            )
            if budget and budget.exceeded:
                explanation = args.explanation.strip()
                if not explanation:
                    return ToolResult.error(
                        f"Diff gộp của vòng sửa vượt ngưỡng ({budget.reason}). "
                        "Điền explanation để giải thích vì sao cần phạm vi thay đổi này."
                    )
                note = redact_secret_values(f"Diff vượt ngưỡng ({budget.reason}). {explanation}")

        self.before.setdefault(name, before_bytes)
        result = super().run(ApplyPatchArgs(patch=patch, explanation=args.explanation))
        if result.ok:
            self.applied[name] = path.read_bytes()
            self.net_diffs = projected_diffs
            if note and note not in self.budget_notes:
                self.budget_notes.append(note)
        return result

    def run(self, args: _EditArgs) -> ToolResult:
        try:
            result = self._apply(args)
        except (ValueError, OSError, PathViolation) as exc:
            result = ToolResult.error(str(exc))
        if not result.ok and result.retryable:
            self.failures += 1
        return result

    def changed_files(self) -> set[str]:
        changed = set()
        for name, before in self.before.items():
            path = self.jail.resolve(name)
            after = path.read_bytes() if path.exists() else None
            if after != before:
                changed.add(name)
        return changed


def _syntax_error_detail(source: str, exc: SyntaxError | ValueError) -> str:
    if isinstance(exc, SyntaxError):
        lines = source.splitlines()
        lineno = exc.lineno
        offending = (
            lines[lineno - 1]
            if lineno and 1 <= lineno <= len(lines)
            else (exc.text or "")
        )
        snippet = redact_secret_values(offending.strip())[:160]
        if lineno and snippet:
            return f"{exc.msg} ở dòng {lineno}: {snippet!r}"
        if lineno:
            return f"{exc.msg} ở dòng {lineno}"
        return exc.msg
    return redact_secret_values(str(exc))[:160]


class _ReproductionArgs(BaseModel):
    # Flat schema (no root oneOf) so OpenRouter/DeepSeek tool-call grammars never drop path or content.
    model_config = ConfigDict(extra="forbid")
    path: RepoFile
    content: str | None = Field(default=None, description="Complete Python source for the new test.")
    reuse_test: str | None = Field(default=None, min_length=1)
    explanation: str = ""

    @model_validator(mode="before")
    @classmethod
    def check_edit_fields(cls, data):
        if isinstance(data, dict) and ("old" in data or "new" in data):
            if data.get("old") is not None or data.get("new") is not None:
                raise ValueError(
                    "Bước tái hiện chỉ được thêm tệp test Python mới; "
                    "gửi path của tệp test mới và mã Python trong content."
                )
            return {key: value for key, value in data.items() if key not in {"old", "new"}}
        return data

    @model_validator(mode="after")
    def validate_test(self):
        if self.reuse_test is not None and self.content is None:
            return self
        if self.reuse_test is not None:
            raise ValueError("Chọn content hoặc reuse_test.")
        if not self.content or not self.content.strip():
            raise ValueError(f"Nội dung test rỗng. Gửi lại {self.path} với mã Python trong content.")
        try:
            ast.parse(self.content)
        except (SyntaxError, ValueError) as exc:
            detail = _syntax_error_detail(self.content, exc)
            raise ValueError(
                f"Test {self.path} sai cú pháp ({detail}). Gửi lại toàn bộ mã Python hợp lệ trong content."
            ) from exc
        return self


class _ReproductionPatch(_StagePatch):
    input_model = _ReproductionArgs

    @classmethod
    def spec(cls) -> ToolSpec:
        return replace(super().spec(), description=load_messages("uc3/messages.yaml")["create_test_tool"])

    def run(self, args: _ReproductionArgs) -> ToolResult:
        return super().run(_EditArgs(**args.model_dump()))


class _PatchStagePatch(_StagePatch):
    input_model = _PatchStageArgs

    def run(self, args: _PatchStageArgs) -> ToolResult:
        return super().run(args.to_edit())


class _PatchRecovery:
    """Offer one short, tool-free completion when a diagnosed edit cannot be encoded."""

    def __init__(self, llm: LLMClient, jail: PathJail, plan: DiagnoseResult, tracer: Tracer):
        self.llm = llm
        self.jail = jail
        self.plan = plan
        self.tracer = tracer
        self.pending_path: str | None = None
        self.attempted_paths: set[str] = set()
        self.edited_paths: set[str] = set()

    def observe(self, name: str, args: object, result: ToolResult) -> None:
        if name != "apply_patch":
            return
        self.pending_path = None
        if not isinstance(args, dict) or not isinstance(args.get("path"), str):
            return
        path = args["path"]
        if result.ok:
            # An earlier edit to this file may have shifted its diagnosed line numbers.
            self.edited_paths.add(path)
            return
        if path in self.attempted_paths or path in self.edited_paths:
            return
        old_val, new_val = args.get("old"), args.get("new")
        corrupted_tag = any(
            isinstance(value, str) and "</parameter" in value for value in (old_val, new_val)
        )
        # A call carrying only `path` (old/new dropped by the provider's tool grammar) is the
        # most common failure, so it must trigger recovery too. File creation and test reuse
        # (content / reuse_test) are different operations and are left to the model.
        if "content" not in args and "reuse_test" not in args and (
            not isinstance(old_val, str) or not old_val
            or not isinstance(new_val, str) or old_val == new_val
            or corrupted_tag
        ):
            self.pending_path = path

    def complete(
        self, messages: list[Message], tools: list[ToolSpec] | None = None
    ) -> LLMResponse:
        if self.pending_path and any(spec.name == "apply_patch" for spec in tools or ()):
            path, self.pending_path = self.pending_path, None
            response = self._propose(path)
            if response is not None:
                return response
        return self.llm.complete(messages, tools)

    def _propose(self, path: str) -> LLMResponse | None:
        location = next((loc for loc in self.plan.locations if loc.file == path), None)
        if location is None:
            return None
        try:
            target = self.jail.resolve(location.file)
            if target.stat().st_size > MAX_FILE_BYTES:
                return None
            source = target.read_text(encoding="utf-8")
        except (OSError, ValueError, PathViolation):
            return None
        lines = source.split("\n")
        index = location.line - 1
        if index >= len(lines) or not lines[index].strip():
            return None
        left, right = lines[max(0, index - 3):index], lines[index + 1:index + 4]
        old = "\n".join([*left, lines[index], *right])
        if len(old) > 4000 or redact_secret_values(old) != old:
            return None
        focus = {
            "file": location.file, "line": location.line, "before": left, "target": lines[index],
            "after": right, "reason": location.reason, "hypothesis": self.plan.hypothesis,
        }
        self.attempted_paths.add(path)
        self.attempted_paths.add(location.file)
        self.tracer.event("bugfix.patch_recovery", path=location.file, line=location.line)
        prompts = load_messages("uc3/messages.yaml")
        messages = [
            Message("system", prompts["recover_edit"]),
            Message("user", wrap_untrusted(
                redact_secret_values(json.dumps(focus, ensure_ascii=False)), label="edit_context"
            )),
        ]
        sources = ContextSources(files=len(old))
        try:
            response = self.llm.complete(messages, None)
        except ToolArgumentsError as exc:
            exc.context_tokens = context_breakdown(messages, None, exc.usage.input_tokens, sources)
            exc.context_contents = context_contents(messages, None)
            raise
        response = replace(
            response,
            context_tokens=context_breakdown(messages, None, response.usage.input_tokens, sources),
            context_contents=context_contents(messages, None),
        )

        def skip(reason: str, detail: str = "") -> LLMResponse:
            self.tracer.event("bugfix.patch_recovery_skipped", path=location.file, reason=reason)
            note = prompts["recover_skipped"]
            if detail:
                note = f"{note} Lý do: {detail}."
            return replace(response, message=Message("assistant", note))

        # Only an entire fenced replacement is eligible. Never execute prose or provider tool calls.
        content = response.message.content.strip().replace("\r\n", "\n")
        match = re.fullmatch(r"```[\w.+-]*\n(.*?)\n```", content, re.S)
        replacement = match[1] if match else ""
        if (replacement or content).strip().casefold() == "skip":
            return skip("model_skipped")
        if (
            not match or response.message.tool_calls
            or response.stop_reason in {"length", "max_tokens"}
            or not replacement.strip() or "```" in replacement or replacement == lines[index]
        ):
            return skip("invalid_replacement", "đoạn thay thế không đúng một khối code hợp lệ")
        if target.suffix.lower() == ".py":
            try:
                ast.parse(source)
            except SyntaxError:
                # The workspace can contain Python syntax unsupported by the harness interpreter.
                pass
            else:
                candidate = "\n".join([*lines[:index], replacement, *lines[index + 1:]])
                try:
                    ast.parse(candidate)
                except SyntaxError as exc:
                    return skip("python_syntax_error", _syntax_error_detail(candidate, exc))
        new = "\n".join([*left, replacement, *right])
        edit = {"path": location.file, "old": old, "new": new}
        call = ToolCall(f"edit_{uuid4().hex}", "apply_patch", edit)
        return replace(response, message=Message("assistant", tool_calls=[call]))


def _has_pytest_function(tree: ast.AST) -> bool:
    return any(
        isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name.startswith("test_")
        for node in ast.walk(tree)
    )


def _match_node_ids(selector: str, pool: set[str] | list[str]) -> list[str]:
    """Match an exact pytest node ID or expand an unparametrized test/class ID to observed cases."""
    candidates = list(pool)
    if selector in pool:
        return [selector]
    if "[" in selector:
        return []
    return [
        node
        for node in candidates
        if node.split("[", 1)[0] == selector or node.startswith(f"{selector}::")
    ]


class _ReproductionRecovery:
    """Offer one short, tool-free completion when a new pytest file cannot be encoded."""

    def __init__(
        self,
        llm: LLMClient,
        jail: PathJail,
        issue: IssueInput | IssueTicket,
        tracer: Tracer,
        *,
        initial_evidence: dict[str, str] | None = None,
    ) -> None:
        self.llm = llm
        self.jail = jail
        self.issue = issue
        self.tracer = tracer
        self.observed: dict[str, str] = dict(initial_evidence or {})
        self.missing_evidence: dict[str, object] | None = None
        self.pending_path: str | None = None
        self.attempted = False

    def observe(self, name: str, args: object, result: ToolResult) -> None:
        if (
            name == "read_file"
            and result.ok
            and result.content
            and isinstance(args, dict)
            and isinstance(args.get("path"), str)
            and not result.content.startswith(READ_CACHE_PREFIX)
        ):
            norm = str(PurePosixPath(args["path"].replace("\\", "/")))
            self.observed[norm] = result.content[:2400]
            return
        if name != "apply_patch" or self.attempted:
            return
        self.pending_path = None
        if result.ok:
            self.attempted = True
            return
        if not isinstance(args, dict) or not isinstance(args.get("path"), str):
            return
        if args.get("reuse_test") is not None:
            return
        if args.get("old") is not None or args.get("new") is not None:
            return
        try:
            target = self.jail.resolve(args["path"])
            rel = self.jail.relative(target)
        except (PathViolation, ValueError, OSError):
            return
        if (
            any(part.casefold() == ".git" for part in target.relative_to(self.jail.root).parts)
            or any(not char.isprintable() for char in rel)
            or target.suffix != ".py"
            or not (target.name.startswith("test_") or target.name.endswith("_test.py"))
            or target.exists()
        ):
            return
        content = args.get("content")
        malformed = not isinstance(content, str) or not content.strip()
        if not malformed:
            try:
                ast.parse(content)
            except (SyntaxError, ValueError):
                malformed = True
        if malformed:
            self.pending_path = rel

    def complete(
        self, messages: list[Message], tools: list[ToolSpec] | None = None
    ) -> LLMResponse:
        if self.pending_path and any(spec.name == "apply_patch" for spec in tools or ()):
            path, self.pending_path = self.pending_path, None
            response = self._propose(path)
            if response is not None:
                return response
        return self.llm.complete(messages, tools)

    def _propose(self, path: str) -> LLMResponse | None:
        self.attempted = True
        self.tracer.event("bugfix.test_recovery", path=path)
        prompts = load_messages("uc3/messages.yaml")
        bounded_code: dict[str, str] = {}
        remaining = 6000
        for file_path, snippet in reversed(list(self.observed.items())):
            if remaining <= 0:
                break
            chunk = redact_secret_values(snippet[: min(2400, remaining)])
            bounded_code[file_path] = chunk
            remaining -= len(chunk)
        issue_data = self.issue.model_dump(
            include={
                "title",
                "body",
                "summary",
                "reproduction_steps",
                "acceptance_criteria",
            }
        )
        focus: dict[str, object] = {
            "path": path,
            "issue": issue_data,
            "observed_code": bounded_code,
        }
        if self.missing_evidence:
            focus["missing_evidence"] = self.missing_evidence
        messages = [
            Message("system", prompts["recover_test"]),
            Message(
                "user",
                wrap_untrusted(
                    redact_secret_values(json.dumps(focus, ensure_ascii=False)),
                    label="test_context",
                ),
            ),
        ]
        sources = ContextSources(
            chat=len(redact_secret_values(self.issue.title + self.issue.body))
            if isinstance(self.issue, IssueInput)
            else 0,
            files=sum(len(snippet) for snippet in bounded_code.values()),
        )
        try:
            response = self.llm.complete(messages, None)
        except ToolArgumentsError as exc:
            exc.context_tokens = context_breakdown(messages, None, exc.usage.input_tokens, sources)
            exc.context_contents = context_contents(messages, None)
            raise
        response = replace(
            response,
            context_tokens=context_breakdown(messages, None, response.usage.input_tokens, sources),
            context_contents=context_contents(messages, None),
        )

        def skip(reason: str, detail: str = "") -> LLMResponse:
            self.tracer.event("bugfix.test_recovery_skipped", path=path, reason=reason)
            note = prompts["recover_test_skipped"]
            if detail:
                note = f"{note} Lý do: {detail}."
            return replace(response, message=Message("assistant", note))

        content = response.message.content.strip().replace("\r\n", "\n")
        match = re.fullmatch(r"```(?:python|py)?\n(.*?)\n```", content, re.S)
        source = match[1] if match else ""
        if (source or content).strip().casefold() == "skip":
            return skip("model_skipped")
        if (
            not match
            or response.message.tool_calls
            or response.stop_reason in {"length", "max_tokens"}
            or not source.strip()
            or "```" in source
            or redact_secret_values(source) != source
        ):
            return skip("invalid_test_source", "không phải một khối mã Python hợp lệ")
        try:
            tree = ast.parse(source)
        except (SyntaxError, ValueError) as exc:
            return skip("python_syntax_error", _syntax_error_detail(source, exc))
        if not _has_pytest_function(tree):
            return skip("missing_test_function", "thiếu hàm def test_...")
        if not source.endswith("\n"):
            source += "\n"
        call = ToolCall(f"test_{uuid4().hex}", "apply_patch", {"path": path, "content": source})
        return replace(response, message=Message("assistant", tool_calls=[call]))


def run_bugfix_agent(
    stage: BugfixStage,
    issue: IssueInput | IssueTicket,
    *,
    llm: LLMClient,
    jail: PathJail,
    tracer: Tracer,
    project_root: str | Path,
    context: str = "",
    limits: LoopLimits | None = None,
    use_ripgrep: bool = True,
    runner_fn: Callable[..., TestReport] | None = None,
    action_guard: Callable[[], None] | None = None,
    max_patch_retries: int | None = None,
    rejected_hypotheses: list[str] | None = None,
    initial_evidence: dict[str, str] | None = None,
    baseline_failures: dict[str, str] | None = None,
    restrict_reproduction: bool = False,
    recent_tests: dict[str, tuple[str, str]] | None = None,
    submit_when: Callable[[list[Message], list[ToolSpec]], bool] | None = None,
    approval_db: Path | None = None,
    patch_plan: DiagnoseResult | None = None,
    recover_reproduction: bool = False,
    verify_after_patch: bool = False,
    finish_after_edit: bool = True,
    context_window_tokens: int | None = None,
    output_limit_retries: int | None = None,
    agents_md: str | None = None,
    overview: str | None = None,
    retriever: CodebaseRetriever | None = None,
    baseline_root: Path | None = None,
) -> AgentRun[BugfixResult]:
    """Run one stage. jail must point to an isolated copy, project_root to the harness repo.

    context carries previous stage results as text (e.g. result.output.model_dump_json()).
    The caller owns checkpoints, iteration limits, rollback and final regression checks.
    """
    if stage not in _STAGES:
        raise ValueError(f"unknown bugfix stage: {stage}")
    if isinstance(issue, IssueTicket) and issue.route is not Route.FIX:
        raise ValueError("bugfix agents require a ticket routed to fix")
    output_model = _STAGES[stage]
    messages = load_messages("uc3/messages.yaml")
    focus_code = ""
    if stage == "patch" and patch_plan is not None:
        # Đọc lại từ đĩa đúng vùng mà bước diagnose đã chỉ ra, để bước patch không phải
        # read_file lại; old/new phải chép từ đây nên cần nội dung mới nhất, có số dòng.
        focus_code, focus_evidence = load_line_windows(
            jail,
            [
                (loc.file, loc.line - FOCUS_RADIUS, loc.line + FOCUS_RADIUS)
                for loc in patch_plan.locations
            ],
            max_lines=2 * FOCUS_RADIUS + 1,
            max_chars=FOCUS_MAX_CHARS,
            label="focus_code",
        )
        if focus_code:
            initial_evidence = {**(initial_evidence or {}), **focus_evidence}
            tracer.event(
                "bugfix.focus_code", files=sorted(focus_evidence), chars=len(focus_code)
            )
    elif stage in ("diagnose", "localize", "plan") and (windows := triage_code_windows(issue)):
        # UC1 đã đọc đúng vùng mã này khi phân loại: nạp lại bản mới nhất từ đĩa để
        # bước chẩn đoán bắt đầu từ đó thay vì tìm lại từ đầu.
        focus_code, focus_evidence = load_line_windows(
            jail, windows, max_lines=TRIAGE_CODE_MAX_LINES, max_chars=FOCUS_MAX_CHARS,
            label="triage_code",
        )
        if focus_code:
            initial_evidence = {**(initial_evidence or {}), **focus_evidence}
            tracer.event(
                "bugfix.triage_code", files=sorted(focus_evidence), chars=len(focus_code)
            )
    elif stage == "reproduce" and (windows := example_test_windows(issue, retriever, tracer)):
        # Test mẫu gần nhất của repo: viết test tái hiện đúng phong cách mà không phải đi đọc.
        focus_code, focus_evidence = load_line_windows(
            jail, windows, max_lines=EXAMPLE_TEST_LINES, max_chars=FOCUS_MAX_CHARS,
            label="example_test",
        )
        if focus_code:
            initial_evidence = {**(initial_evidence or {}), **focus_evidence}
            tracer.event(
                "bugfix.example_test", files=sorted(focus_evidence), chars=len(focus_code)
            )
    recovery: _PatchRecovery | _ReproductionRecovery | None = None
    if stage == "patch" and patch_plan is not None:
        recovery = _PatchRecovery(llm, jail, patch_plan, tracer)
        llm = recovery
    elif stage == "reproduce" and recover_reproduction:
        recovery = _ReproductionRecovery(
            llm, jail, issue, tracer, initial_evidence=initial_evidence
        )
        llm = recovery
    if stage in ("localize", "plan", "diagnose") and hasattr(llm, "max_tokens"):
        llm = copy.copy(llm)
        llm.max_tokens = min(llm.max_tokens, DIAGNOSE_OUTPUT_TOKENS if stage == "diagnose" else 600)
    skill = load_skill(project_root, "bug-fix")
    tracer.event("skill.load", name="bug-fix", stage=stage, path="skills/bug-fix/SKILL.md")
    patch_type = {"reproduce": _ReproductionPatch, "patch": _PatchStagePatch}.get(
        stage, _StagePatch
    )
    patch_tool = patch_type(
        jail, stage, (recent_tests or {}) if stage == "reproduce" else {}, messages,
        baseline_root=baseline_root,
    )

    def guard():
        if action_guard is not None:
            action_guard()
        if max_patch_retries is not None and patch_tool.failures > max_patch_retries:
            raise LoopError(f"Patch failed after {patch_tool.failures} attempts")

    observed_tests: dict[str, str] = {}
    observed_messages: dict[str, str] = {}
    confirmed_tests: list[str] = []
    executed_tests: set[str] = set()
    tested_changes: dict[str, bytes] = {}
    tests_attempted = False
    test_blocker: str | None = None

    def observe_tests(**kwargs) -> TestReport:
        nonlocal tests_attempted, test_blocker
        if restrict_reproduction:
            targets = kwargs.get("targets")
            # Node ID cụ thể, hoặc cả tệp test mà chính bước này vừa tạo (nhỏ, chạy một lần là đủ).
            new_files = patch_tool.changed_files()
            if not targets or any(
                "::" not in target and _relative_or_none(jail, target) not in new_files
                for target in targets
            ):
                raise ValueError(messages["explicit_test_ids"])
        tests_attempted = True
        test_blocker = messages["runner_missing_report"]
        changes_before_run = {
            name: jail.resolve(name).read_bytes() for name in patch_tool.changed_files()
        }
        try:
            report = (runner_fn or run_pytest)(**kwargs)
        except Exception as exc:
            test_blocker = redact_secret_values(f"{type(exc).__name__}: {exc}")
            raise
        observed_tests.update((test.node_id, test.status) for test in report.tests)
        observed_messages.update((test.node_id, test.message) for test in report.tests)
        executed = {
            test.node_id
            for test in report.tests
            if test.status in ("passed", "failed")
            or (test.status == "error" and "::" in test.node_id)
        }
        executed_tests.difference_update(test.node_id for test in report.tests)
        executed_tests.update(executed)
        if report.timed_out:
            test_blocker = messages["runner_timeout"]
        elif not report.cleanup_success or report.cleanup_error:
            test_blocker = redact_secret_values(
                report.cleanup_error or messages["runner_cleanup"]
            )
        elif (
            report.exit_code == 4
            and "not found:" in (report.error_message or "").lower()
            and executed_tests
        ):
            # A mistyped node-id selector after valid test runs does not mean the runner is broken.
            test_blocker = None
        elif report.error_message:
            test_blocker = redact_secret_values(report.error_message)
        elif report.exit_code not in (0, 1) or not executed:
            test_blocker = messages["runner_unusable"]
        else:
            test_blocker = None
        executed_paths = {jail.resolve(name.split("::", 1)[0]) for name in executed}
        for name, contents in changes_before_run.items():
            if test_blocker is None and jail.resolve(name) in executed_paths:
                tested_changes[name] = contents
        return report

    def run_unobserved_relevant(relevant: list[str]) -> None:
        # Việc chắc chắn làm được thì để code làm: tự chạy các relevant_tests model chưa chạy
        # (chỉ node ID cụ thể) rồi xét kết quả thật, thay vì từ chối và tốn thêm hai lượt.
        known = executed_tests | set(confirmed_tests)
        pending = [
            item for item in dict.fromkeys(relevant)
            if "::" in item and not _match_node_ids(item, known)
        ][:MAX_TEST_TARGETS]
        if not pending:
            return
        tracer.event("bugfix.auto_run_relevant", tests=pending)
        try:
            observe_tests(
                root=jail.root, targets=pending, timeout_seconds=120.0,
                raise_on_target_error=False,
            )
        except Exception as exc:  # validation below still reports what stayed unobserved
            tracer.event("bugfix.auto_run_relevant_error", error=type(exc).__name__)

    def validate_evidence(output: BugfixResult, inspected: dict[str, str]) -> None:
        guard()
        try:
            if isinstance(output, ReproduceResult):
                if not tests_attempted:
                    raise ValueError(messages["test_required"])
                run_unobserved_relevant(output.relevant_tests)
                failed = {
                    name for name, status in observed_tests.items() if status in ("failed", "error")
                }
                new_failures = failed.difference(confirmed_tests)
                expanded_failing: set[str] = set()
                unknown_failing: list[str] = []
                for item in output.failing_tests:
                    if item in confirmed_tests:
                        continue
                    matched = _match_node_ids(item, new_failures)
                    if matched:
                        expanded_failing.update(matched)
                    else:
                        unknown_failing.append(item)
                if unknown_failing or expanded_failing != new_failures:
                    raise ValueError(messages["failures_mismatch"].format(tests=sorted(new_failures)))
                if (
                    output.status == "completed"
                    and confirmed_tests
                    and not failed.difference(baseline_failures or {})
                ):
                    raise ValueError(
                        "Cần thêm test thất bại cho triệu chứng chưa có bằng chứng từ baseline."
                    )
                known_executed = executed_tests | set(confirmed_tests)
                unobserved_relevant = [
                    item
                    for item in output.relevant_tests
                    if not _match_node_ids(item, known_executed)
                ]
                if unobserved_relevant:
                    raise ValueError(
                        messages["unobserved_tests"].format(tests=sorted(set(unobserved_relevant)))
                    )
                if output.status == "completed" and (
                    problems := written_test_problems(
                        jail, output.failing_tests, patch_tool.changed_files(),
                        observed_tests, observed_messages,
                    )
                ):
                    raise ValueError(
                        messages["weak_written_test"].format(problems="; ".join(problems))
                    )
                if test_blocker:
                    if output.status != "blocked":
                        raise ValueError(messages["report_blocked"].format(reason=test_blocker))
                else:
                    if output.status == "blocked":
                        raise ValueError(messages["report_completed"])
                    untested = {
                        name
                        for name in patch_tool.changed_files()
                        if tested_changes.get(name) != jail.resolve(name).read_bytes()
                    }
                    if untested:
                        raise ValueError(messages["untested_files"].format(files=sorted(untested)))
            elif isinstance(output, (LocalizeResult, DiagnoseResult)):
                observed_paths = {jail.resolve(name) for name in inspected}
                for location in output.locations:
                    path = jail.resolve(location.file)
                    if not path.is_file() or path not in observed_paths:
                        raise ValueError(messages["unobserved_file"].format(path=location.file))
                    if location.line > len(path.read_text(encoding="utf-8").splitlines()):
                        raise ValueError(
                            messages["missing_line"].format(path=location.file, line=location.line)
                        )
            if isinstance(output, PlanResult):
                rejected = {" ".join(h.casefold().split()) for h in rejected_hypotheses or []}
                if " ".join(output.hypothesis.casefold().split()) in rejected:
                    raise ValueError(messages["rejected_hypothesis"])
            elif isinstance(output, PatchResult):
                actual = patch_tool.changed_files()
                if verify_after_patch and not actual:
                    raise ValueError("Chưa có bản vá được áp dụng.")
                reported = {jail.relative(jail.resolve(path)) for path in output.changed_files}
                if reported != actual:
                    raise ValueError(
                        messages["changed_files_mismatch"].format(files=sorted(actual))
                    )
        except (PathViolation, OSError, UnicodeError) as exc:
            raise ValueError(messages["verify_error"].format(detail=exc)) from exc

    reader = ReadFile(jail)
    reader.cache_enabled = True
    tools: list[Tool] = [
        ListDir(jail),
        reader,
        SearchCode(jail, use_ripgrep=use_ripgrep),
    ]
    if retriever is not None:
        tools.append(RagSearch(retriever))
    if stage in ("patch", "reproduce"):
        tools.append(patch_tool)
        if approval_db is not None:
            tools.append(RunCommand(jail))
    if stage == "reproduce":
        tools.append(RunTests(jail.root, runner_fn=observe_tests))
    registry = ToolRegistry(tools, allowed_scopes={tool.scope for tool in tools})
    output_tool = f"submit_{stage}"

    def finish_patch() -> PatchResult | None:
        paths = sorted(patch_tool.changed_files())
        if not paths or any(
            patch_tool.applied.get(path) != jail.resolve(path).read_bytes() for path in paths
        ):
            return None
        return PatchResult(
            changed_files=paths,
            summary=messages["budget_patch_summary"].format(files=", ".join(paths)),
        )

    policy = ToolPolicy(
        set(registry.names),
        max_tool_calls=18,
        workspace_root=jail.root if approval_db is not None else None,
        command_allowlist=DEFAULT_COMMAND_ALLOWLIST if approval_db is not None else None,
    )
    loop = AgentLoop(
        llm=llm,
        tools=registry,
        policy=policy,
        output_model=output_model,
        output_tool_name=output_tool,
        output_tool_description=messages["submit_tool"],
        tracer=tracer,
        limits=limits,
        output_validator=validate_evidence,
        action_guard=guard,
        extra_error_steps=2,
        output_limit_retries=output_limit_retries,
        compact_results=context_window_tokens is None,
        compact_at_tokens=context_window_tokens * 3 // 5 if context_window_tokens else None,
        max_input_tokens=context_window_tokens - 1 if context_window_tokens else None,
        initial_evidence=initial_evidence,
        submit_when=submit_when,
        finish_tools={
            "reproduce": ("run_tests", "apply_patch"),
            "patch": ("apply_patch",),
        }.get(stage, ()),
        finish_output=(
            finish_patch if stage == "patch" and verify_after_patch and finish_after_edit else None
        ),
        observe_tool_result=recovery.observe if recovery is not None else None,
    )
    system = read_prompt("uc3/system.md").format(
        stage=stage, instruction=messages[stage], tool=output_tool, skill=skill.strip()
    )
    agents_text = load_agents_md(jail) if agents_md is None else agents_md
    overview_text = (
        repo_overview(jail, max_lines=120, depth=3, include_symbols=True)
        if overview is None
        else overview
    )
    payload = json.dumps(
        {"issue": issue.model_dump(mode="json"), "context": context}, ensure_ascii=False
    )
    user_parts: list[str] = []
    if agents_text:
        user_parts.append(wrap_untrusted(agents_text, label="agents_md"))
    if overview_text:
        user_parts.append(wrap_untrusted(overview_text, label="repo_overview"))
    user_parts.append(wrap_untrusted(redact_secret_values(payload), label="bugfix_input"))
    if focus_code:
        intro_key = {"patch": "focus_code_intro", "reproduce": "example_test_intro"}.get(
            stage, "triage_code_intro"
        )
        user_parts.append(messages[intro_key])
        user_parts.append(focus_code)
    user = "\n".join(user_parts)
    try:
        context_data = json.loads(context)
    except json.JSONDecodeError:
        context_data = None
    observed = context_data.get("observed_code") if isinstance(context_data, dict) else None
    sources = ContextSources(
        chat=len(redact_secret_values(issue.title + issue.body))
        if isinstance(issue, IssueInput) else 0,
        files=len(agents_text) + len(overview_text) + len(focus_code) + (
            sum(
                len(redact_secret_values(snippet))
                for snippet in observed.values() if isinstance(snippet, str)
            ) if isinstance(observed, dict) else 0
        ),
        skill=len(skill.strip()),
    )

    def run_stage(
        prompt: str,
        review: AgentRun | None = None,
        approval_id: str | None = None,
    ) -> AgentRun[BugfixResult]:
        if approval_db is None:
            result = loop.run(system, prompt, context_sources=sources)
        else:
            with ApprovalStore(approval_db) as store:
                if approval_id is not None:
                    request = store.get_request(approval_id)
                    if request.status == ApprovalStatus.BLOCKED or (
                        request.status == ApprovalStatus.REJECTED and not request.reason.strip()
                    ):
                        reason = request.reason or request.status
                        raise LoopError(f"Approval {approval_id}: {reason}")
                if loop.approval_gate is None:
                    loop.approval_gate = ApprovalGate(policy, store, tracer)
                else:
                    loop.approval_gate.store = store
                try:
                    result = loop.run(
                        system, prompt, resume_approval_id=approval_id, context_sources=sources
                    )
                except ApprovalRequiredError as pause:
                    request_id = pause.request.request_id
                    raise BugfixStagePaused(
                        pause, lambda: run_stage(prompt, review, request_id)
                    ) from pause
        if isinstance(result.output, PatchResult) and patch_tool.budget_notes:
            result.output.summary = "\n".join([result.output.summary, *patch_tool.budget_notes])
        if stage == "reproduce":
            result.changed_files = patch_tool.changed_files()
            if isinstance(result.output, ReproduceResult) and result.output.status == "completed":
                failed_pool = [
                    name for name, status in observed_tests.items() if status in ("failed", "error")
                ]
                executed_pool = [*confirmed_tests, *sorted(executed_tests)]
                norm_failing: list[str] = []
                for item in result.output.failing_tests:
                    matches = (
                        [item]
                        if item in confirmed_tests
                        else _match_node_ids(item, failed_pool) or [item]
                    )
                    for m in matches:
                        if m not in norm_failing:
                            norm_failing.append(m)
                norm_relevant: list[str] = []
                for item in result.output.relevant_tests:
                    matches = _match_node_ids(item, executed_pool) or [item]
                    for m in matches:
                        if m not in norm_relevant:
                            norm_relevant.append(m)
                result.output = result.output.model_copy(
                    update={"failing_tests": norm_failing, "relevant_tests": norm_relevant}
                )
        if review is not None:
            if (
                confirmed_tests and isinstance(result.output, ReproduceResult)
                and result.output.status == "completed"
            ):
                result.output = result.output.model_copy(update={
                    "failing_tests": list(
                        dict.fromkeys([*confirmed_tests, *result.output.failing_tests])
                    ),
                    "relevant_tests": list(
                        dict.fromkeys([*confirmed_tests, *result.output.relevant_tests])
                    ),
                    "relevance_reason": f"{review.output.reason}\n{result.output.relevance_reason}",
                })
            result.usage += review.usage
            result.steps += review.steps
            result.repairs += review.repairs
            result.tool_calls += review.tool_calls
            if review.cost_usd is not None:
                result.cost_usd = (result.cost_usd or 0) + review.cost_usd
        return result

    with tracer.span("agent", stage=stage):
        if stage != "reproduce" or not baseline_failures:
            return run_stage(user)

        review = review_baseline(
            issue,
            llm=llm,
            tracer=tracer,
            baseline_failures=baseline_failures,
            limits=limits,
            action_guard=guard,
        )
        confirmed_tests = review.output.failing_tests
        if confirmed_tests and not review.output.uncovered_behaviors:
            return replace(review, output=review.output.reproduction())

        reason = redact_secret_values(review.output.reason)
        uncovered = [redact_secret_values(item) for item in review.output.uncovered_behaviors]
        tracer.event("bugfix.reproduction_needed", reason=reason, uncovered_behaviors=uncovered)
        missing = {"reason": reason[:800], "uncovered_behaviors": uncovered}
        if confirmed_tests:
            missing["confirmed_baseline_tests"] = confirmed_tests
            user += (
                "\nChỉ tái hiện và báo các test cho triệu chứng còn thiếu. "
                "Harness sẽ gộp các test baseline đã xác nhận vào kết quả."
            )
        if isinstance(recovery, _ReproductionRecovery):
            recovery.missing_evidence = missing
        return run_stage(
            user + "\n" + wrap_untrusted(
                json.dumps(missing, ensure_ascii=False), label="missing_evidence"
            ),
            review,
        )
