"""UC-04 planning and step proposals. Only the workflow applies durable changes."""

from __future__ import annotations

import ast
import hashlib
import json
import re
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from threading import Event
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from harness.cancellation import check_stop
from harness.llm import LLMClient
from harness.llm.budgets import (
    CODE_OUTPUT_RETRY_TOKENS,
    FEATURE_OUTPUT_TOKENS,
    model_compact_limit,
    model_input_limit,
    model_loop_budget,
    with_output_budget,
)
from harness.llm.context import ContextSources
from harness.prompts import load_messages
from harness.rag.retriever import CodebaseRetriever
from harness.safety import PathJail, ToolPolicy, redact_secret_values, wrap_untrusted
from harness.safety.diff_budget import check_diff_budget
from harness.safety.path_jail import PathViolation
from harness.safety.test_guard import validate_file_safety
from harness.safety.unified_diff import (
    HEADER,
    NO_NEWLINE,
    FilePatch,
    Hunk,
    apply_hunks,
    parse_unified_diff,
)
from harness.schemas.approval import PolicyEffect
from harness.schemas.feature import (
    FeatureStepResult,
    FeatureTask,
    PlanStep,
    StepExecution,
    StepStatus,
)
from harness.schemas.issue import NonEmptyStr
from harness.schemas.memory import MemoryEntry
from harness.tools import DEFAULT_COMMAND_ALLOWLIST, qa_registry, read_only_registry
from harness.tracing import Tracer

from .hints import load_agents_md, load_line_windows, repo_overview
from .loop import AgentLoop, AgentRun, LoopLimits
from .reviewer import changed_code_windows, extract_diff_targets


class PlannedStep(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: NonEmptyStr = Field(description="Short name for this step.")
    description: str = Field(default="", description="Work and expected result for this step.")
    status: Literal[StepStatus.TODO] = Field(default=StepStatus.TODO, description="Always 'todo'.")
    files: list[NonEmptyStr] = Field(
        max_length=10,
        description="Repository paths this step will change (may be empty for no-code steps).",
    )

    @model_validator(mode="before")
    @classmethod
    def _default_files(cls, data: Any) -> Any:
        # Schema bắt model khai báo files; bản kế hoạch cũ/thiếu vẫn được nhận như danh sách rỗng.
        if isinstance(data, dict) and data.get("files") is None:
            data = {**data, "files": []}
        return data


class FeaturePlan(BaseModel):
    model_config = ConfigDict(extra="forbid")
    objective: NonEmptyStr
    constraints: list[str] = Field(default_factory=list)
    acceptance_criteria: list[NonEmptyStr] = Field(min_length=1)
    steps: list[PlannedStep] = Field(min_length=1, max_length=20)


def file_hash(jail: PathJail, name: str) -> str | None:
    path = jail.resolve(name)
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None


def _normalize_feature_patch(patch_text: str) -> str:
    """Repair LLM hunk counts, target offsets, blank context lines, and outer fences."""
    stripped = patch_text.strip()
    if stripped.startswith("```"):
        fence_lines = stripped.splitlines(keepends=True)
        if len(fence_lines) >= 2 and fence_lines[-1].strip() == "```":
            patch_text = "".join(fence_lines[1:-1])
    lines = patch_text.splitlines(keepends=True)
    out: list[str] = []
    in_file = False
    old_is_devnull = False
    delta = 0
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith(("diff --git ", "index ", "new file mode 100", "deleted file mode 100")):
            in_file = False
            delta = 0
            out.append(line)
            i += 1
            continue
        if line.startswith("--- ") and i + 1 < len(lines) and lines[i + 1].startswith("+++ "):
            in_file = True
            delta = 0
            old_is_devnull = line[4:].strip().split("\t", 1)[0] == "/dev/null"
            out.extend((line, lines[i + 1]))
            i += 2
            continue
        match = HEADER.fullmatch(line.rstrip("\r\n")) if in_file else None
        if match:
            old_start, hdr_old, hdr_new_start, hdr_new = (
                int(v) if v is not None else 1 for v in match.groups()
            )
            j = i + 1
            while j < len(lines):
                nxt = lines[j]
                if nxt.startswith(("diff --git ", "--- ")) or HEADER.fullmatch(nxt.rstrip("\r\n")):
                    break
                j += 1
            raw_body = lines[i + 1 : j]
            if any(b.strip() and b[0] not in " +-\\" for b in raw_body):
                out.append(line)
                out.extend(raw_body)
                i = j
                continue
            last_hunk = -1
            for idx, b in enumerate(raw_body):
                if b.strip() or b.startswith(" "):
                    last_hunk = idx
            core = [
                (" " + (b or "\n")) if not b.strip() and not b.startswith(" ") else b
                for b in raw_body[: last_hunk + 1]
            ]
            trailing = raw_body[last_hunk + 1 :]
            old_count = sum(b[0] in " -" for b in core)
            new_count = sum(b[0] in " +" for b in core)
            if trailing and old_count < hdr_old and new_count < hdr_new:
                take = min(len(trailing), hdr_old - old_count, hdr_new - new_count)
                core.extend(" " + (b or "\n") for b in trailing[:take])
                old_count += take
                new_count += take
            if old_count == 0 and new_count == 0:
                out.append(line)
                out.extend(core)
            else:
                if old_is_devnull:
                    old_start = 0
                new_start = (old_start - (old_count != 0)) + delta + (new_count != 0)
                delta += new_count - old_count
                if (
                    old_count == hdr_old
                    and new_count == hdr_new
                    and new_start == hdr_new_start
                    and not old_is_devnull
                ):
                    out.append(line)
                else:
                    out.append(f"@@ -{old_start},{old_count} +{new_start},{new_count} @@\n")
                out.extend(core)
            i = j
            continue
        out.append(line)
        i += 1
    return "".join(out)


def _realign_hunks(before: str, hunks: list[Hunk], *, window: int = 50) -> tuple[list[Hunk], bool]:
    """Shift off-by-a-few-lines hunks only when old context matches uniquely within window."""
    source = before.replace("\r\n", "\n").splitlines(keepends=True)
    realigned: list[Hunk] = []
    cursor = 0
    delta = 0
    changed = False
    for hunk in hunks:
        position = hunk.old_start - (hunk.old_count != 0)
        expected = [line.replace("\r\n", "\n") for line in hunk.side(" -")]
        if hunk.old_count > 0 and (
            position < cursor
            or position + hunk.old_count > len(source)
            or source[position : position + hunk.old_count] != expected
        ):
            lo = max(cursor, position - window)
            hi = min(len(source) - hunk.old_count, position + window)
            matches = [
                cand for cand in range(lo, hi + 1)
                if source[cand : cand + hunk.old_count] == expected
            ]
            if len(matches) == 1:
                position = matches[0]
                changed = True
            else:
                realigned.append(hunk)
                cursor = max(cursor, position + hunk.old_count)
                delta += hunk.new_count - hunk.old_count
                continue
        old_start = position + (hunk.old_count != 0)
        new_start = position + delta + (hunk.new_count != 0)
        if old_start != hunk.old_start or new_start != hunk.new_start:
            hunk = replace(hunk, old_start=old_start, new_start=new_start)
            changed = True
        realigned.append(hunk)
        cursor = position + hunk.old_count
        delta += hunk.new_count - hunk.old_count
    return realigned, changed


def _merge_same_path(patches: list[FilePatch]) -> tuple[list[FilePatch], bool]:
    """Gộp các section lặp lại cùng một tệp (model hay tách mỗi hunk thành một section).

    Chỉ gộp khi mọi section đều sửa tệp có sẵn và các hunk không chồng lấn trên bản gốc;
    ngược lại báo lỗi kèm cách gửi đúng thay vì "Duplicate patch path" khó hiểu.
    """
    merged: dict[str, FilePatch] = {}
    order: list[str] = []
    changed = False
    for patch in patches:
        key = patch.path
        if key not in merged:
            merged[key] = FilePatch(patch.old_path, patch.new_path, list(patch.hunks))
            order.append(key)
            continue
        first = merged[key]
        if None in (first.old_path, patch.old_path, first.new_path, patch.new_path):
            raise ValueError(_DUPLICATE_PATH_MESSAGE.format(path=key))
        hunks = sorted([*first.hunks, *patch.hunks], key=lambda h: h.old_start)
        for prev, nxt in zip(hunks, hunks[1:], strict=False):
            if prev.old_start + prev.old_count > nxt.old_start:
                raise ValueError(_DUPLICATE_PATH_MESSAGE.format(path=key))
        first.hunks = hunks
        changed = True
    return [merged[key] for key in order], changed


_DUPLICATE_PATH_MESSAGE = (
    "Tệp {path} xuất hiện nhiều lần trong patch với các hunk chồng nhau. Gửi MỘT section "
    "`--- a/{path}` / `+++ b/{path}` chứa mọi hunk, đánh số dòng theo tệp hiện tại."
)


def _render_patches(patches: list[FilePatch]) -> str:
    parts: list[str] = []
    for patch in patches:
        old = f"a/{patch.old_path}" if patch.old_path is not None else "/dev/null"
        new = f"b/{patch.new_path}" if patch.new_path is not None else "/dev/null"
        parts.append(f"--- {old}\n+++ {new}\n")
        for hunk in patch.hunks:
            parts.append(
                f"@@ -{hunk.old_start},{hunk.old_count} +{hunk.new_start},{hunk.new_count} @@\n"
            )
            parts.extend(
                line if line.endswith("\n") else line + "\n" + NO_NEWLINE + "\n"
                for line in hunk.lines
            )
    return "".join(parts)


def _test_defined(target: str, path: Path, patch: str) -> bool:
    name = target.split("::")[-1].split("[", 1)[0]
    pattern = re.compile(rf"^[+ ]?\s*(?:async\s+)?(?:def|class)\s+{re.escape(name)}\b", re.M)
    try:
        current = path.read_text(encoding="utf-8") if path.is_file() else ""
    except (OSError, UnicodeError):
        current = ""
    return bool(pattern.search(current) or pattern.search(patch))


def prepare_step(
    result: FeatureStepResult, jail: PathJail, *, baseline_root: Path | None = None
) -> StepExecution:
    """Validate the whole proposal, compute pre/post images without writing files."""
    normalized_patch = _normalize_feature_patch(result.patch) if result.patch.strip() else result.patch
    if normalized_patch != result.patch:
        result = result.model_copy(update={"patch": normalized_patch})
    execution = StepExecution(result=result)
    created_paths: set[str] = set()
    if result.patch.strip():
        patches, merged_any = _merge_same_path(parse_unified_diff(result.patch))
        budget = check_diff_budget(patches)
        if budget.exceeded and not result.explanation.strip():
            raise ValueError("Large patches require explanation")
        realigned_any = False
        for patch in patches:
            path = jail.resolve(patch.path)
            name = jail.relative(path)
            if any(part.casefold() == ".git" for part in path.relative_to(jail.root).parts):
                raise ValueError("Git metadata cannot be patched")
            if name in execution.before:
                raise ValueError("Duplicate patch path")
            if (patch.old_path is None and path.exists()) or (
                patch.old_path is not None and not path.is_file()
            ):
                raise ValueError(f"Patch source does not match workspace: {name}")
            if patch.old_path is None:
                created_paths.add(name)
            before = path.read_bytes().decode("utf-8") if path.exists() else ""
            if patch.old_path is not None:
                patch.hunks, shifted = _realign_hunks(before, patch.hunks)
                realigned_any = realigned_any or shifted
            try:
                after = apply_hunks(before, patch.hunks)
            except ValueError as exc:
                hint = ""
                if str(exc).startswith("Lệch ngữ cảnh tại dòng "):
                    line_no = int(str(exc).rsplit(" ", 1)[-1])
                    src_lines = before.splitlines()
                    if 1 <= line_no <= len(src_lines):
                        hint = f" (thực tế dòng {line_no}: {src_lines[line_no - 1]!r})"
                raise ValueError(f"{name}: {exc}{hint}") from exc
            if patch.new_path is None and after:
                raise ValueError("Deletion must remove the entire file")
            if baseline_root is not None:
                base_file = baseline_root.resolve() / name
                guard_before = base_file.read_bytes().decode("utf-8") if base_file.is_file() else ""
            else:
                guard_before = before
            guard = validate_file_safety(name, guard_before, None if patch.new_path is None else after)
            if not guard.safe:
                raise ValueError(guard.violation)
            execution.before[name] = file_hash(jail, name)
            execution.after[name] = (
                hashlib.sha256(after.encode("utf-8")).hexdigest()
                if patch.new_path is not None
                else None
            )
        if realigned_any or merged_any:
            execution = execution.model_copy(
                update={"result": execution.result.model_copy(update={"patch": _render_patches(patches)})}
            )
    valid_targets: list[str] = []
    for target in result.test_targets:
        filename = target.split("::", 1)[0]
        if filename.startswith("-") or any(c in target for c in ";&|><$`") or " -" in target:
            raise ValueError("Test targets must be repository paths or pytest node IDs")
        target_path = jail.resolve(filename)
        # Drop nonexistent targets (e.g. planned for a later step) so pytest falls back cleanly
        # instead of burning schema repairs on a valid patch.
        if target_path.exists() or jail.relative(target_path) in created_paths:
            # Node ID trỏ tới test chưa có (thường thuộc bước sau) → chạy cả tệp thay vì để
            # pytest báo "not found" rồi đánh trượt một patch đúng.
            if "::" in target and not _test_defined(target, target_path, result.patch):
                target = filename
            if target not in valid_targets:
                valid_targets.append(target)
    if valid_targets != result.test_targets:
        execution = execution.model_copy(
            update={"result": execution.result.model_copy(update={"test_targets": valid_targets})}
        )
    if result.commands:
        cmd_policy = ToolPolicy(
            {"run_command"},
            workspace_root=jail.root,
            command_allowlist=DEFAULT_COMMAND_ALLOWLIST,
        )
        for cmd in result.commands:
            decision = cmd_policy.preview("run_command", {"command": cmd})
            if decision.effect == PolicyEffect.DENY:
                raise ValueError(
                    f"Command denied by policy ({decision.reason}): {cmd}. "
                    "Remove forbidden commands such as python -c or shell one-liners; "
                    "leave commands empty unless needed."
                )
    return execution


def _run(
    output_model, output_tool, payload, *, llm, jail, tracer, limits, use_ripgrep, validator,
    memory, compact_at_tokens, stop_event, agents_md=None, overview=None,
    retriever: CodebaseRetriever | None = None, rag_hints: str | None = None,
    current_code: str = "",
):
    model_name = getattr(llm, "model", None)
    limits = limits or LoopLimits(max_tokens=model_loop_budget(model_name))
    max_input_tokens = model_input_limit(model_name, CODE_OUTPUT_RETRY_TOKENS)
    if compact_at_tokens is None:
        compact_at_tokens = model_compact_limit(model_name)

    def validate(output, inspected):
        try:
            validator(output, inspected)
        except (PathViolation, OSError, UnicodeError, SyntaxError) as exc:
            raise ValueError(str(exc)) from exc

    tools = (
        qa_registry(jail, retriever, use_ripgrep=use_ripgrep)
        if retriever is not None
        else read_only_registry(jail, use_ripgrep=use_ripgrep)
    )
    prompts = load_messages("uc04.yaml")

    loop = AgentLoop(
        llm=with_output_budget(
            llm, initial=FEATURE_OUTPUT_TOKENS, retry=CODE_OUTPUT_RETRY_TOKENS,
            tracer=tracer, stop=stop_event,
        ),
        tools=tools,
        policy=ToolPolicy(set(tools.names), max_tool_calls=18),
        output_model=output_model,
        output_tool_name=output_tool,
        output_tool_description=prompts["submission_tool"],
        tracer=tracer,
        limits=limits,
        output_validator=validate,
        output_limit_retries=2,
        extra_error_steps=2,
        compact_at_tokens=compact_at_tokens,
        max_input_tokens=max_input_tokens,
        prompt_overrides=prompts,
        action_guard=lambda: check_stop(stop_event),
    )
    tracer.event(
        "feature.agent_budget", phase=output_tool, step_index=payload.get("step_index"),
        max_tokens=loop.limits.max_tokens, compaction_threshold=compact_at_tokens,
    )
    system = "\n\n".join((prompts["common"], prompts[output_tool]))
    if retriever is not None:
        system += (
            "\n\nUse `rag_hints` and `rag_search` to locate related modules and patterns "
            "(rephrase symptoms into technical terms, split by flow, follow call chains) "
            "before verifying with `read_file`."
        )
    agents_text = load_agents_md(jail) if agents_md is None else agents_md
    overview_text = (
        repo_overview(jail, max_lines=120, depth=3, include_symbols=True)
        if overview is None
        else overview
    )
    prompt_parts: list[str] = []
    if agents_text:
        prompt_parts.append(wrap_untrusted(agents_text, label="agents_md"))
    if overview_text:
        prompt_parts.append(wrap_untrusted(overview_text, label="repo_overview"))
    if rag_hints:
        prompt_parts.append(wrap_untrusted(rag_hints, label="rag_hints"))
    prompt_parts.append(
        wrap_untrusted(
            redact_secret_values(json.dumps(payload, ensure_ascii=False)), label="feature_input"
        )
    )
    if current_code:
        prompt_parts.append(current_code)
    if memory:
        prompt_parts.append(
            wrap_untrusted(
                json.dumps([entry.model_dump() for entry in memory], ensure_ascii=False),
                label="repo_memory",
            )
        )
    prompt = "\n".join(prompt_parts)
    request = payload.get("request") or payload.get("task", {}).get("request")
    return loop.run(
        system, prompt,
        context_sources=ContextSources(
            chat=len(redact_secret_values(json.dumps(request, ensure_ascii=False))) if request else 0,
            files=len(agents_text) + len(overview_text) + len(current_code),
        ),
    )


STEP_FILE_MAX_LINES = 250
STEP_CODE_MAX_CHARS = 14_000
CHANGED_REGION_MARGIN = 15


def later_step_files(task: FeatureTask, step_index: int | None) -> set[str]:
    """Tệp chỉ thuộc các bước sau: bước hiện tại không được làm trước việc của chúng."""
    if step_index is None:
        return set()
    current = {_norm(f) for f in task.steps[step_index].files}
    later = {_norm(f) for step in task.steps[step_index + 1 :] for f in step.files}
    return later - current


def _norm(path: str) -> str:
    return path.strip().replace("\\", "/").removeprefix("./")


def _line_count(jail: PathJail, name: str) -> int | None:
    try:
        path = jail.resolve(name)
        if not path.is_file():
            return None
        return len(path.read_bytes().splitlines())
    except (PathViolation, OSError):
        return None


ANCHOR_MAX = 3
ANCHOR_MAX_LINES = 60
_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{2,}")


def _step_text(task: FeatureTask, step_index: int) -> str:
    step = task.steps[step_index]
    parts = [step.name, step.description, task.objective]
    if task.request_json:
        try:
            request = json.loads(task.request_json)
        except ValueError:
            request = {}
        if isinstance(request, dict):
            parts += [str(request.get("title") or ""), str(request.get("body") or "")]
    return "\n".join(parts)


def triage_code_windows_for(task: FeatureTask) -> list[tuple[str, int, int]]:
    """Các khoảng `path:Lx-Ly` UC1 đã đọc, lấy từ dòng gợi ý trong body của yêu cầu."""
    from .bugfixer import TRIAGE_CODE_PREFIX, _TRIAGE_RANGE_RE

    if not task.request_json:
        return []
    try:
        body = str(json.loads(task.request_json).get("body") or "")
    except (ValueError, AttributeError):
        return []
    return [
        (path, int(start), int(end))
        for line in body.splitlines() if line.startswith(TRIAGE_CODE_PREFIX)
        for path, start, end in _TRIAGE_RANGE_RE.findall(line)
    ]


def anchor_windows(jail: PathJail, name: str, text: str) -> list[tuple[str, int, int]]:
    """Vùng quanh hàm/lớp trong tệp mà yêu cầu hoặc bước nhắc tên (vd. "ngay sau `secho`")."""
    if not name.endswith(".py"):
        return []
    try:
        source = jail.resolve(name).read_text(encoding="utf-8")
        tree = ast.parse(source)
    except (PathViolation, OSError, UnicodeError, SyntaxError, ValueError):
        return []
    defs: dict[str, tuple[int, int]] = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            start = min([node.lineno, *(d.lineno for d in node.decorator_list)])
            defs.setdefault(node.name, (start, node.end_lineno or node.lineno))
    windows: list[tuple[str, int, int]] = []
    for ident in dict.fromkeys(_IDENT_RE.findall(text)):
        if ident not in defs:
            continue
        start, end = defs[ident]
        if end - start + 1 > ANCHOR_MAX_LINES:
            # Hàm dài: chữ ký ở đầu và phần cuối (nơi chèn hàm mới ngay sau nó).
            windows += [(name, start, start + 14), (name, end - 19, end + 3)]
        else:
            windows.append((name, max(1, start - 2), end + 3))
        if len(windows) >= ANCHOR_MAX * 2:
            break
    return windows


def load_step_code(
    task: FeatureTask, step_index: int | None, jail: PathJail, earlier_diff: str | None
) -> str:
    """Nạp sẵn mã mới nhất: tệp của bước hiện tại (nếu nhỏ) và vùng các bước trước đã sửa."""
    windows: list[tuple[str, int, int]] = []
    if step_index is not None:
        for name in task.steps[step_index].files:
            total = _line_count(jail, name)
            if total is None:
                continue  # tệp sẽ được tạo mới ở bước này
            if total <= STEP_FILE_MAX_LINES:
                windows.append((name, 1, total))
            else:
                # Tệp lớn: vùng quanh symbol được nhắc tới / UC1 đã đọc, phần import ở đầu
                # và đoạn cuối (nơi thường thêm hàm/test mới).
                windows += anchor_windows(jail, name, _step_text(task, step_index))
                windows += [w for w in triage_code_windows_for(task) if _norm(w[0]) == _norm(name)]
                windows += [(name, 1, 30), (name, total - 59, total)]
    if earlier_diff:
        _changed, lines = extract_diff_targets(earlier_diff)
        windows.extend(changed_code_windows(lines, margin=CHANGED_REGION_MARGIN))
    if not windows:
        return ""
    block, _evidence = load_line_windows(
        jail, windows, max_lines=STEP_FILE_MAX_LINES, max_chars=STEP_CODE_MAX_CHARS,
        label="current_code",
    )
    return block


def plan_feature(
    request,
    *,
    llm: LLMClient,
    jail: PathJail,
    tracer: Tracer,
    limits: LoopLimits | None = None,
    use_ripgrep: bool = True,
    memory: Sequence[MemoryEntry] = (),
    compact_at_tokens: int | None = None,
    stop_event: Event | None = None,
    agents_md: str | None = None,
    overview: str | None = None,
    retriever: CodebaseRetriever | None = None,
    rag_hints: str | None = None,
) -> AgentRun[FeaturePlan]:
    def validate(plan, inspected):
        if any(step.status != StepStatus.TODO for step in plan.steps):
            raise ValueError("New plans must contain only todo steps without execution evidence")

    return _run(
        FeaturePlan,
        "submit_feature_plan",
        {"request": request.model_dump(mode="json")},
        llm=llm,
        jail=jail,
        tracer=tracer,
        limits=limits,
        use_ripgrep=use_ripgrep,
        validator=validate,
        memory=memory,
        compact_at_tokens=compact_at_tokens,
        stop_event=stop_event,
        agents_md=agents_md,
        overview=overview,
        retriever=retriever,
        rag_hints=rag_hints,
    )


def run_feature_step(
    task: FeatureTask,
    step_index: int | None,
    *,
    llm: LLMClient,
    jail: PathJail,
    tracer: Tracer,
    limits: LoopLimits | None = None,
    use_ripgrep: bool = True,
    memory: Sequence[MemoryEntry] = (),
    compact_at_tokens: int | None = None,
    stop_event: Event | None = None,
    previous_test_output: str | None = None,
    workspace_diff: str | None = None,
    earlier_diff: str | None = None,
    agents_md: str | None = None,
    overview: str | None = None,
    retriever: CodebaseRetriever | None = None,
    rag_hints: str | None = None,
    baseline_root: Path | None = None,
) -> AgentRun[FeatureStepResult]:
    summary = task.context_summary
    if step_index is None:
        prompts = load_messages("uc04.yaml")
        context: dict[str, object] = {
            "title": task.title,
            "objective": task.objective,
            "constraints": task.constraints,
            "acceptance_criteria": task.acceptance_criteria,
            **(
                {"context_summary": summary.model_dump(mode="json")}
                if summary is not None
                else {"completed_steps": [s.name for s in task.steps]}
            ),
            "current_step": {
                "name": prompts["regression_repair_name"],
                "description": prompts["regression_repair_description"],
            },
            "later_steps": [],
        }
    elif summary is None:
        context = task.model_dump(
            mode="json", exclude={"context_summary", "request_json", "regression_repair"}
        )
    else:
        step = task.steps[step_index]
        context = {
            "title": task.title,
            "acceptance_criteria": task.acceptance_criteria,
            "context_summary": summary.model_dump(mode="json"),
            "current_step": {
                "name": step.name, "description": step.description, "files": step.files,
            },
            "later_steps": [
                {"name": later.name, "files": later.files}
                for later in task.steps[step_index + 1 :]
            ],
        }
    if task.request_json:
        context["request"] = json.loads(task.request_json)
    payload: dict[str, object] = {"task": context, "step_index": step_index}
    if previous_test_output:
        payload["previous_test_failure"] = previous_test_output[:6_000]
    if workspace_diff:
        payload["workspace_diff"] = workspace_diff[:12_000]
    reserved = later_step_files(task, step_index)
    current_code = load_step_code(task, step_index, jail, earlier_diff)
    if current_code:
        tracer.event("feature.current_code", step_index=step_index, chars=len(current_code))

    def _validate_step(result: FeatureStepResult, _inspected: dict[str, str]) -> None:
        if reserved and result.patch.strip():
            touched = {
                p.path for p in parse_unified_diff(_normalize_feature_patch(result.patch))
            }
            if early := sorted(touched & reserved):
                raise ValueError(
                    "Chỉ sửa tệp của bước hiện tại. Các tệp sau thuộc bước sau và sẽ được "
                    f"làm ở bước đó: {', '.join(early)}. Bỏ chúng khỏi patch."
                )
        if previous_test_output and not result.patch.strip():
            added = re.findall(r"(?m)^\+\s*(?:async\s+)?def\s+(test_\w+)\s*\(", workspace_diff or "")
            failing_added = list(dict.fromkeys(t for t in added if t in previous_test_output))[:5]
            if failing_added:
                names = ", ".join(failing_added)
                raise ValueError(
                    f"Test đang thất bại; hãy gửi unified diff sửa lỗi thay vì patch rỗng. "
                    f"Các test {names} là test do task này thêm, được phép sửa nếu lỗi nằm ở chính test "
                    f"(sai fixture/giả định API); chỉ test của repo gốc mới không được sửa."
                )
            raise ValueError(
                "Test đang thất bại; hãy gửi unified diff sửa lỗi thay vì patch rỗng "
                "(test do task này thêm trong workspace_diff được phép sửa nếu lỗi nằm ở chính test)."
            )
        prepare_step(result, jail, baseline_root=baseline_root)

    return _run(
        FeatureStepResult,
        "submit_feature_step",
        payload,
        llm=llm,
        jail=jail,
        tracer=tracer,
        limits=limits,
        use_ripgrep=use_ripgrep,
        validator=_validate_step,
        current_code=current_code,
        memory=memory,
        compact_at_tokens=compact_at_tokens,
        stop_event=stop_event,
        agents_md=agents_md,
        overview=overview,
        retriever=retriever,
        rag_hints=rag_hints,
    )

