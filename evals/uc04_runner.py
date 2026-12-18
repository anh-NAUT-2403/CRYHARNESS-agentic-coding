"""Run the UC-04 eval cases and persist traces plus a graded JSON report.

Live mode uses the configured OpenAI/OpenRouter client and the hardened sandbox runner.
``--offline`` uses fixed, local fixture responses and a host pytest runner; it is intended
only for deterministic harness checks against the repository-owned fixtures.
"""

from __future__ import annotations

import argparse
import difflib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
import xml.etree.ElementTree as ET
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from evals.graders.uc04_grader import UC04Grader
from harness.llm import (
    FakeLLM,
    OpenAIClient,
    OpenRouterClient,
    create_llm_client,
    reply_tools,
    tool_call,
)
from harness.safety import redact_secret_values
from harness.sandbox.runner import TestCaseResult, TestReport, run_pytest
from harness.schemas.issue import IssueInput
from harness.schemas.memory import MemoryEntry
from harness.state import FeatureStore
from harness.state.compaction import CompactionPolicy
from harness.state.memory_store import RepoMemory
from harness.tracing import Tracer
from harness.workflows import FeatureDeps, run_feature

ROOT = Path(__file__).resolve().parents[1]
CASES_FILE = ROOT / "evals" / "cases" / "uc04" / "cases.yaml"
FEATURE_ROOT = ROOT / "evals" / "issues" / "features"
REPORT_DIR = ROOT / "evals" / "reports" / "uc04"
SAMPLE_TRACE_DIR = ROOT / "traces_sample" / "uc04"


class ControlledInterruption(BaseException):
    """Test-only process stop raised after a durable step completion."""


def _load_meta(feature_id: str, feature_root: Path) -> tuple[dict[str, Any], Path]:
    if not feature_id.replace("-", "").isalnum():
        raise ValueError(f"Invalid feature id: {feature_id}")
    feature_dir = (feature_root / feature_id).resolve()
    if feature_dir.parent != feature_root.resolve():
        raise ValueError(f"Feature path escapes fixture root: {feature_id}")
    with (feature_dir / "meta.yaml").open(encoding="utf-8") as stream:
        meta = yaml.safe_load(stream) or {}
    repo = (feature_dir / "repo").resolve()
    hidden = (feature_dir / "hidden_tests").resolve()
    if not repo.is_dir() or not hidden.is_dir():
        raise FileNotFoundError(f"Feature fixture is incomplete: {feature_id}")
    if hidden.is_relative_to(repo):
        raise ValueError("Hidden tests must be outside the agent's source repository")
    return meta, feature_dir


def _offline_llm(
    feature_dir: Path,
    request: IssueInput | None,
    *,
    first_step: int,
    step_count: int,
    compact: bool,
) -> FakeLLM:
    edits = yaml.safe_load((feature_dir / "offline_steps.yaml").read_text(encoding="utf-8"))
    if len(edits) != step_count:
        raise ValueError("Offline fixture patch count must match the planned number of steps")
    script = []
    if request is not None:
        script.append(
            reply_tools(
                tool_call(
                    "submit_feature_plan",
                    objective=request.title,
                    constraints=["Preserve the existing public helper and smoke test."],
                    acceptance_criteria=["The API and CLI meet the behavior stated in the issue."],
                    steps=[
                        {"name": f"Update {path}", "description": f"Implement and verify {path}."}
                        for path in edits
                    ],
                )
            )
        )
    if compact and request is not None:
        def summarize_readme(messages):
            history = json.loads(messages[1].content.splitlines()[-2])
            (index, readme), = history.items()
            assert "string conversion at the command boundary" in readme["result"]
            return reply_tools(tool_call(
                "submit_context_summary",
                summaries={index: "README.md: keep string conversion at the command boundary."},
            ))

        script.extend([reply_tools(tool_call("read_file", path="README.md")), summarize_readme])

    def proposal(index: int, path: str, final: str):
        def respond(messages):
            prompt = messages[1].content
            if f'"step_index": {index}' not in prompt:
                raise ValueError(f"Offline fixture expected workflow step {index}")
            if compact and index == 0 and not any(
                message.role == "tool"
                and "<untrusted_tool_summary_" in message.content
                and "string conversion at the command boundary" in message.content
                for message in messages
            ):
                raise ValueError("Offline compaction lost the README evidence")
            initial = feature_dir / "repo" / path
            old = initial.read_text(encoding="utf-8") if initial.is_file() else ""
            suffix = "!" if "New greetings end with an exclamation mark." in prompt else ""
            patch = "".join(
                difflib.unified_diff(
                    old.splitlines(keepends=True),
                    final.replace("{greeting_suffix}", suffix).splitlines(keepends=True),
                    fromfile=f"a/{path}" if initial.is_file() else "/dev/null",
                    tofile=f"b/{path}",
                )
            )
            return reply_tools(
                tool_call(
                    "submit_feature_step",
                    summary=f"Update {path}.",
                    patch=patch,
                )
            )

        return respond

    for index, (path, final) in enumerate(edits.items()):
        if index >= first_step:
            script.append(proposal(index, path, final))
    script.append(
        reply_tools(tool_call("submit_review", verdict="approve", summary="Offline fixture"))
    )
    return FakeLLM(script)


def _local_pytest_runner(
    *,
    root: str | Path,
    targets: list[str] | None = None,
    timeout_seconds: float = 120.0,
    **_kwargs,
) -> TestReport:
    """Run trusted built-in offline fixtures without Docker and parse JUnit results."""
    root_path = Path(root).resolve()
    with tempfile.TemporaryDirectory(prefix="uc04-junit-") as temp_dir:
        junit_path = Path(temp_dir) / "results.xml"
        command = [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-o",
            "addopts=",
            "--basetemp",
            str(Path(temp_dir) / "pytest-temp"),
            "--junitxml",
            str(junit_path),
        ]
        command.extend(targets or [])
        try:
            process = subprocess.run(
                command,
                cwd=root_path,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return TestReport(
                exit_code=1,
                timed_out=True,
                error_message=f"Offline fixture tests exceeded {timeout_seconds} seconds",
            )
        except OSError as exc:
            return TestReport(exit_code=1, error_message=f"Could not start pytest: {exc}")
        if not junit_path.exists():
            return TestReport(
                exit_code=process.returncode,
                error_message=(process.stderr or process.stdout)[-2000:]
                or "pytest did not write JUnit output",
            )
        root_xml = ET.parse(junit_path).getroot()
        test_results = []
        for testcase in root_xml.iter("testcase"):
            node_id = "::".join(
                value
                for value in (
                    testcase.attrib.get("classname"),
                    testcase.attrib.get("name"),
                )
                if value
            )
            if testcase.find("failure") is not None:
                status = "failed"
                detail = testcase.findtext("failure", default="")
            elif testcase.find("error") is not None:
                status = "error"
                detail = testcase.findtext("error", default="")
            elif testcase.find("skipped") is not None:
                status = "skipped"
                detail = testcase.findtext("skipped", default="")
            else:
                status = "passed"
                detail = ""
            test_results.append(
                TestCaseResult(
                    node_id=node_id,
                    status=status,
                    duration=float(testcase.attrib.get("time", 0.0)),
                    message=detail[-1000:],
                )
            )
        passed = sum(test.status == "passed" for test in test_results)
        failed = sum(test.status == "failed" for test in test_results)
        errors = sum(test.status == "error" for test in test_results)
        skipped = sum(test.status == "skipped" for test in test_results)
        return TestReport(
            passed=passed,
            failed=failed,
            error=errors,
            skipped=skipped,
            total=len(test_results),
            tests=test_results,
            exit_code=process.returncode,
            stdout=process.stdout[-4000:],
            stderr=process.stderr[-2000:],
        )


def _live_llm(api_key: str | None, model: str | None, base_url: str | None):
    if not any((api_key, model, base_url)):
        return create_llm_client(env_file=ROOT / ".env", timeout=180)
    provider = os.environ.get("LLM_PROVIDER", "").strip().lower()
    if base_url and "openrouter" in base_url.lower():
        provider = "openrouter"
    elif not provider and (api_key or "").startswith("sk-or-"):
        provider = "openrouter"
    elif not provider and os.environ.get("OPENROUTER_API_KEY"):
        provider = "openrouter"
    provider = provider or "openai"
    if provider not in {"openai", "openrouter"}:
        raise ValueError("UC-04 eval supports OPENAI or OPENROUTER providers")
    key = api_key or os.environ.get(
        "OPENROUTER_API_KEY" if provider == "openrouter" else "OPENAI_API_KEY"
    )
    chosen_model = model or os.environ.get(
        "OPENROUTER_MODEL" if provider == "openrouter" else "OPENAI_MODEL"
    )
    if not key or not chosen_model:
        raise ValueError(
            "Live UC-04 eval needs an API key and model. Set LLM_PROVIDER, OPENAI_API_KEY/"
            "OPENROUTER_API_KEY and the matching *_MODEL, or use --offline."
        )
    client_type = OpenRouterClient if provider == "openrouter" else OpenAIClient
    if base_url:
        import openai

        client = openai.OpenAI(api_key=key, base_url=base_url, timeout=180)
        return client_type(api_key=key, model=chosen_model, timeout=180, client=client)
    return client_type(api_key=key, model=chosen_model, timeout=180)


def _grade_hidden_tests(hidden_dir: Path, workspace: Path, runner_fn) -> dict[str, Any]:
    destination = workspace / f"__eval_{hidden_dir.name}"
    if destination.exists():
        raise FileExistsError("Hidden-test destination already exists in task workspace")
    test_files = sorted(hidden_dir.glob("test_*.py"))
    if not test_files:
        raise FileNotFoundError(f"No hidden acceptance tests in {hidden_dir}")
    destination.mkdir(parents=True)
    for source in test_files:
        shutil.copy2(source, destination / source.name)
    targets = [f"{destination.name}/{source.name}" for source in test_files]
    report = runner_fn(root=workspace, targets=targets, timeout_seconds=120.0,
                       raise_on_target_error=False)
    return {
        "passed": report.is_success and report.passed == report.total > 0,
        "total": report.total,
        "passed_count": report.passed,
        "failed": report.failed,
        "skipped": report.skipped,
        "error": report.error_message,
        "targets": targets,
    }


def _attempt_run(
    *,
    request: IssueInput | None,
    deps: FeatureDeps,
    task_id: str,
    attempt: int,
    interrupt_after_steps: int | None,
):
    original_event = deps.tracer.event
    if interrupt_after_steps is not None:
        def event_then_stop(kind: str, **data: Any):
            result = original_event(kind, **data)
            if kind == "feature.step.done" and data["step_index"] + 1 == interrupt_after_steps:
                raise ControlledInterruption(
                    f"Evaluation stopped after {interrupt_after_steps} completed steps"
                )
            return result

        deps.tracer.event = event_then_stop  # type: ignore[method-assign]
    tracer = deps.tracer
    started = time.perf_counter()
    try:
        outcome = run_feature(request, deps, task_id=task_id)
        status = outcome.status
        task = outcome.task
        message = outcome.message
    except ControlledInterruption as exc:
        task = deps.store.get_task(task_id)
        status = "controlled_stop"
        message = str(exc)
        tracer.event(
            "eval.controlled_stop",
            task_id=task_id,
            attempt=attempt,
            completed_steps=sum(step.status.value == "done" for step in task.steps),
        )
    finally:
        if interrupt_after_steps is not None:
            deps.tracer.event = original_event  # type: ignore[method-assign]
    return {
        "attempt": attempt,
        "process_id": os.getpid(),
        "status": status,
        "message": message,
        "duration_seconds": round(time.perf_counter() - started, 4),
        "task": task.model_dump(mode="json") if task else None,
        "events": [dict(event) for event in tracer.events],
        "trace_path": str(tracer.path) if tracer.path else None,
    }


def _run_worker(
    case: dict[str, Any],
    *,
    mode: str,
    provider_options: dict[str, Any],
    case_root: str,
    trace_dir: str,
    task_id: str,
    attempt: int,
    stop_after: int | None,
    feature_root: str | None = None,
) -> dict[str, Any]:
    meta, feature_dir = _load_meta(
        case["feature_id"], Path(feature_root) if feature_root else FEATURE_ROOT
    )
    repo = feature_dir / "repo"
    state = Path(case_root)
    compact = case["scenario"] == "compaction"
    request = None
    if attempt == 1:
        body = (feature_dir / "issue.md").read_text(encoding="utf-8")
        body += f"\n\nEvaluation planning requirement: use exactly {case['plan_steps']} steps."
        if compact:
            body += " Read README.md with read_file during step 1 before proposing a patch."
        request = IssueInput(title=meta["title"], body=body)

    with FeatureStore(state / "feature_tasks.sqlite3") as store:
        first_step = 0 if request else sum(
            step.status.value == "done" for step in store.get_task(task_id).steps
        )
        llm = (
            _offline_llm(feature_dir, request, first_step=first_step,
                         step_count=case["plan_steps"], compact=compact)
            if mode == "offline"
            else _live_llm(**provider_options)
        )
        convention = case.get("memory", {}).get("convention")
        memory_seen = False
        if convention:
            complete = llm.complete

            def record_complete(messages, tools=None):
                nonlocal memory_seen
                memory_seen |= any(convention in str(message.content) for message in messages)
                return complete(messages, tools)

            # Keep the concrete client so FeatureDeps still selects its provider profile.
            llm.complete = record_complete

        tracer = Tracer.to_dir(
            trace_dir, run_id=f"{case['id']}-attempt-{attempt}-{uuid.uuid4().hex[:6]}"
        )
        tracer.event("eval.attempt", task_id=task_id, attempt=attempt, process_id=os.getpid())
        deps = FeatureDeps(
            llm=llm,
            repo_src=repo,
            tracer=tracer,
            store=store,
            workspace_dir=state / "workspaces",
            compaction_policy=CompactionPolicy(**case.get("compaction_policy", {})),
            memory_db_path=state / "repo_memory.sqlite3",
            compact_at_tokens=1 if compact else None,
            runner_fn=_local_pytest_runner if mode == "offline" else run_pytest,
        )
        result = _attempt_run(
            request=request, deps=deps, task_id=task_id, attempt=attempt,
            interrupt_after_steps=stop_after,
        )
    result["memory_prompt_contains_convention"] = memory_seen
    return result


def _run_case(
    case: dict[str, Any],
    *,
    mode: str,
    provider_options: dict[str, Any],
    runner_fn,
    trace_dir: Path,
    feature_root: Path | None = None,
) -> dict[str, Any]:
    feature_id = case["feature_id"]
    feature_root = (feature_root or FEATURE_ROOT).resolve()
    _, feature_dir = _load_meta(feature_id, feature_root)
    task_id = f"{case['id']}-{uuid.uuid4().hex[:8]}"
    attempts = []
    acceptance = {"passed": False}
    memory_acceptance = {"passed": False}
    stops = case.get("stop_after_steps", [])
    memory = case.get("memory")

    with tempfile.TemporaryDirectory(prefix="uc04-case-") as temp:
        if memory:
            RepoMemory(feature_dir / "repo", Path(temp) / "repo_memory.sqlite3").remember(
                MemoryEntry(**memory)
            )

        for attempt, stop_after in enumerate([*stops, None], start=1):
            worker_args = {
                "case": case, "mode": mode, "provider_options": provider_options,
                "case_root": temp, "trace_dir": str(trace_dir.resolve()),
                "task_id": task_id, "attempt": attempt, "stop_after": stop_after,
                "feature_root": str(feature_root),
            }
            worker = subprocess.run(
                [sys.executable, "-X", "utf8", "-m", "evals.uc04_runner", "--worker"],
                input=json.dumps(worker_args),
                cwd=ROOT,
                capture_output=True,
                encoding="utf-8",
                check=False,
            )
            if worker.returncode:
                raise RuntimeError(
                    f"UC-04 attempt {attempt} exited with code {worker.returncode}: "
                    f"{redact_secret_values(worker.stderr[-2000:].strip())}"
                )
            final = json.loads(worker.stdout)
            attempts.append(final)
            if stop_after is None or final["status"] != "controlled_stop":
                break

        if final["status"] == "success" and final["task"]:
            workspace = Path(final["task"]["workspace_path"])
            for event_kind, test_dir, result in (
                ("eval.acceptance", "hidden_tests", acceptance),
                ("eval.memory_acceptance", "memory_tests", memory_acceptance),
            ):
                if test_dir == "memory_tests" and not memory:
                    continue
                try:
                    result.update(_grade_hidden_tests(feature_dir / test_dir, workspace, runner_fn))
                except Exception as exc:
                    result["error"] = redact_secret_values(f"{type(exc).__name__}: {exc}")
                trace_path = Path(final["trace_path"])
                event = {
                    "run_id": trace_path.stem,
                    "seq": final["events"][-1]["seq"] + 1,
                    "ts": datetime.now(UTC).isoformat(timespec="milliseconds"),
                    "kind": event_kind,
                    **result,
                }
                final["events"].append(event)
                with trace_path.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(event, ensure_ascii=False) + "\n")

    return {
        "case_id": case["id"],
        "feature_id": feature_id,
        "scenario": case["scenario"],
        "status": final["status"],
        "task_id": task_id,
        "task": final["task"],
        "attempts": attempts,
        "acceptance": acceptance,
        "memory_acceptance": memory_acceptance,
        "memory_prompt_contains_convention": any(
            attempt["memory_prompt_contains_convention"] for attempt in attempts
        ),
        "controlled_stops": sum(attempt["status"] == "controlled_stop" for attempt in attempts),
        "duration_seconds": round(sum(attempt["duration_seconds"] for attempt in attempts), 4),
        "mode": mode,
    }


def run_suite(
    *,
    mode: str = "live",
    api_key: str | None = None,
    model: str | None = None,
    base_url: str | None = None,
    output_path: str | Path | None = None,
    save_sample_traces: bool = False,
    cases_file: str | Path | None = None,
    feature_root: str | Path | None = None,
    report_dir: str | Path | None = None,
) -> dict[str, Any]:
    if mode not in {"live", "offline"}:
        raise ValueError("mode must be 'live' or 'offline'")
    grader = UC04Grader(cases_file or CASES_FILE)
    fixtures = Path(feature_root or FEATURE_ROOT).resolve()
    reports = Path(report_dir or REPORT_DIR).resolve()
    trace_dir = reports / "traces"
    trace_dir.mkdir(parents=True, exist_ok=True)
    runner_fn = run_pytest if mode == "live" else _local_pytest_runner
    preflight_error = None
    if mode == "live":
        try:
            smoke_meta, smoke_dir = _load_meta(grader.cases[0]["feature_id"], fixtures)
            preflight = runner_fn(
                root=smoke_dir / "repo",
                targets=[smoke_meta.get("smoke_test", "tests/test_smoke.py")],
                timeout_seconds=120.0,
                raise_on_target_error=False,
            )
            if not preflight.is_success:
                preflight_error = preflight.error_message or (
                    "Sandbox preflight failed "
                    f"(exit_code={preflight.exit_code}, failed={preflight.failed}, "
                    f"errors={preflight.error})."
                )
        except Exception as exc:
            preflight_error = f"{type(exc).__name__}: {exc}"
    provider_options = {"api_key": api_key, "model": model, "base_url": base_url}
    executions = {}
    for case in grader.cases:
        if preflight_error:
            print(f"[UC-04] BLOCKED {case['id']} — live sandbox preflight failed")
            executions[case["id"]] = {
                "case_id": case["id"],
                "feature_id": case["feature_id"],
                "scenario": case.get("scenario", ""),
                "status": "blocked",
                "task": None,
                "attempts": [],
                "acceptance": {"passed": False, "error": preflight_error},
                "controlled_stops": 0,
                "mode": mode,
            }
            continue
        print(f"[UC-04] {case['id']} — {case['title']}")
        try:
            executions[case["id"]] = _run_case(
                case,
                mode=mode,
                provider_options=provider_options if mode == "live" else {},
                runner_fn=runner_fn,
                trace_dir=trace_dir,
                feature_root=fixtures,
            )
        except Exception as exc:
            executions[case["id"]] = {
                "case_id": case["id"],
                "feature_id": case.get("feature_id", "unknown"),
                "scenario": case.get("scenario", ""),
                "status": "error",
                "task": None,
                "attempts": [],
                "acceptance": {"passed": False, "error": f"{type(exc).__name__}: {exc}"},
                "controlled_stops": 0,
                "mode": mode,
            }
    graded = grader.grade(executions)
    if preflight_error:
        graded["status"] = "BLOCKED"
        graded["environment_blocker"] = {
            "stage": "sandbox_preflight",
            "message": preflight_error,
        }
    graded["mode"] = mode
    graded["generated_at"] = datetime.now(UTC).isoformat(timespec="seconds")
    graded["case_executions"] = executions
    timestamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    path = Path(output_path) if output_path else reports / f"uc04-{timestamp}.json"
    if not path.is_absolute():
        path = ROOT / path
    path.parent.mkdir(parents=True, exist_ok=True)
    graded["report_path"] = str(path)
    payload = json.dumps(graded, ensure_ascii=False, indent=2, default=str)
    temp_path = path.with_suffix(path.suffix + ".tmp")
    temp_path.write_text(payload + "\n", encoding="utf-8")
    temp_path.replace(path)
    latest = reports / "latest.json"
    latest.write_text(payload + "\n", encoding="utf-8")
    if fixtures == FEATURE_ROOT.resolve() and (save_sample_traces or mode == "offline"):
        _save_sample_trace(executions, "uc04_feature01_end_to_end", "success.jsonl")
        _save_sample_trace(executions, "uc04_feature02_resume_once", "resume.jsonl")
    print(
        "UC-04 status={status} | cases={passed_cases}/{total_cases} | "
        "acceptance={acceptance_features_passed}/{acceptance_features_total} features | "
        "regression={regression_pass_rate:.0%} | controlled stops={controlled_stops}".format(
            **graded,
            **graded["summary_metrics"],
        )
    )
    print(f"Report: {path}")
    return graded


def _save_sample_trace(
    executions: dict[str, dict[str, Any]], case_id: str, filename: str
) -> None:
    execution = executions.get(case_id)
    if not execution:
        return
    events = [
        event
        for attempt in execution.get("attempts", [])
        for event in attempt.get("events", [])
    ]
    if not events:
        return
    SAMPLE_TRACE_DIR.mkdir(parents=True, exist_ok=True)
    destination = SAMPLE_TRACE_DIR / filename
    destination.write_text(
        "".join(json.dumps(event, ensure_ascii=False, default=str) + "\n" for event in events),
        encoding="utf-8",
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run UC-04 feature workflow evaluations")
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Use deterministic built-in fixture scripts",
    )
    parser.add_argument("--api-key", default=None, help="Provider API key for live evaluation")
    parser.add_argument("--model", default=None, help="OpenAI/OpenRouter model for live evaluation")
    parser.add_argument("--base-url", default=None, help="Optional compatible API endpoint")
    parser.add_argument("--output", default=None, help="Optional JSON report path")
    parser.add_argument("--cases-file", type=Path, help="YAML definition of the case suite")
    parser.add_argument("--feature-root", type=Path, help="Directory containing feature fixtures")
    parser.add_argument("--report-dir", type=Path, help="Directory for reports and traces")
    parser.add_argument("--save-sample-traces", action="store_true")
    args = parser.parse_args(argv)
    try:
        result = run_suite(
            mode="offline" if args.offline else "live",
            api_key=args.api_key,
            model=args.model,
            base_url=args.base_url,
            output_path=args.output,
            save_sample_traces=args.save_sample_traces,
            cases_file=args.cases_file,
            feature_root=args.feature_root,
            report_dir=args.report_dir,
        )
    except Exception as exc:
        print(f"[UC-04 ERROR] {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    return 0 if result["status"] == "PASS" else 2 if result["status"] == "BLOCKED" else 1


if __name__ == "__main__":
    if sys.argv[1:] == ["--worker"]:
        print(json.dumps(_run_worker(**json.load(sys.stdin)), ensure_ascii=True))
    else:
        sys.stdout.reconfigure(encoding="utf-8")
        raise SystemExit(main())
