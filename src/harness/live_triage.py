"""Run one real UC1 issue locally: python -m harness.live_triage --help."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from pydantic import ValidationError

from harness.llm import LLMConfigError, create_llm_client, llm_configuration
from harness.safety import PathJail, redact_secret_values
from harness.schemas import IssueInput
from harness.tracing import Tracer
from harness.workflows import TriageDeps, run_triage
from harness.test_repo import prepare_repository, install_repo_guard


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Chạy một issue UC1 với model thật đã cấu hình.")
    parser.add_argument(
        "--repo",
        type=Path,
        help="Repository chỉ đọc; mặc định repo thử nghiệm được chuẩn bị tự động.",
    )
    parser.add_argument("--issue", type=Path, required=True, help="JSON chứa title và body.")
    parser.add_argument("--traces", type=Path, default=Path("runs/live-uc1"))
    args = parser.parse_args(argv)
    try:
        if args.repo is None:
            install_repo_guard(Path.cwd())
            args.repo = prepare_repository()
        if not args.repo.is_dir():
            raise ValueError("Repository không tồn tại. Clone repo hoặc kiểm tra --repo.")
        issue = IssueInput.model_validate_json(args.issue.read_text(encoding="utf-8"))
        issue = IssueInput(
            title=redact_secret_values(issue.title), body=redact_secret_values(issue.body)
        )
        client = create_llm_client()
    except (OSError, ValueError, RuntimeError, ValidationError, LLMConfigError) as exc:
        # Validation errors can echo the user's original issue, so report setup errors separately.
        detail = (
            "File issue phải là JSON hợp lệ với title không rỗng và body dạng chuỗi."
            if isinstance(exc, ValidationError)
            else str(exc)
        )
        parser.exit(2, f"Cấu hình không hợp lệ: {detail}\n")
    tracer = Tracer.to_dir(args.traces)
    outcome = run_triage(issue, TriageDeps(client, PathJail(args.repo), tracer))
    report = {
        **llm_configuration(),
        "run_id": outcome.run_id,
        "status": outcome.status,
        "route": outcome.route,
        "ticket": outcome.ticket.model_dump() if outcome.ticket else None,
        "questions": outcome.questions,
        "handoff_to": outcome.handoff_to,
        "trace_path": str(outcome.trace_path),
        "totals": asdict(outcome.totals),
        "error": outcome.error,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 1 if outcome.status == "error" else 0


if __name__ == "__main__":
    raise SystemExit(main())

