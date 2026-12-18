"""Project durable UC-04 state into a compact context for the feature agent."""

from __future__ import annotations

import json
from dataclasses import dataclass

from harness.safety import redact_secret_values
from harness.schemas.feature import FeatureTask, StepStatus, TaskStatus
from harness.schemas.memory import ContextSummary


@dataclass(frozen=True)
class CompactionPolicy:
    max_steps: int = 10
    max_history_entries: int = 30
    max_chars: int = 24_000

    def __post_init__(self) -> None:
        if min(self.max_steps, self.max_history_entries, self.max_chars) < 1:
            raise ValueError("Compaction thresholds must be positive")


def compact_task(
    task: FeatureTask,
    history: list[dict],
    policy: CompactionPolicy | None = None,
) -> ContextSummary | None:
    """Summarize when a threshold is exceeded, refreshing an existing summary on resume."""
    policy = policy or CompactionPolicy()
    if (
        task.context_summary is None
        and len(task.steps) <= policy.max_steps
        and len(history) <= policy.max_history_entries
        and len(task.model_dump_json(exclude={"context_summary"}))
        + len(json.dumps(history, ensure_ascii=False))
        <= policy.max_chars
    ):
        return None

    completed = []
    next_step = None
    risks = []
    for index, step in enumerate(task.steps, start=1):
        label = f"{index}. {step.name}"
        if step.status == StepStatus.DONE:
            if step.execution:
                note = redact_secret_values(step.execution.result.summary)
                label += f" — {note[:500]}"
            completed.append(label)
            continue
        if next_step is None:
            next_step = f"Step {label} ({step.status.value})"
        if step.status == StepStatus.FAILED:
            risks.append(f"Step {label} needs a retry.")
        elif step.execution and not step.execution.tests_passed:
            risks.append(f"Step {label} still needs passing checks.")

    if task.status == TaskStatus.DONE:
        next_step = "Task complete."
    elif next_step is None:
        risks.append("Final regression checks are pending.")
        next_step = "Run final regression checks."
    return ContextSummary(
        goal=task.objective,
        constraints=[constraint for constraint in task.constraints if constraint.strip()],
        completed_steps=completed,
        current_state=f"{task.status.value}: {len(completed)}/{len(task.steps)} steps complete.",
        open_risks=risks,
        next_step=next_step,
    )
