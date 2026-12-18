import pytest

from harness.llm import FakeLLM
from harness.schemas.feature import TaskStatus
from harness.workflows import run_feature
from test_feature_workflow import (
    REQUEST,
    make_deps,
    make_repo,
    passed_runner,
    plan_reply,
    step_reply,
)
from test_review_workflow import review_reply, revision_reply


def test_feature_publishes_only_revised_approved_diff_and_resumes(tmp_path):
    repo = make_repo(tmp_path)
    deps = make_deps(
        repo, tmp_path, [plan_reply(1), step_reply(0), revision_reply("count = 1", "count = 2")]
    )
    deps.review_llm = FakeLLM([review_reply("request_changes"), review_reply()])
    out = run_feature(REQUEST, deps, task_id="review")
    assert out.status == "success", out.message
    assert "+count = 2" in out.diff and "+count = 1" not in out.diff
    assert out.task.status == TaskStatus.DONE
    assert "Use the required value" in deps.llm.calls[-1].messages[1].content
    assert "review.revision_verified" in deps.tracer.kinds()
    deps.store.close()

    resumed = make_deps(repo, tmp_path, [])
    resumed.review_llm = FakeLLM([])
    same = run_feature(None, resumed, task_id="review")
    assert same.status == "success" and same.diff == out.diff
    assert not resumed.review_llm.calls
    resumed.store.close()


def test_feature_review_escalation_is_durable_and_withholds_diff(tmp_path):
    repo = make_repo(tmp_path)
    deps = make_deps(
        repo,
        tmp_path,
        [
            plan_reply(1),
            step_reply(0),
            revision_reply("count = 1", "count = 2"),
            revision_reply("count = 2", "count = 3"),
        ],
    )
    deps.review_llm = FakeLLM([review_reply("request_changes")] * 3)
    out = run_feature(REQUEST, deps, task_id="review")
    assert out.status == "awaiting_review_decision", out.message
    assert not out.diff and out.task.status == TaskStatus.DOING
    assert out.review.report.findings[0].file == "counter.py"
    deps.store.close()

    resumed = make_deps(repo, tmp_path, [])
    resumed.review_llm = FakeLLM([])
    again = run_feature(None, resumed, task_id="review")
    assert again.status == out.status and again.message == out.message and not again.diff
    assert not resumed.review_llm.calls and not resumed.llm.calls
    resumed.store.close()


def test_feature_resumes_a_review_revision_applied_before_interruption(tmp_path):
    repo = make_repo(tmp_path)

    def interrupt(**kwargs):
        if (kwargs["root"] / "counter.py").read_bytes() == b"count = 2\n":
            raise KeyboardInterrupt
        return passed_runner(**kwargs)

    deps = make_deps(
        repo,
        tmp_path,
        [
            plan_reply(1),
            step_reply(0),
            revision_reply("count = 1", "count = 2"),
        ],
        interrupt,
    )
    deps.review_llm = FakeLLM([review_reply("request_changes")])
    with pytest.raises(KeyboardInterrupt):
        run_feature(REQUEST, deps, task_id="review")
    saved = deps.store.get_task("review").review
    assert len(saved.revisions) == 1 and not saved.revisions[0].tests_passed
    deps.store.close()

    resumed = make_deps(repo, tmp_path, [])
    out = run_feature(None, resumed, task_id="review")
    assert out.status == "success", out.message
    assert "+count = 2" in out.diff and not resumed.llm.calls
    resumed.store.close()
