from types import SimpleNamespace

import pytest

from harness.llm import FakeLLM, reply_tools, tool_call
from harness.safety import PathJail
from harness.tracing import Tracer
from harness.workflows import ReviewDeps, run_review


def review_reply(verdict="approve", *, file="counter.py", line=1):
    findings = (
        []
        if verdict == "approve"
        else [
            {
                "file": file,
                "line": line,
                "severity": "high",
                "rule": "logic",
                "message": "Use the required value",
                "suggestion": "Fix value",
            }
        ]
    )
    return reply_tools(
        tool_call("submit_review", verdict=verdict, summary="Reviewed", findings=findings)
    )


def approving_reviewer():
    return FakeLLM([review_reply()])


def revision_reply(old, new, name="counter.py"):
    diff = f"--- a/{name}\n+++ b/{name}\n@@ -1 +1 @@\n-{old}\n+{new}\n"
    return reply_tools(tool_call("submit_review_revision", summary="Fixed finding", patch=diff))


def candidate(value):
    return f"--- a/counter.py\n+++ b/counter.py\n@@ -1 +1 @@\n-count = 0\n+count = {value}\n"


def test_approved_diff_is_returned_and_usage_counts(tmp_path):
    from harness.llm import Pricing

    workspace = SimpleNamespace(jail=PathJail(tmp_path))
    tracer = Tracer()
    llm = FakeLLM([review_reply()], pricing=Pricing(1, 2))
    out = run_review(workspace, candidate(1), "Tests passed", ReviewDeps(llm, tracer))
    assert out.status == "approved" and out.diff == candidate(1)
    assert "Tests passed" in llm.calls[0].messages[1].content
    assert tracer.totals().input_tokens == 100
    assert tracer.totals().cost_usd == pytest.approx(0.00014)


@pytest.mark.parametrize("approve_last", [False, True])
def test_revisions_are_reviewed_and_limited_to_two(tmp_path, approve_last):
    tracer = Tracer()
    llm = FakeLLM(
        [
            review_reply("request_changes"),
            review_reply("request_changes"),
            review_reply("approve" if approve_last else "request_changes"),
        ]
    )
    calls = []

    def revise(report, revision):
        calls.append((report.findings[0].file, revision))
        return candidate(revision + 1), f"Verified revision {revision}"

    out = run_review(
        SimpleNamespace(jail=PathJail(tmp_path)),
        candidate(1),
        "Ran tests",
        ReviewDeps(llm, tracer),
        revise=revise,
    )
    assert calls == [("counter.py", 1), ("counter.py", 2)]
    assert "+count = 3" in llm.calls[-1].messages[1].content
    assert "Verified revision 2" in llm.calls[-1].messages[1].content
    assert out.status == ("approved" if approve_last else "awaiting_review_decision")
    assert out.diff == (candidate(3) if approve_last else "")
    kinds = [
        event["kind"]
        for event in tracer.events
        if event["kind"]
        in {
            "review.verdict",
            "review.coder.start",
            "review.escalated",
        }
    ]
    assert kinds[:5] == [
        "review.verdict",
        "review.coder.start",
        "review.verdict",
        "review.coder.start",
        "review.verdict",
    ]
    if not approve_last:
        assert kinds[-1] == "review.escalated" and "counter.py:1" in out.message


@pytest.mark.parametrize("file,line", [("other.py", 1), ("counter.py", 2)])
def test_invalid_location_requires_repair_and_never_hands_off(tmp_path, file, line):
    workspace = SimpleNamespace(jail=PathJail(tmp_path))
    invalid = review_reply("request_changes", file=file, line=line)
    retry = FakeLLM([invalid, review_reply()])
    assert run_review(workspace, candidate(1), "", ReviewDeps(retry, Tracer())).status == "approved"
    llm = FakeLLM([invalid] * 3)
    out = run_review(workspace, candidate(1), "", ReviewDeps(llm, Tracer()))
    assert out.status == "error" and not out.diff
    assert len(llm.calls) == 3
