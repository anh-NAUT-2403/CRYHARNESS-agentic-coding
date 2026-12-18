import pytest

from harness.llm import FakeLLM, reply_tools, tool_call
from test_bugfix_workflow import iteration, report, reproduction, run
from test_bugfix_workflow import repo as repo
from test_review_workflow import review_reply


@pytest.mark.parametrize("revision_passes", [True, False])
def test_bugfix_reviews_and_retests_before_handoff(repo, tmp_path, revision_passes):
    decisions = [review_reply("request_changes", file="calc.py", line=2)]
    if revision_passes:
        decisions.append(review_reply())
    reviewer = FakeLLM(decisions)
    patch = "--- a/calc.py\n+++ b/calc.py\n@@ -2 +2 @@\n-    return a + b\n+    return b + a\n"
    script = [
        *reproduction(),
        *iteration(),
        reply_tools(
            tool_call(
                "submit_review_revision",
                summary="Fixed review finding",
                patch=patch,
            )
        ),
    ]
    out, tracer, llm, _ = run(
        repo,
        tmp_path,
        script,
        [report(), report(), report("passed"), report("passed" if revision_passes else "failed")],
        review_llm=reviewer,
    )

    assert "calc.py" in llm.calls[-1].messages[1].content
    assert out.totals.llm_calls == len(llm.calls) + len(reviewer.calls)
    assert out.status == ("success" if revision_passes else "awaiting_review_decision"), out.message
    if revision_passes:
        assert "+    return b + a" in out.diff
    else:
        assert out.diff == out.test_diff == ""
        assert "calc.py:2" in out.message
        assert "return a + b" in (out.workspace_path / "calc.py").read_text()
    assert "review.coder.start" in tracer.kinds()


def test_user_can_accept_tested_patch_after_review_escalation(repo, tmp_path):
    # Reviewer từ chối cả 3 lượt: UC3 dừng chờ người quyết định, rồi người dùng nhận bản vá.
    reviewer = FakeLLM([review_reply("request_changes", file="calc.py", line=2)] * 3)
    revision = reply_tools(tool_call(
        "submit_review_revision", summary="Fixed review finding",
        patch="--- a/calc.py\n+++ b/calc.py\n@@ -2 +2 @@\n-    return a + b\n+    return b + a\n",
    ))
    out, tracer, _, _ = run(
        repo, tmp_path, [*reproduction(), *iteration(), revision],
        [report(), report(), report("passed"), report("failed")],
        review_llm=reviewer,
    )
    assert out.status == "awaiting_review_decision" and out.diff == ""

    accepted = out.accept_review()

    assert accepted.status == "success", accepted.message
    assert accepted.diff and accepted.review.status == "awaiting_review_decision"
    assert "review.user_decision" in tracer.kinds()
    with pytest.raises(ValueError):
        out.accept_review()
