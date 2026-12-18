"""UC6: mâu thuẫn giữa yêu cầu người dùng và AGENTS.md → hỏi người dùng, không tốn vòng sửa.

UC4: tệp lớn được nạp sẵn quanh symbol mà yêu cầu/bước nhắc tới.
"""

from __future__ import annotations

from types import SimpleNamespace

from harness.agents.feature_implementer import anchor_windows
from harness.llm import FakeLLM, reply_tools, tool_call
from harness.safety import PathJail
from harness.schemas.review import ReviewReport, ReviewUserDecision
from harness.tracing import Tracer
from harness.workflows import ReviewDeps, run_review

QUESTION = "Giữ tên camelCase theo yêu cầu hay đổi sang snake_case?"
DIFF = "--- a/counter.py\n+++ b/counter.py\n@@ -1 +1 @@\n-count = 0\n+count = 1\n"


def finding(question: str = QUESTION) -> dict:
    return {
        "file": "counter.py", "line": 1, "severity": "medium", "rule": "convention",
        "message": "Tên camelCase trái AGENTS.md", "suggestion": "Đổi sang snake_case",
        "user_question": question,
    }


def conflict_report(*extra: dict) -> ReviewReport:
    return ReviewReport.model_validate(
        {"verdict": "request_changes", "summary": "Mâu thuẫn", "findings": [finding(), *extra]}
    )


def _ws(tmp_path):
    (tmp_path / "counter.py").write_text("count = 1\n")
    return SimpleNamespace(jail=PathJail(tmp_path))


def test_conflict_only_review_asks_user_without_revision(tmp_path):
    llm = FakeLLM([reply_tools(tool_call(
        "submit_review", verdict="request_changes", summary="Mâu thuẫn", findings=[finding()],
    ))])
    tracer = Tracer()
    revisions = []
    out = run_review(_ws(tmp_path), DIFF, "ctx", ReviewDeps(llm, tracer),
                     revise=lambda report, n: revisions.append(n))
    assert out.status == "awaiting_review_decision"
    assert QUESTION in out.message and revisions == []
    assert any(e.get("kind") == "review.escalated" and e.get("reason", "").startswith("Cần bạn")
               for e in tracer.events)


def test_keep_request_decision_approves_without_another_llm_call(tmp_path):
    llm = FakeLLM([])
    out = run_review(_ws(tmp_path), DIFF, "ctx", ReviewDeps(llm, Tracer()),
                     previous_report=conflict_report(),
                     user_decision=ReviewUserDecision.KEEP_REQUEST)
    assert out.status == "approved" and out.diff == DIFF
    assert llm.calls == []


def test_follow_review_decision_sends_finding_to_coder(tmp_path):
    approve = reply_tools(tool_call("submit_review", verdict="approve", summary="OK", findings=[]))
    seen = []

    def revise(report, revision):
        seen.append([f.user_question for f in report.findings])
        return DIFF.replace("count = 1", "count = 2"), "Đã đổi tên"

    out = run_review(_ws(tmp_path), DIFF, "ctx", ReviewDeps(FakeLLM([approve]), Tracer()),
                     revise=revise, previous_report=conflict_report(),
                     user_decision=ReviewUserDecision.FOLLOW_REVIEW)
    assert out.status == "approved" and seen == [[""]]


def test_mixed_review_revises_only_fixable_findings(tmp_path):
    other = {**finding(""), "rule": "logic", "message": "Sai giá trị", "severity": "high"}
    seen = []

    def revise(report, revision):
        seen.append([f.message for f in report.findings])
        return DIFF.replace("count = 1", "count = 2"), "fixed"

    llm = FakeLLM([reply_tools(tool_call(
        "submit_review", verdict="request_changes", summary="Mâu thuẫn", findings=[finding()],
    ))])
    out = run_review(_ws(tmp_path), DIFF, "ctx", ReviewDeps(llm, Tracer()), revise=revise,
                     previous_report=conflict_report(other))
    assert seen == [["Sai giá trị"]]
    assert out.status == "awaiting_review_decision" and QUESTION in out.message


def test_anchor_windows_cover_symbol_named_in_request(tmp_path):
    body = "".join(f"x{i} = {i}\n" for i in range(200))
    body += "def secho(msg):\n" + "    pass\n" * 5 + "".join(f"y{i} = {i}\n" for i in range(300))
    (tmp_path / "termui.py").write_text(body)
    windows = anchor_windows(PathJail(tmp_path), "termui.py", "Thêm hàm ngay sau `secho`")
    assert windows == [("termui.py", 199, 209)]
    assert anchor_windows(PathJail(tmp_path), "termui.py", "không nhắc symbol nào") == []
