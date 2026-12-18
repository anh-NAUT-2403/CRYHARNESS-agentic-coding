"""Kiểm thử schema ReviewFinding và ReviewReport (UC-06 phase 1)."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from harness.schemas import (
    ReviewFinding,
    ReviewRepoFile,
    ReviewReport,
    ReviewRule,
    ReviewSeverity,
    ReviewVerdict,
)


def make_finding(**overrides) -> dict:
    base = {
        "file": "src/app.py",
        "line": 12,
        "severity": "high",
        "rule": "logic",
        "message": "Hàm xử lý trực tiếp danh sách mà không kiểm tra trường hợp rỗng.",
        "suggestion": "Thêm kiểm tra if not items: return 0.",
        "evidence": "return items[0]",
    }
    base.update(overrides)
    return base


def make_report(**overrides) -> dict:
    base = {
        "verdict": "request_changes",
        "summary": "Phát hiện 1 lỗi logic cần khắc phục trước khi merge.",
        "checked_files": ["src/app.py"],
        "findings": [make_finding()],
    }
    base.update(overrides)
    return base


def test_valid_finding_and_report_creation():
    finding = ReviewFinding(**make_finding(end_line=15))
    assert finding.file == "src/app.py"
    assert finding.line == 12
    assert finding.end_line == 15
    assert finding.severity is ReviewSeverity.HIGH
    assert finding.rule is ReviewRule.LOGIC

    report = ReviewReport(**make_report())
    assert report.verdict is ReviewVerdict.REQUEST_CHANGES
    assert len(report.findings) == 1
    assert report.checked_files == ["src/app.py"]


@pytest.mark.parametrize("severity", list(ReviewSeverity))
def test_all_valid_severities_accepted(severity):
    verdict = (
        "request_changes"
        if severity in (ReviewSeverity.CRITICAL, ReviewSeverity.HIGH)
        else "approve"
    )
    report = ReviewReport(
        **make_report(verdict=verdict, findings=[make_finding(severity=severity)])
    )
    assert report.findings[0].severity is severity


@pytest.mark.parametrize("rule", list(ReviewRule))
def test_all_valid_rules_accepted(rule):
    finding = ReviewFinding(**make_finding(rule=rule))
    assert finding.rule is rule


def test_rejects_extra_fields_on_finding_and_report():
    with pytest.raises(ValidationError):
        ReviewFinding(**make_finding(extra_field="unexpected"))

    with pytest.raises(ValidationError):
        ReviewReport(**make_report(unexpected_key=True))


@pytest.mark.parametrize(
    "bad_severity", ["blocker", "urgent", "warn", "info", "", "HIGH"]
)
def test_rejects_invalid_severity(bad_severity):
    with pytest.raises(ValidationError):
        ReviewFinding(**make_finding(severity=bad_severity))


@pytest.mark.parametrize(
    "bad_rule",
    [
        "correctness",
        "testing",
        "error_handling",
        "style",
        "unknown_rule",
        "",
        "SOLID",
    ],
)
def test_rejects_invalid_rule(bad_rule):
    with pytest.raises(ValidationError):
        ReviewFinding(**make_finding(rule=bad_rule))


@pytest.mark.parametrize("bad_verdict", ["merge", "reject", "comment", "", "APPROVED"])
def test_rejects_invalid_verdict(bad_verdict):
    with pytest.raises(ValidationError):
        ReviewReport(**make_report(verdict=bad_verdict))


@pytest.mark.parametrize(
    "bad_path",
    [
        "",
        "   ",
        ".",
        "./",
        "src/",
        "/etc/passwd",
        "//server/share/a.py",
        "../secret.py",
        "src/../../secret.py",
        "./src/app.py",
        "src//app.py",
        "~/.ssh/id_rsa",
        "C:\\repo\\app.py",
        "src\\app.py",
        "a.py\x00",
    ],
)
def test_rejects_paths_outside_repo_or_invalid(bad_path):
    with pytest.raises(ValidationError):
        ReviewFinding(**make_finding(file=bad_path))

    with pytest.raises(ValidationError):
        ReviewReport(**make_report(checked_files=[bad_path]))


@pytest.mark.parametrize("bad_line", [0, -1, -100, "10", 1.5, True, False])
def test_rejects_invalid_line_numbers(bad_line):
    with pytest.raises(ValidationError):
        ReviewFinding(**make_finding(line=bad_line))


def test_rejects_invalid_end_line_range():
    with pytest.raises(ValidationError, match="end_line"):
        ReviewFinding(**make_finding(line=10, end_line=5))

    with pytest.raises(ValidationError):
        ReviewFinding(**make_finding(line=10, end_line=0))

    with pytest.raises(ValidationError):
        ReviewFinding(**make_finding(line=10, end_line=True))


@pytest.mark.parametrize("field", ["message", "suggestion"])
def test_rejects_blank_text_fields_in_finding(field):
    with pytest.raises(ValidationError):
        ReviewFinding(**make_finding(**{field: "   "}))


@pytest.mark.parametrize("suggestion", [None, "missing"])
def test_suggestion_is_required_and_not_nullable(suggestion):
    payload = make_finding()
    if suggestion == "missing":
        payload.pop("suggestion")
    else:
        payload["suggestion"] = None

    with pytest.raises(ValidationError):
        ReviewFinding(**payload)


def test_rejects_blank_summary_and_duplicate_checked_files():
    with pytest.raises(ValidationError):
        ReviewReport(**make_report(summary="   "))

    with pytest.raises(ValidationError, match="trùng"):
        ReviewReport(**make_report(checked_files=["src/app.py", "src/app.py"]))


def test_verdict_consistency_rules():
    # Không thể approve khi còn critical hoặc high
    for sev in ("critical", "high"):
        with pytest.raises(ValidationError, match="approve"):
            ReviewReport(
                **make_report(verdict="approve", findings=[make_finding(severity=sev)])
            )

    # Approve hợp lệ khi không có findings hoặc chỉ có medium/low
    clean_report = ReviewReport(
        verdict="approve",
        summary="Không có vấn đề nghiêm trọng.",
        checked_files=["src/app.py"],
        findings=[make_finding(severity="low")],
    )
    assert clean_report.verdict is ReviewVerdict.APPROVE

    # request_changes bắt buộc phải có ít nhất 1 finding
    with pytest.raises(ValidationError, match="request_changes"):
        ReviewReport(
            verdict="request_changes",
            summary="Yêu cầu sửa nhưng không nêu finding.",
            findings=[],
        )


def test_review_repo_file_exported():
    assert ReviewRepoFile is not None
