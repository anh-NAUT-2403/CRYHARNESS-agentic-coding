"""Baseline unit test for Case 1 (đo before_coverage thật sự)."""

from eval_cases.case1_pure.calculator import format_currency_vn


def test_baseline_currency_format():
    # Chỉ test một hàm đơn giản để đo baseline coverage thực tế (~15-25%)
    assert format_currency_vn(50000) == "50.000 VND"
