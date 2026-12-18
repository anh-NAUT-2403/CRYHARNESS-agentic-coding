"""Baseline unit test for Case 4 (đo before_coverage thật sự)."""

from eval_cases.case4_buggy.tax_calculator import calculate_personal_income_tax


def test_baseline_tax_zero_income():
    # Chỉ test trường hợp thu nhập <= 0 (nhánh trả về 0.0)
    assert calculate_personal_income_tax(0) == 0.0
