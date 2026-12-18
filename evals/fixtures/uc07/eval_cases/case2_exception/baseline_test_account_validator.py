"""Baseline unit test for Case 2 (đo before_coverage thật sự)."""

from eval_cases.case2_exception.account_validator import validate_user_registration


def test_baseline_registration_smoke():
    # Chỉ test luồng thành công cơ bản, chưa test các nhánh ném ngoại lệ
    res = validate_user_registration("normal_user", 20, "user@test.com", 100_000)
    assert res["status"] == "APPROVED"
