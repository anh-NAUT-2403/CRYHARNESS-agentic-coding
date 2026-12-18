"""Generated Unit Tests for Case 2: Exception Handling."""

import pytest
from eval_cases.case2_exception.account_validator import (
    InvalidAgeError,
    InvalidEmailError,
    RestrictedAccountError,
    validate_user_registration,
)


def test_validate_registration_success():
    res = validate_user_registration("thien_pham", 25, "thien@example.com", 100_000)
    assert res["status"] == "APPROVED"
    assert res["username"] == "thien_pham"
    assert res["balance"] == 100_000.0


def test_validate_registration_invalid_username_type_and_restricted():
    with pytest.raises(TypeError, match="Tên đăng nhập phải là chuỗi"):
        validate_user_registration("", 25, "test@example.com", 100_000)

    with pytest.raises(RestrictedAccountError, match="tên hệ thống được bảo vệ"):
        validate_user_registration("admin", 30, "admin@domain.com", 500_000)


def test_validate_registration_invalid_age():
    with pytest.raises(TypeError, match="Tuổi phải là số nguyên"):
        validate_user_registration("john", "twenty", "john@example.com", 100_000)  # type: ignore

    with pytest.raises(InvalidAgeError, match="Người dùng phải từ 18 tuổi"):
        validate_user_registration("young_user", 16, "young@example.com", 100_000)

    with pytest.raises(InvalidAgeError, match="Tuổi không hợp lệ"):
        validate_user_registration("ancient_user", 150, "ancient@example.com", 100_000)


def test_validate_registration_invalid_email():
    with pytest.raises(TypeError, match="Email phải là chuỗi"):
        validate_user_registration("user", 20, 12345, 100_000)  # type: ignore

    with pytest.raises(InvalidEmailError, match="không hợp lệ"):
        validate_user_registration("user", 20, "bad-email-format", 100_000)


def test_validate_registration_invalid_deposit():
    with pytest.raises(TypeError, match="Số tiền nạp ban đầu phải là số"):
        validate_user_registration("user", 20, "valid@test.com", "fifty_k")  # type: ignore

    with pytest.raises(ValueError, match="Số tiền nạp tối thiểu"):
        validate_user_registration("user", 20, "valid@test.com", 10_000)
