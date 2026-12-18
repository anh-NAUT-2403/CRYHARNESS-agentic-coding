"""Case 2: Exception Handling - Kiểm tra ràng buộc và ném ngoại lệ."""

import re


class InvalidAgeError(ValueError):
    pass


class InvalidEmailError(ValueError):
    pass


class RestrictedAccountError(PermissionError):
    pass


RESTRICTED_USERNAMES = {"admin", "root", "system", "moderator"}


def validate_user_registration(username: str, age: int, email: str, initial_deposit: float) -> dict:
    """Xác thực đăng ký tài khoản với nhiều điều kiện nghiệp vụ ném ngoại lệ."""
    if not isinstance(username, str) or not username.strip():
        raise TypeError("Tên đăng nhập phải là chuỗi không rỗng.")

    clean_user = username.strip().lower()
    if clean_user in RESTRICTED_USERNAMES:
        raise RestrictedAccountError(f"Tên đăng nhập '{username}' là tên hệ thống được bảo vệ.")

    if not isinstance(age, int):
        raise TypeError("Tuổi phải là số nguyên.")
    if age < 18:
        raise InvalidAgeError(f"Người dùng phải từ 18 tuổi trở lên (nhận: {age}).")
    if age > 120:
        raise InvalidAgeError(f"Tuổi không hợp lệ (nhận: {age}).")

    if not isinstance(email, str):
        raise TypeError("Email phải là chuỗi ký tự.")
    email_pattern = r"^[\w\.-]+@[\w\.-]+\.\w+$"
    if not re.match(email_pattern, email.strip()):
        raise InvalidEmailError(f"Định dạng email '{email}' không hợp lệ.")

    if not isinstance(initial_deposit, (int, float)):
        raise TypeError("Số tiền nạp ban đầu phải là số.")
    if initial_deposit < 50_000:
        raise ValueError("Số tiền nạp tối thiểu là 50.000 VND.")

    return {
        "status": "APPROVED",
        "username": clean_user,
        "age": age,
        "email": email.strip().lower(),
        "balance": float(initial_deposit),
    }
