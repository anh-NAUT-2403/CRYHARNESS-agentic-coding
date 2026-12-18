"""Generated Unit Tests for Case 4: Pre-existing Buggy Module.

Các test này viết theo đúng ĐẶC TẢ nghiệp vụ chuẩn.
Khi chạy trên module có bug sẵn, test sẽ phát hiện ra bug (fail),
và hệ thống kiểm tra chất lượng / eval phải ghi nhận và báo cáo chính xác bug này!
"""

import pytest
from eval_cases.case4_buggy.tax_calculator import calculate_personal_income_tax


def test_tax_zero_when_income_below_personal_deduction():
    # Thu nhập 8 triệu < 11 triệu giảm trừ bản thân -> Thuế phải bằng 0.0
    tax = calculate_personal_income_tax(8_000_000, dependents=0)
    assert tax == 0.0, f"Kỳ vọng thuế = 0.0 nhưng nhận {tax} (lỗi thuế âm hoặc không xử lý thu nhập dưới mức giảm trừ)"


def test_tax_with_multiple_dependents():
    # Thu nhập 25 triệu, có 2 người phụ thuộc
    # Giảm trừ = 11M + 2 * 4.4M = 19.8M
    # Thu nhập chịu thuế = 25M - 19.8M = 5.2M
    # Thuế bậc 1 = 5.2M * 5% = 260.000 VND
    tax = calculate_personal_income_tax(25_000_000, dependents=2)
    assert tax == 260_000.0, f"Kỳ vọng thuế = 260.000 VND nhưng nhận {tax} (lỗi không nhân số lượng người phụ thuộc)"
