"""Case 4: Module có bug sẵn (Pre-existing Buggy Module).

Đặc tả nghiệp vụ (Spec):
- Thu nhập chịu thuế = Thu nhập tổng - (Giảm trừ bản thân 11.000.000 + Giảm trừ người phụ thuộc * 4.400.000).
- Nếu thu nhập chịu thuế <= 0: thuế = 0.
- Bậc 1: Đến 10 triệu VND: 5% (hoặc miễn thuế nếu <= 10tr).
- Bậc 2: Trên 10 triệu đến 20 triệu: 10%.
- Bậc 3: Trên 20 triệu: 20%.

BUG CỐ Ý: Hàm bên dưới có lỗi logic:
Hàm tính thuế tính thuế TRỰC TIẾP trên tổng thu nhập rồi mới trừ tiền giảm trừ (hoặc quên nhân số người phụ thuộc),
dẫn tới kết quả bị sai lệch nghiêm trọng so với đặc tả!
"""


def calculate_personal_income_tax(gross_income: float, dependents: int = 0) -> float:
    """Tính thuế thu nhập cá nhân theo biểu lũy tiến từng phần.

    SPEC:
    Bản thân: 11_000_000
    Phụ thuộc: 4_400_000 / người
    """
    if gross_income <= 0:
        return 0.0

    # BUG CỐ Ý: Lỗi logic trong mã nguồn:
    # Lập trình viên quên nhân số lượng người phụ thuộc (chỉ trừ 4_400_000 thay vì dependents * 4_400_000),
    # và nếu thu nhập sau giảm trừ âm thì hàm lại không trả về 0 mà trả về số âm!
    personal_deduction = 11_000_000.0
    dependent_deduction = 4_400_000.0  # BUG: Quên nhân với dependents! Nên dependents > 1 vẫn chỉ trừ 4.4M

    taxable_income = gross_income - (personal_deduction + dependent_deduction)

    # BUG: Thiếu if taxable_income <= 0: return 0.0
    # Khi taxable_income <= 0, logic rơi xuống bậc 1 và trả về số âm!
    if taxable_income <= 10_000_000.0:
        return taxable_income * 0.05
    elif taxable_income <= 20_000_000.0:
        return 500_000.0 + (taxable_income - 10_000_000.0) * 0.10
    else:
        return 1_500_000.0 + (taxable_income - 20_000_000.0) * 0.20
