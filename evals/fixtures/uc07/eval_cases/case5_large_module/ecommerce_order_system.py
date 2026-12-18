"""Case 5: Large Module Needing Decomposition (Module lớn cần chia nhỏ).

Hệ thống quản lý đơn hàng thương mại điện tử với nhiều logic nghiệp vụ liên kết:
1. Xác thực item & tính subtotal
2. Tính phí vận chuyển theo khối lượng và vùng miền
3. Áp dụng mã giảm giá / khuyến mãi
4. Xử lý thanh toán & trạng thái đơn hàng
"""

from dataclasses import dataclass, field
from enum import Enum


class OrderStatus(Enum):
    PENDING = "PENDING"
    PAID = "PAID"
    CANCELLED = "CANCELLED"


@dataclass
class OrderItem:
    item_id: str
    name: str
    unit_price: float
    quantity: int
    weight_kg: float

    def subtotal(self) -> float:
        if self.quantity <= 0 or self.unit_price < 0:
            return 0.0
        return round(self.unit_price * self.quantity, 2)


def calculate_cart_subtotal(items: list[OrderItem]) -> float:
    """Tính tổng tiền hàng."""
    if not items:
        return 0.0
    return round(sum(item.subtotal() for item in items), 2)


def calculate_shipping_fee(total_weight_kg: float, province: str, is_express: bool = False) -> float:
    """Tính phí ship: nội thành vs ngoại thành, tiêu chuẩn vs hỏa tốc."""
    if total_weight_kg <= 0:
        return 0.0

    is_local = province.strip().lower() in ("hà nội", "ha noi", "tp.hcm", "tphcm", "hồ chí minh")
    base_rate = 20_000.0 if is_local else 35_000.0

    # Phụ phí theo trọng lượng: mỗi kg vượt quá 2kg tính thêm 5.000 VND
    extra_kg = max(0.0, total_weight_kg - 2.0)
    weight_fee = extra_kg * 5_000.0

    total = base_rate + weight_fee
    if is_express:
        total *= 1.5

    return round(total, 2)


def apply_discount_coupon(subtotal: float, coupon_code: str) -> dict:
    """Áp dụng mã giảm giá."""
    code = (coupon_code or "").strip().upper()
    discount_amount = 0.0
    message = "Áp dụng mã thành công"

    if code == "DISCOUNT10":
        discount_amount = min(subtotal * 0.10, 100_000.0)
    elif code == "FLAT50K":
        if subtotal >= 300_000.0:
            discount_amount = 50_000.0
        else:
            message = "Mã FLAT50K chỉ áp dụng cho đơn từ 300.000 VND"
    elif code == "VIP20":
        discount_amount = min(subtotal * 0.20, 500_000.0)
    elif not code:
        message = "Không có mã giảm giá"
    else:
        message = f"Mã '{coupon_code}' không hợp lệ"

    final_subtotal = max(0.0, subtotal - discount_amount)
    return {
        "coupon": code,
        "discount_amount": round(discount_amount, 2),
        "final_subtotal": round(final_subtotal, 2),
        "message": message,
    }


def process_order_checkout(
    items: list[OrderItem],
    province: str,
    coupon_code: str = "",
    is_express: bool = False,
    is_customer_vip: bool = False,
) -> dict:
    """Quy trình tổng hợp checkout đơn hàng."""
    if not items:
        return {
            "status": OrderStatus.CANCELLED.value,
            "error": "Giỏ hàng rỗng, không thể tạo đơn hàng.",
            "total_payable": 0.0,
        }

    subtotal = calculate_cart_subtotal(items)
    if subtotal <= 0:
        return {
            "status": OrderStatus.CANCELLED.value,
            "error": "Tổng giá trị đơn hàng không hợp lệ.",
            "total_payable": 0.0,
        }

    total_weight = sum(item.weight_kg * item.quantity for item in items)
    shipping_fee = calculate_shipping_fee(total_weight, province, is_express)

    # Miễn phí vận chuyển cho VIP đơn từ 500.000 VND
    if is_customer_vip and subtotal >= 500_000.0:
        shipping_fee = 0.0

    discount_res = apply_discount_coupon(subtotal, coupon_code)
    total_payable = round(discount_res["final_subtotal"] + shipping_fee, 2)

    return {
        "status": OrderStatus.PAID.value,
        "items_count": len(items),
        "subtotal": subtotal,
        "discount": discount_res["discount_amount"],
        "shipping_fee": shipping_fee,
        "total_payable": total_payable,
        "message": "Đơn hàng đã được thanh toán thành công.",
    }
