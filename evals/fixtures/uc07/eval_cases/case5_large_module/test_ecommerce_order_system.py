"""Generated Unit Tests for Case 5: Large Module Needing Decomposition."""

import pytest
from eval_cases.case5_large_module.ecommerce_order_system import (
    OrderItem,
    OrderStatus,
    apply_discount_coupon,
    calculate_cart_subtotal,
    calculate_shipping_fee,
    process_order_checkout,
)


def test_order_item_subtotal():
    item1 = OrderItem(item_id="i1", name="Sách", unit_price=50_000, quantity=3, weight_kg=0.5)
    assert item1.subtotal() == 150_000.0

    item_invalid = OrderItem(item_id="i2", name="Lỗi", unit_price=50_000, quantity=-1, weight_kg=0.5)
    assert item_invalid.subtotal() == 0.0


def test_calculate_cart_subtotal_empty_and_valid():
    assert calculate_cart_subtotal([]) == 0.0
    items = [
        OrderItem("1", "A", 100_000, 2, 0.5),
        OrderItem("2", "B", 50_000, 1, 0.2),
    ]
    assert calculate_cart_subtotal(items) == 250_000.0


def test_calculate_shipping_fee_tiers():
    assert calculate_shipping_fee(0, "Hà Nội") == 0.0
    # Nội thành <= 2kg: 20k
    assert calculate_shipping_fee(1.5, "TPHCM", is_express=False) == 20_000.0
    # Ngoại thành <= 2kg: 35k
    assert calculate_shipping_fee(1.5, "Đà Nẵng", is_express=False) == 35_000.0
    # Ngoại thành > 2kg (4kg = 2kg extra -> +10k = 45k)
    assert calculate_shipping_fee(4.0, "Đà Nẵng", is_express=False) == 45_000.0
    # Hỏa tốc = x1.5
    assert calculate_shipping_fee(1.0, "Hà Nội", is_express=True) == 30_000.0


def test_apply_discount_coupon():
    # Không mã
    res_none = apply_discount_coupon(200_000, "")
    assert res_none["discount_amount"] == 0.0

    # DISCOUNT10 (10% capped at 100k)
    res_d10 = apply_discount_coupon(500_000, "DISCOUNT10")
    assert res_d10["discount_amount"] == 50_000.0

    # FLAT50K đủ điều kiện (>= 300k)
    res_flat_ok = apply_discount_coupon(400_000, "FLAT50K")
    assert res_flat_ok["discount_amount"] == 50_000.0

    # FLAT50K không đủ điều kiện (< 300k)
    res_flat_fail = apply_discount_coupon(200_000, "FLAT50K")
    assert res_flat_fail["discount_amount"] == 0.0

    # VIP20
    res_vip = apply_discount_coupon(1_000_000, "VIP20")
    assert res_vip["discount_amount"] == 200_000.0

    # Mã không tồn tại
    res_invalid = apply_discount_coupon(100_000, "FAKE_CODE")
    assert res_invalid["discount_amount"] == 0.0


def test_process_order_checkout_empty_or_invalid():
    res_empty = process_order_checkout([], "Hà Nội")
    assert res_empty["status"] == OrderStatus.CANCELLED.value

    invalid_item = OrderItem("x", "Invalid", unit_price=0, quantity=0, weight_kg=0)
    res_invalid = process_order_checkout([invalid_item], "Hà Nội")
    assert res_invalid["status"] == OrderStatus.CANCELLED.value


def test_process_order_checkout_success_normal_and_vip_free_shipping():
    items = [OrderItem("1", "Điện thoại", 2_000_000, 1, 0.5)]
    # Bình thường
    res_normal = process_order_checkout(items, "TPHCM", coupon_code="DISCOUNT10")
    assert res_normal["status"] == OrderStatus.PAID.value
    # discount 100k (cap), shipping 20k -> 2M - 100k + 20k = 1.920.000
    assert res_normal["total_payable"] == 1_920_000.0

    # VIP miễn phí ship
    res_vip = process_order_checkout(items, "TPHCM", coupon_code="DISCOUNT10", is_customer_vip=True)
    assert res_vip["shipping_fee"] == 0.0
    assert res_vip["total_payable"] == 1_900_000.0
