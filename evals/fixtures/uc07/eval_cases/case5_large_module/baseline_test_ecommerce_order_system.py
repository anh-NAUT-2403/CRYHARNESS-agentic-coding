"""Baseline unit test for Case 5 (đo before_coverage thật sự)."""

from eval_cases.case5_large_module.ecommerce_order_system import calculate_cart_subtotal


def test_baseline_cart_subtotal_empty():
    # Chỉ test giỏ hàng rỗng
    assert calculate_cart_subtotal([]) == 0.0
