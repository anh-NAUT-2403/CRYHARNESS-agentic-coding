"""Generated Unit Tests for Case 1: Pure Functions."""

import pytest
from eval_cases.case1_pure.calculator import (
    calculate_statistics,
    compute_compound_interest,
    format_currency_vn,
)


def test_compute_compound_interest_standard():
    result = compute_compound_interest(1000.0, 5.0, 12, 1)
    assert result == 1051.16


def test_compute_compound_interest_invalid_inputs():
    assert compute_compound_interest(-100, 5.0, 12, 1) == 0.0
    assert compute_compound_interest(1000, -1.0, 12, 1) == 0.0
    assert compute_compound_interest(1000, 5.0, 0, 1) == 0.0
    assert compute_compound_interest(1000, 5.0, 12, -1) == 0.0


def test_format_currency_vn_positive_and_negative():
    assert format_currency_vn(1000000) == "1.000.000 VND"
    assert format_currency_vn(-50000, "USD") == "-50.000 USD"


def test_calculate_statistics_empty():
    stats = calculate_statistics([])
    assert stats["count"] == 0
    assert stats["mean"] == 0.0


def test_calculate_statistics_odd_and_even_list():
    odd_stats = calculate_statistics([1.0, 3.0, 2.0])
    assert odd_stats["count"] == 3.0
    assert odd_stats["mean"] == 2.0
    assert odd_stats["median"] == 2.0
    assert odd_stats["variance"] == 1.0
    assert odd_stats["std_dev"] == 1.0

    even_stats = calculate_statistics([1.0, 2.0, 3.0, 4.0])
    assert even_stats["count"] == 4.0
    assert even_stats["median"] == 2.5

    single_stats = calculate_statistics([42.0])
    assert single_stats["variance"] == 0.0
    assert single_stats["std_dev"] == 0.0
