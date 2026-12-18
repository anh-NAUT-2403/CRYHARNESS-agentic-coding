"""Case 1: Pure Functions - Toán học và xử lý chuỗi logic thuần túy (không I/O, không side effects)."""

import math


def compute_compound_interest(principal: float, annual_rate: float, periods_per_year: int, years: int) -> float:
    """Tính lãi kép: A = P * (1 + r/n)^(n*t)."""
    if principal <= 0 or annual_rate < 0 or periods_per_year <= 0 or years < 0:
        return 0.0
    r = annual_rate / 100.0
    n = periods_per_year
    t = years
    amount = principal * math.pow(1 + (r / n), n * t)
    return round(amount, 2)


def format_currency_vn(amount: float, symbol: str = "VND") -> str:
    """Định dạng tiền tệ chuẩn tiếng Việt: 1,000,000 VND."""
    if amount < 0:
        is_negative = True
        amount = abs(amount)
    else:
        is_negative = False
    
    formatted = f"{amount:,.0f}".replace(",", ".")
    result = f"{formatted} {symbol}"
    return f"-{result}" if is_negative else result


def calculate_statistics(numbers: list[float]) -> dict[str, float]:
    """Tính các giá trị thống kê cơ bản: mean, median, variance, std_dev."""
    if not numbers:
        return {"count": 0, "mean": 0.0, "median": 0.0, "variance": 0.0, "std_dev": 0.0}

    n = len(numbers)
    mean_val = sum(numbers) / n
    sorted_nums = sorted(numbers)

    if n % 2 == 1:
        median_val = sorted_nums[n // 2]
    else:
        median_val = (sorted_nums[n // 2 - 1] + sorted_nums[n // 2]) / 2.0

    if n > 1:
        variance_val = sum((x - mean_val) ** 2 for x in numbers) / (n - 1)
        std_val = math.sqrt(variance_val)
    else:
        variance_val = 0.0
        std_val = 0.0

    return {
        "count": float(n),
        "mean": round(mean_val, 2),
        "median": round(median_val, 2),
        "variance": round(variance_val, 2),
        "std_dev": round(std_val, 2),
    }
