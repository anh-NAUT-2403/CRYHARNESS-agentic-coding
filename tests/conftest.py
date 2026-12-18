import pytest


@pytest.fixture
def uc1_repo(tmp_path):
    root = tmp_path / "repo"
    (root / "shop").mkdir(parents=True)
    (root / "shop" / "cart.py").write_text(
        "def total(prices):\n    return sum(prices) / len(prices)\n"
    )
    return root

