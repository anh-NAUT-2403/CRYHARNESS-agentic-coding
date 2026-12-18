import click
import pytest

@pytest.mark.parametrize("value", ["on", "ON", " On "])
def test_on_is_true(value):
    assert click.BOOL.convert(value, None, None) is True

@pytest.mark.parametrize("value", ["off", "yes", "no", "1", "0"])
def test_other_values_keep_working(value):
    assert click.BOOL.convert(value, None, None) is (value in {"yes", "1"})
