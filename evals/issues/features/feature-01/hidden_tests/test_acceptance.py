import pytest

from math_bounds import clamp_to_interval
from math_cli import format_clamp
from math_utils import clamp


def test_clamp_inside_and_boundaries():
    assert clamp(4, 0, 10) == 4
    assert clamp(-3, 0, 10) == 0
    assert clamp(13, 0, 10) == 10
    assert clamp(0, 0, 10) == 0
    assert clamp(10, 0, 10) == 10


def test_clamp_accepts_floats():
    assert clamp(0.25, 0.0, 1.0) == 0.25
    assert clamp(-0.5, 0.0, 1.0) == 0.0


def test_clamp_rejects_reversed_interval():
    with pytest.raises(ValueError):
        clamp(3, 5, 1)


def test_bound_rule_and_cli_share_the_public_behavior():
    assert clamp_to_interval(13, 0, 10) == 10
    assert format_clamp(["-2", "0.5", "4"]) == "0.5"
    for arguments in (["3", "5", "1"], ["bad", "0", "1"], ["1"]):
        with pytest.raises(ValueError):
            format_clamp(arguments)
