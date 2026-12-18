import click

def test_open_bounds_clamp_inside_range():
    t = click.IntRange(0, 5, min_open=True, max_open=True, clamp=True)
    assert t.convert(-3, None, None) == 1
    assert t.convert(99, None, None) == 4

def test_closed_bounds_unchanged():
    t = click.IntRange(0, 5, clamp=True)
    assert t.convert(-3, None, None) == 0
    assert t.convert(99, None, None) == 5
