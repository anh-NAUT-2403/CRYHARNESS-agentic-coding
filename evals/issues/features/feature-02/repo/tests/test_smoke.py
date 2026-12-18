from parsing import parse_integer


def test_parse_integer_baseline():
    assert parse_integer("12") == 12
