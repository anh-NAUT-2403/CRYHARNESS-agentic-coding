from bottle import parse_range_header

def test_range_end_is_inclusive():
    assert list(parse_range_header("bytes=0-99", 1000)) == [(0, 100)]
    assert list(parse_range_header("bytes=10-10", 1000)) == [(10, 11)]

def test_suffix_and_open_ranges():
    assert list(parse_range_header("bytes=-100", 1000)) == [(900, 1000)]
    assert list(parse_range_header("bytes=900-", 1000)) == [(900, 1000)]
