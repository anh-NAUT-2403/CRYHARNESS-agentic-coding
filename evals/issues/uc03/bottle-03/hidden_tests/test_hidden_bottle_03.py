import base64
from bottle import cookie_encode, cookie_decode

def test_valid_cookie_still_decodes():
    data = cookie_encode(("account", "alice"), "s3cret")
    assert cookie_decode(data, "s3cret") == ("account", "alice")

def test_truncated_signature_is_rejected():
    data = cookie_encode(("account", "alice"), "s3cret")
    sig, msg = data.split(b"?", 1)
    assert cookie_decode(b"!?" + msg, "s3cret") is None
    assert cookie_decode(sig[:5] + b"?" + msg, "s3cret") is None
