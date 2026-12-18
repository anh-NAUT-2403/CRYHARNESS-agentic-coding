import pytest
import requests

def test_hidden_requests_query_param_encoding():
    """Hidden test để grader kiểm tra tính chính xác và tránh overfitting."""
    req = requests.Request("GET", "https://httpbin.org/get", params={"query": "alpha+beta@gamma"})
    prep = req.prepare()
    assert "_broken" not in prep.url
    assert "query=alpha" in prep.url


