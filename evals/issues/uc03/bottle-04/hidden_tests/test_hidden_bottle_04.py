import bottle

def test_plus_in_query_value_is_space():
    request = bottle.BaseRequest({"QUERY_STRING": "q=hello+world&a+b=1%2B1"})
    assert request.query.q == "hello world"
    assert request.query["a b"] == "1+1"
