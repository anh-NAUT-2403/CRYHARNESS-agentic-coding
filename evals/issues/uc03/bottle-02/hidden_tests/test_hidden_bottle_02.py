import bottle

def test_int_filter_accepts_negative():
    app = bottle.Bottle()

    @app.get("/offset/<n:int>")
    def offset(n):
        return str(n * 2)

    route, args = app.router.match({"PATH_INFO": "/offset/-5", "REQUEST_METHOD": "GET"})
    assert args == {"n": -5}
    assert app.get_url("/offset/<n:int>", n=-5) == "/offset/-5"
