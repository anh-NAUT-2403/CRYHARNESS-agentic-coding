import pytest
from flask import Flask, Blueprint

def test_hidden_flask_nested_blueprint_multilevel():
    """Hidden test kiểm tra trường hợp Blueprint lồng 3 cấp."""
    app = Flask("test_app")
    root = Blueprint("root", __name__, url_prefix="/api")
    v2 = Blueprint("v2", __name__, url_prefix="/v2")
    service = Blueprint("service", __name__, url_prefix="/items")

    @service.route("/list")
    def item_list():
        return "ok"

    v2.register_blueprint(service)
    root.register_blueprint(v2)
    app.register_blueprint(root)

    client = app.test_client()
    res = client.get("/api/v2/items/list")
    assert res.status_code == 200
    assert res.data == b"ok"


