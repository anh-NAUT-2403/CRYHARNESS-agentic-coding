# Issue #01 (pallets/flask): Sai logic kế thừa url_prefix khi lồng Blueprint nhiều cấp

## Triệu chứng lỗi (Symptoms)
Khi đăng ký nested Blueprint với các `url_prefix` khác nhau, hàm đăng ký blueprint không nối đúng tiền tố cha con dẫn đến route con bị mất tiền tố của blueprint cha (`/api/v1/users` bị biến thành `/v1/users`).

## Stack trace / Đoạn mã tái hiện (Reproduction snippet)
```python
from flask import Flask, Blueprint

app = Flask(__name__)
parent = Blueprint("parent", __name__, url_prefix="/api")
child = Blueprint("child", __name__, url_prefix="/v1")

@child.route("/users")
def get_users():
    return {"users": []}

parent.register_blueprint(child)
app.register_blueprint(parent)

client = app.test_client()
res = client.get("/api/v1/users")
assert res.status_code == 200 # Hiện tại trả về 404 do route mapping sai
```

## Yêu cầu đối với Coding Agent
1. Tái hiện lỗi trên test suite của Flask.
2. Xác định các file liên quan: `src/flask/blueprints.py` và `src/flask/scaffold.py`.
3. Sửa hàm tính toán `url_prefix` kế thừa mà không làm thay đổi các handler decorator khác.
4. Review độc lập để bảo đảm không có lỗ hổng route injection hoặc circular registration.


