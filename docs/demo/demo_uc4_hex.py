r"""Trang demo UC-04: so sánh filter <id:hex> giữa repo gốc và bản agent đã làm (workspace).

Chạy tại thư mục nhom-21 (mặc định so repo bottle-web với workspace UC-04 mới nhất):
    .\.venv\Scripts\python.exe docs\demo\demo_uc4_hex.py
rồi mở http://localhost:8765. Tắt bằng Ctrl + C. Chỉ đọc file, không sửa gì.
"""
import html
import importlib.util
import sys
from pathlib import Path
from wsgiref.simple_server import make_server


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


if len(sys.argv) < 3:
    workspaces = sorted(Path("runs/workspaces").glob("feature-*/bottle.py"),
                        key=lambda p: p.stat().st_mtime)
    if not workspaces:
        sys.exit("Chưa có workspace UC-04 nào trong runs/workspaces.")
    sys.argv[1:] = ["test-repos/bottle-web/bottle.py", str(workspaces[-1])]
before = load("bottle_goc", sys.argv[1])
after = load("bottle_moi", sys.argv[2])
PORT = 8765


def try_route(mod, path):
    """Tạo app có route /item/<id:hex> rồi gọi thử path, trả về (mã, nội dung)."""
    try:
        app = mod.Bottle()

        @app.route("/item/<id:hex>", name="item")
        def item(id):
            return f"id = {id!r} (kiểu {type(id).__name__})"

        route, args = app.router.match({"PATH_INFO": path, "REQUEST_METHOD": "GET"})
        return "200", route.call(**args)
    except mod.HTTPError as exc:
        return str(exc.status_code), exc.body
    except Exception as exc:  # repo gốc chưa có filter hex
        return "Lỗi", f"{type(exc).__name__}: {exc}"


def try_build(mod, value):
    try:
        app = mod.Bottle()
        app.route("/item/<id:hex>", name="item")(lambda id: id)
        return app.get_url("item", id=value)
    except Exception as exc:
        return f"{type(exc).__name__}: {exc}"


CASES = ["/item/ff", "/item/1A2b", "/item/0", "/item/xyz", "/item/0xff"]


def page():
    rows = ""
    for path in CASES:
        b, a = try_route(before, path), try_route(after, path)
        rows += (
            f"<tr><td><code>{html.escape(path)}</code></td>"
            f"<td class='bad'>{b[0]}<br><small>{html.escape(str(b[1]))}</small></td>"
            f"<td class='{'ok' if a[0] == '200' else 'warn'}'>{a[0]}<br>"
            f"<small>{html.escape(str(a[1]))}</small></td></tr>"
        )
    builds = "".join(
        f"<tr><td><code>get_url('item', id={v})</code></td>"
        f"<td class='bad'><small>{html.escape(try_build(before, v))}</small></td>"
        f"<td class='ok'><code>{html.escape(try_build(after, v))}</code></td></tr>"
        for v in (255, 26, 0)
    )
    return f"""<!doctype html><html lang="vi"><meta charset="utf-8">
<title>Demo UC-04 · filter hex</title>
<style>
body{{font-family:Segoe UI,sans-serif;max-width:980px;margin:32px auto;color:#1d2433}}
h1{{font-size:24px}} table{{border-collapse:collapse;width:100%;margin:12px 0 28px}}
th,td{{border:1px solid #d6dae3;padding:10px;text-align:left;vertical-align:top}}
th{{background:#f1f3f8}} .ok{{background:#e8f7ee}} .bad{{background:#fdecec}}
.warn{{background:#fff6e0}} code{{font-size:14px}} small{{color:#555}}
</style>
<h1>UC-04 · Tính năng filter <code>&lt;id:hex&gt;</code> do agent tự làm</h1>
<p>Cùng một route <code>@app.route("/item/&lt;id:hex&gt;")</code>, chạy trên
<b>repo gốc</b> và trên <b>bản agent đã làm</b> (workspace).</p>
<h2>1. Gọi URL</h2>
<table><tr><th>URL</th><th>Repo gốc (trước)</th><th>Sau khi agent làm</th></tr>{rows}</table>
<h2>2. Dựng URL ngược (build)</h2>
<table><tr><th>Lời gọi</th><th>Repo gốc</th><th>Sau khi agent làm</th></tr>{builds}</table>
<p><small>Repo gốc: {html.escape(sys.argv[1])}<br>Workspace: {html.escape(sys.argv[2])}</small></p>
</html>"""


def app(environ, start_response):
    start_response("200 OK", [("Content-Type", "text/html; charset=utf-8")])
    return [page().encode("utf-8")]


if __name__ == "__main__":
    print(f"Mở http://localhost:{PORT}")
    make_server("127.0.0.1", PORT, app).serve_forever()
