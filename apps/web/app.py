"""Compose the local coding-agent web application. Run with python -m apps.web."""

from __future__ import annotations

import asyncio
import hashlib
from collections.abc import Callable
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from harness.llm import LLMClient

from .api.insights import create_insights_router
from .api.routes import create_router

STATIC = Path(__file__).parent / "static"


def create_app(
    *,
    repository: Path | None = None,
    traces_dir: Path | None = None,
    llm_factory: Callable[[], LLMClient] | None = None,
    enable_answer: bool | None = None,
) -> FastAPI:
    root = repository.resolve() if repository is not None else None
    if root is not None and not root.is_dir():
        raise ValueError(f"Repository không tồn tại: {root}")
    trace_root = traces_dir or Path("runs/web")
    env_file = Path.cwd() / ".env"

    @asynccontextmanager
    async def lifespan(application):
        yield
        if application.state.workers:
            await asyncio.gather(*application.state.workers, return_exceptions=True)

    application = FastAPI(
        title="Coding Agent", version="0.3.0", docs_url=None, redoc_url=None, lifespan=lifespan
    )
    application.state.workers = set()

    @application.middleware("http")
    async def headers(request: Request, call_next):
        origin = request.headers.get("origin")
        if (
            request.method == "POST"
            and origin
            and urlsplit(origin).netloc != request.headers.get("host")
        ):
            return JSONResponse({"detail": "Origin không hợp lệ."}, status_code=403)
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "same-origin"
        if request.url.path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-cache"
        elif request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; script-src 'self'; style-src 'self'; "
            "connect-src 'self'; img-src 'self' data:; frame-ancestors 'self'"
        )
        return response

    @application.get("/", include_in_schema=False)
    def index():
        html = (STATIC / "index.html").read_text(encoding="utf-8")
        # A new HTML layout must never boot with cached assets from an older layout.
        for name in ("style.css", "app.js", "theme.css", "insights.js"):
            version = hashlib.sha256((STATIC / name).read_bytes()).hexdigest()[:16]
            html = html.replace(f'"/static/{name}"', f'"/static/{name}?v={version}"')
        return HTMLResponse(html, headers={"Cache-Control": "no-store"})

    application.include_router(
        create_router(
            root=root,
            trace_root=trace_root,
            env_file=env_file,
            llm_factory=llm_factory,
            workers=application.state.workers,
            enable_answer=enable_answer,
        )
    )
    application.include_router(create_insights_router())
    application.mount("/static", StaticFiles(directory=STATIC), name="static")
    return application


app = create_app()
