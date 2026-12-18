"""Resolve and browse local project directories for the web app."""

import os
from pathlib import Path

from fastapi import HTTPException, Request

from harness.safety.path_jail import is_denied_relative


def require_local_host(request: Request) -> None:
    # Prevent DNS rebinding from exposing the local filesystem to an external site.
    host = request.headers.get("host", "").split(":", 1)[0].lower()
    if host not in {"127.0.0.1", "localhost"}:
        raise HTTPException(400, "Mở ứng dụng qua localhost hoặc 127.0.0.1.")


def _is_private(path: Path) -> bool:
    return is_denied_relative(path.as_posix()) or any(
        part.lower() in {".git", ".workspaces", ".venv"}
        for part in path.parts
    )


def local_folder(value: str) -> Path:
    candidate = Path(value)
    if (
        not candidate.is_absolute()
        or "\x00" in value
        or candidate.drive.startswith("\\\\")
        or _is_private(candidate)
    ):
        raise HTTPException(400, "Hãy chọn đường dẫn tuyệt đối tới một thư mục cục bộ.")
    try:
        folder = candidate.resolve(strict=True)
        if folder.is_dir() and not _is_private(folder) and not folder.drive.startswith("\\\\"):
            return folder
    except (OSError, RuntimeError, ValueError):
        pass
    raise HTTPException(400, "Thư mục không tồn tại hoặc không thể truy cập.")


def project_folder(value: str, runtime_paths: frozenset[Path]) -> Path:
    folder = local_folder(value)
    if (
        folder == folder.parent
        or folder == Path.home().resolve()
        or any(folder.is_relative_to(path) for path in runtime_paths)
    ):
        raise HTTPException(400, "Hãy chọn thư mục riêng của dự án.")
    return folder


def browse_folders(folder: Path) -> dict:
    try:
        with os.scandir(folder) as entries:
            folders = [
                {"name": entry.name, "path": entry.path}
                for entry in entries
                if not entry.name.startswith(".") and entry.is_dir(follow_symlinks=False)
            ]
    except OSError:
        raise HTTPException(400, "Không thể liệt kê thư mục này.") from None
    folders.sort(key=lambda entry: entry["name"].casefold())
    return {
        "path": str(folder),
        "parent": str(folder.parent) if folder.parent != folder else None,
        "home": str(Path.home()),
        "folders": folders,
    }
