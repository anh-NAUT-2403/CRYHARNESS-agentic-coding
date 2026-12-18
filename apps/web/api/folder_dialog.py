"""Open the local desktop directory chooser in a separate process."""

import json
import subprocess
import sys
from pathlib import Path
from threading import Lock

from fastapi import HTTPException

_dialog_lock = Lock()


def _run_picker(mode: str, initial: Path) -> str | None:
    label = "tệp" if mode == "file" else "thư mục"
    if not _dialog_lock.acquire(blocking=False):
        raise HTTPException(409, f"Đang mở một hộp chọn {label}.")
    try:
        try:
            result = subprocess.run(
                [sys.executable, "-X", "utf8", str(Path(__file__)), mode, str(initial)],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                encoding="utf-8",
                timeout=300,
                check=True,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            selected = json.loads(result.stdout)
            if selected is not None and not isinstance(selected, str):
                raise ValueError("Invalid chooser result")
            return selected
        except subprocess.TimeoutExpired:
            raise HTTPException(408, f"Hộp chọn {label} đã hết thời gian chờ.") from None
        except (OSError, subprocess.CalledProcessError, ValueError):
            raise HTTPException(503, f"Không mở được hộp chọn {label} của hệ điều hành.") from None
    finally:
        _dialog_lock.release()


def pick_folder(initial: Path) -> str | None:
    return _run_picker("folder", initial)


def pick_python_file(initial: Path) -> str | None:
    return _run_picker("file", initial)


def _choose(mode: str, initial: str) -> str | None:
    from tkinter import Tk, filedialog

    root = Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    try:
        root.update_idletasks()
        if mode == "file":
            return filedialog.askopenfilename(
                parent=root,
                initialdir=initial,
                title="Chọn tệp Python cần sinh unit test",
                filetypes=[("Python files", "*.py")],
            ) or None
        return filedialog.askdirectory(
            parent=root, initialdir=initial, title="Mở thư mục dự án", mustexist=True
        ) or None
    finally:
        root.destroy()


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 2 else "folder"
    initial = sys.argv[2] if len(sys.argv) > 2 else sys.argv[1]
    json.dump(_choose(mode, initial), sys.stdout)
