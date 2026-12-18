"""Prepare the isolated, intentionally faulty Schedule repository used by UC1."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

URL = "https://github.com/dbader/schedule.git"
TAG = "1.2.2"
REVISION = "82a43db1b938d8fdf60103bd41f329e06c8d3651"
BUG_ID = "UC1-SCHEDULE-001"
SOURCE = "schedule/__init__.py"
BEFORE = "return [job for job in self.jobs if tag in job.tags]"
AFTER = "return [job for job in self.jobs if tag not in job.tags]"
MARKER = ".harness-fixture.json"


def default_repository() -> Path:
    return Path.cwd() / "test-repos" / "schedule"


def _run_git(*arguments: str, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            ["git", *arguments], cwd=cwd, capture_output=True, text=True, timeout=120, check=False
        )
    except FileNotFoundError:
        raise RuntimeError(
            "Không tìm thấy chương trình Git hoặc thư mục làm việc. "
            "Kiểm tra thư mục dự án và chạy git --version trong cùng terminal. "
            "Nếu chưa có Git, cài từ https://git-scm.com/downloads; "
            "trên Windows, thêm thư mục Git\\cmd vào PATH rồi mở lại terminal. "
            "Git cần thiết để tải và xác minh repo thử nghiệm."
        ) from None


def _git(*arguments: str, cwd: Path | None = None) -> str:
    result = _run_git(*arguments, cwd=cwd)
    if result.returncode:
        raise RuntimeError(f"Git thất bại: {result.stderr.strip()}")
    return result.stdout.strip()


def install_repo_guard(project: Path) -> bool:
    """Install our hooks only when doing so preserves the project's existing hooks."""
    if not (project / ".githooks" / "pre-push").is_file():
        return False
    checkout = _run_git("rev-parse", "--show-toplevel", cwd=project)
    # Download ZIP users have no Git checkout, and must still be able to run the app.
    if checkout.returncode or Path(checkout.stdout.strip()).resolve() != project.resolve():
        return False
    probe = _run_git("config", "--local", "--get", "core.hooksPath", cwd=project)
    current = probe.stdout.strip()
    if current and current != ".githooks":
        print("Giữ nguyên Git hooks hiện có; CI vẫn kiểm tra test-repos/.", file=sys.stderr)
        return False
    _git("config", "--local", "core.hooksPath", ".githooks", cwd=project)
    return True


def _validate_existing(target: Path, revision: str) -> Path:
    try:
        if target.is_symlink() or (target / SOURCE).is_symlink():
            raise ValueError("Không dùng symlink cho repo thử nghiệm.")
        marker = json.loads((target / MARKER).read_text(encoding="utf-8"))
        content = (target / SOURCE).read_bytes()
        if (
            marker["bug_id"] != BUG_ID
            or marker["revision"] != revision
            or marker["sha256"] != hashlib.sha256(content).hexdigest()
            or _git("rev-parse", "HEAD", cwd=target) != revision
        ):
            raise ValueError("Fixture đã thay đổi.")
    except (OSError, ValueError, KeyError) as exc:
        raise RuntimeError(
            f"{target} đã tồn tại hoặc đã được sửa; không tự ghi đè. "
            "Giữ bản sửa ở nơi khác rồi đổi tên thư mục này nếu muốn tạo fixture mới."
        ) from exc
    return target


def prepare_repository(
    target: Path | None = None,
    *,
    source_url: str = URL,
    revision: str = REVISION,
    tag: str | None = TAG,
) -> Path:
    """Clone once, verify the pinned revision, and inject exactly one known mutation.

    Existing working files are never reset or overwritten. Source/revision injection
    supports offline tests using a disposable local Git repository.
    """
    target = target or default_repository()
    if target.exists() or target.is_symlink():
        return _validate_existing(target, revision)
    if target.parent.is_symlink():
        raise RuntimeError("Thư mục test-repos không được là symlink.")
    target.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".schedule-prepare-", dir=target.parent))
    try:
        arguments = ["clone", "--depth", "1"]
        if tag:
            arguments += ["--branch", tag]
        _git(*arguments, source_url, str(stage))
        if _git("rev-parse", "HEAD", cwd=stage) != revision:
            raise RuntimeError("Commit repo tải về không khớp bản đã ghim; không chèn lỗi.")
        source = stage / SOURCE
        text = source.read_text(encoding="utf-8")
        if text.count(BEFORE) != 1:
            raise RuntimeError("Không tìm thấy đúng vị trí chèn lỗi; giữ nguyên repo nguồn.")
        source.write_text(text.replace(BEFORE, AFTER, 1), encoding="utf-8", newline="")
        (stage / MARKER).write_text(
            json.dumps(
                {
                    "bug_id": BUG_ID,
                    "revision": revision,
                    "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                }
            ),
            encoding="utf-8",
        )
        # Normalize line endings for an identical one-line mutation on Windows too.
        os.replace(stage, target)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    return target


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Chuẩn bị repo lỗi có chủ đích cho UC1.")
    parser.parse_args(argv)
    try:
        install_repo_guard(Path.cwd())
        target = prepare_repository()
    except (RuntimeError, OSError, subprocess.TimeoutExpired) as exc:
        parser.exit(1, f"Không chuẩn bị được repo: {exc}\n")
    print(f"{target}\n{BUG_ID}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

