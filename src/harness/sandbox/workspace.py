"""Quản lý workspace độc lập cho UC-03: sao chép repo, checkpoint, restore, diff bằng Git nội bộ."""

from __future__ import annotations

import os
import re
import shutil
import stat
import subprocess
import sys
from fnmatch import fnmatchcase
from pathlib import Path
from typing import ClassVar

from harness.safety.path_jail import (
    ALLOW_NAME_PATTERNS,
    DENY_DIR_NAMES,
    DENY_NAME_PATTERNS,
    PathJail,
    PathViolation,
)


# Thư mục cache của pytest đổi sau mỗi lần chạy test; không thuộc checkpoint hay diff.
PYTEST_CACHE_EXCLUDE = ":(exclude,glob)**/.pytest_cache/**"
# Bytecode Python (.pyc) do lệnh được duyệt sinh ra là file nhị phân, không phải thay đổi mã;
# để lọt vào diff thì reviewer không đọc được diff.
PYCACHE_EXCLUDE = ":(exclude,glob)**/__pycache__/**"

class WorkspaceError(Exception):
    """Lỗi gốc của các thao tác trên workspace."""


class CheckpointError(WorkspaceError):
    """Lỗi khi thao tác với checkpoint (trùng tên, không tìm thấy, lỗi git)."""


class WorkspacePathViolation(WorkspaceError):
    """Đường dẫn vượt ra ngoài workspace."""


def _handle_remove_readonly(func, path, exc_info):
    """Xử lý xoá file read-only trên Windows (thường gặp trong .git/objects)."""
    try:
        os.chmod(path, stat.S_IWRITE)
        func(path)
    except Exception:
        pass


def _is_secret_or_denied_name(name: str) -> bool:
    """Xác định tên tệp hoặc thư mục có chứa bí mật cần loại bỏ khi sao chép repo."""
    low = name.lower()
    # 1. Luôn cho phép các file mẫu cấu hình
    if any(fnmatchcase(low, pat) for pat in ALLOW_NAME_PATTERNS):
        return False
    # 2. Thư mục bí mật (.ssh, .aws, .gnupg)
    if low in DENY_DIR_NAMES:
        return True
    # 3. File bí mật (.env, .env.*, *.pem, *.key, id_rsa*, .netrc, .pypirc...)
    if any(fnmatchcase(low, pat) for pat in DENY_NAME_PATTERNS):
        return True
    # 4. Thư mục/file quản lý nội bộ và cache
    if low in {".git", ".workspaces", ".agent_tests", ".venv", ".deps", "__pycache__", ".pytest_cache"}:
        return True
    if low.endswith(".pyc"):
        return True
    return False


def _safe_copy_repo(
    src_dir: Path,
    dst_dir: Path,
    repo_root: Path | None = None,
    workspace_root: Path | None = None,
    *,
    excluded_paths: frozenset[Path] = frozenset(),
) -> None:
    """Sao chép repo sang workspace một cách an toàn:

    1. Bỏ qua các file bí mật (.env, .env.*) nhưng giữ lại .env.example.
    2. Loại bỏ credential (.ssh, .aws, private keys...).
    3. Tuyệt đối không chép symlink tuyệt đối từ repo nguồn vào workspace (ngăn trỏ về repo gốc).
    4. Với symlink tương đối, chỉ giữ nếu chứng minh được nó trỏ tới đường dẫn tương ứng
       nằm an toàn bên trong workspace sau khi copy.
    5. Không dereference symlink trong bất kỳ trường hợp nào.
    """
    if repo_root is None:
        repo_root = src_dir.resolve()
    if workspace_root is None:
        workspace_root = dst_dir.resolve()

    dst_dir.mkdir(parents=True, exist_ok=True)

    for entry in os.listdir(src_dir):
        if _is_secret_or_denied_name(entry):
            continue

        src_entry = src_dir / entry
        dst_entry = dst_dir / entry
        # A workspace inside the source must never copy itself recursively.
        if src_entry == workspace_root or src_entry in excluded_paths:
            continue

        # Kiểm tra symlink: tuyệt đối không dereference
        if src_entry.is_symlink():
            try:
                link_target = os.readlink(src_entry)
                # 1. Chặn toàn bộ symlink tuyệt đối (tránh trỏ ngược về file trong repo gốc)
                if os.path.isabs(link_target) or Path(link_target).is_absolute():
                    continue

                # 2. Kiểm tra đích thực tế của symlink trong repo nguồn
                resolved_src = src_entry.resolve()
                if not resolved_src.is_relative_to(repo_root):
                    continue

                # 3. Đích không được là file/thư mục bí mật
                if resolved_src in excluded_paths or _is_secret_or_denied_name(resolved_src.name):
                    continue

                # 4. Xác minh đường dẫn mục tiêu trong workspace sau khi tạo
                # Phải nằm an toàn bên trong workspace_root
                predicted_dst = (dst_entry.parent / link_target).resolve()
                if not predicted_dst.is_relative_to(workspace_root):
                    continue

                # 5. Tạo symlink tương đối bên trong workspace
                os.symlink(link_target, dst_entry)
            except (OSError, ValueError):
                # Bỏ qua nếu lỗi hoặc hệ điều hành thiếu quyền tạo symlink
                pass
        elif src_entry.is_dir():
            # Windows junctions are directories to pathlib, even when they point outside.
            if getattr(src_entry.lstat(), "st_reparse_tag", 0) == stat.IO_REPARSE_TAG_MOUNT_POINT:
                continue
            _safe_copy_repo(
                src_entry, dst_entry, repo_root, workspace_root, excluded_paths=excluded_paths
            )
        else:
            shutil.copy2(src_entry, dst_entry)


class Workspace:
    """Workspace độc lập tại `.workspaces/<run_id>`, dùng Git bên trong để quản lý snapshot.

    Đặc điểm an toàn:
    - Sao chép repo gốc vào bản sao cô lập tại `.workspaces/<run_id>`.
    - Không đưa bí mật (.env, .env.*, .aws, .ssh, key) sang workspace; giữ lại .env.example.
    - Không dereference symlink ngoài repo nguồn.
    - Mọi thao tác git chỉ chạy bên trong bản sao; không gọi git trên repo gốc.
    - Checkpoint lưu snapshot đầy đủ qua commit và git tag nội bộ.
    - Restore khôi phục nội dung, dọn file mới (untracked) và phục hồi file đã xoá.
    - Diff trả về unified diff so với trạng thái nền (mặc định là 'base'), bao gồm cả file mới tạo.
    - PathJail ngăn chặn path traversal hoặc truy cập thoát khỏi workspace.
    """

    RUN_ID_REGEX: ClassVar[re.Pattern[str]] = re.compile(r"^[a-zA-Z0-9_\-]+$")
    CHECKPOINT_NAME_REGEX: ClassVar[re.Pattern[str]] = re.compile(r"^[a-zA-Z0-9_\-]+$")

    def __init__(
        self,
        repo_src: str | Path,
        run_id: str,
        base_dir: str | Path = ".workspaces",
        *,
        overwrite: bool = True,
        excluded_paths: frozenset[Path] = frozenset(),
    ) -> None:
        self.repo_src = Path(repo_src).resolve()
        if not self.repo_src.is_dir():
            raise WorkspaceError(
                f"Source repository không tồn tại hoặc không phải thư mục: {repo_src}"
            )

        if not self.RUN_ID_REGEX.match(run_id):
            raise ValueError(
                f"run_id không hợp lệ ({run_id!r}): "
                "chỉ được chứa chữ cái, số, gạch dưới và gạch ngang"
            )
        self.run_id = run_id

        self.base_dir = Path(base_dir).resolve()
        self.base_dir.mkdir(parents=True, exist_ok=True)

        self.path = (self.base_dir / self.run_id).resolve()
        # Xác thực path không thoát khỏi base_dir
        if self.path.parent != self.base_dir:
            raise WorkspacePathViolation(
                f"Đường dẫn workspace {self.path} vượt ra ngoài base_dir {self.base_dir}"
            )

        # Không bao giờ cho phép overwrite xóa repo nguồn hoặc thư mục cha của nó.
        # Workspace nằm bên trong repo (ví dụ: repo/.workspaces/<run_id>) vẫn hợp lệ.
        if self.path == self.repo_src or self.repo_src.is_relative_to(self.path):
            raise WorkspacePathViolation(
                f"Workspace {self.path} trùng với hoặc chứa repository nguồn {self.repo_src}; "
                "từ chối tạo/xóa workspace để bảo vệ repo gốc"
            )

        if self.path.exists():
            if overwrite:
                self._remove_tree(self.path)
            else:
                raise WorkspaceError(f"Workspace đã tồn tại tại {self.path} (overwrite=False)")

        # Sao chép an toàn nội dung repo vào workspace
        _safe_copy_repo(self.repo_src, self.path, excluded_paths=excluded_paths)

        # Khởi tạo PathJail để nhốt mọi truy cập đường dẫn bên trong workspace
        self.jail = PathJail(self.path)

        # Khởi tạo git repository độc lập bên trong workspace
        self._checkpoints: dict[str, str] = {}
        self._init_git()
        self._create_base_checkpoint()

    @classmethod
    def reopen(
        cls, repo_src: str | Path, run_id: str, base_dir: str | Path = ".workspaces"
    ) -> Workspace:
        """Attach to an existing task copy without copying, resetting or deleting files."""
        if not cls.RUN_ID_REGEX.fullmatch(run_id):
            raise ValueError("Invalid workspace run_id")
        workspace = cls.__new__(cls)
        workspace.repo_src = Path(repo_src).resolve()
        workspace.run_id = run_id
        workspace.base_dir = Path(base_dir).resolve()
        candidate = workspace.base_dir / run_id
        workspace.path = candidate.resolve()
        if (
            workspace.path.parent != workspace.base_dir
            or candidate.is_symlink()
            or workspace.repo_src.is_relative_to(workspace.path)
            or not (workspace.path / ".git").is_dir()
            or (workspace.path / ".git").is_symlink()
            or (workspace.path / ".git").resolve() != workspace.path / ".git"
        ):
            raise WorkspacePathViolation("Existing workspace is missing or unsafe")
        workspace.jail = PathJail(workspace.path)
        if Path(workspace._git("rev-parse", "--show-toplevel").strip()).resolve() != workspace.path:
            raise WorkspaceError("Git root does not match workspace")
        tags = workspace._git("tag", "--list").splitlines()
        if "base" not in tags:
            raise WorkspaceError("Workspace baseline checkpoint is missing")
        workspace._checkpoints = {"base": "base", "__base__": "__base__"}
        workspace._checkpoints.update(
            (tag.removeprefix("ckpt_"), tag) for tag in tags if tag.startswith("ckpt_")
        )
        return workspace

    def _remove_tree(self, target: Path) -> None:
        if sys.version_info >= (3, 12):
            shutil.rmtree(target, onexc=_handle_remove_readonly)
        else:
            shutil.rmtree(target, onerror=_handle_remove_readonly)

    def _git(self, *args: str) -> str:
        """Chạy git command hoàn toàn BÊN TRONG workspace copy, không bao giờ chạm repo gốc."""
        command = ["git", "-c", "core.longpaths=true"] if sys.platform == "win32" else ["git"]
        try:
            res = subprocess.run(
                [*command, *args],
                cwd=self.path,
                capture_output=True,
                text=True,
                # Diff có thể chứa tiếng Việt (UTF-8); mã mặc định của Windows (cp1252) làm hỏng.
                encoding="utf-8",
                errors="replace",
                check=True,
            )
            return res.stdout
        except subprocess.CalledProcessError as exc:
            stderr = exc.stderr.strip() if exc.stderr else str(exc)
            raise WorkspaceError(f"Lệnh Git thất bại ('git {' '.join(args)}'): {stderr}") from exc

    def _init_git(self) -> None:
        """Khởi tạo git nội bộ bên trong bản sao."""
        self._git("init", "-b", "main")
        self._git("config", "user.name", "Harness Bot")
        self._git("config", "user.email", "bot@harness.local")
        self._git("config", "commit.gpgsign", "false")
        # Checkpoints must restore the copied bytes regardless of the host Git setting.
        self._git("config", "core.autocrlf", "false")

    def _create_base_checkpoint(self) -> None:
        """Tạo checkpoint nền ban đầu (base / __base__).

        Force-add toàn bộ nội dung để snapshot giữ được cả các file bị .gitignore bỏ qua.
        """
        self._git("add", "-f", "-A")
        self._git("commit", "-m", "workspace baseline", "--allow-empty")
        self._git("tag", "-f", "base")
        self._git("tag", "-f", "__base__")
        self._checkpoints["base"] = "base"
        self._checkpoints["__base__"] = "__base__"

    def checkpoint(self, name: str) -> str:
        """Lưu trạng thái hiện tại dưới tên checkpoint.

        Tên checkpoint phải là chữ cái, số, gạch ngang, gạch dưới.
        Nếu tên đã tồn tại, raise CheckpointError.
        """
        if not name or not self.CHECKPOINT_NAME_REGEX.match(name):
            raise ValueError(
                f"Tên checkpoint không hợp lệ ({name!r}): "
                "chỉ được chứa chữ cái, số, gạch ngang, gạch dưới"
            )
        if name in self._checkpoints:
            raise CheckpointError(f"Checkpoint {name!r} đã tồn tại trong workspace")

        tag_name = f"ckpt_{name}"
        # Checkpoint phải bao gồm file ignored để restore có thể khôi phục chính xác,
        # nhưng loại trừ .deps (thư mục gói pip tạm trong workspace).
        self._git("add", "-f", "-A", "--", ".", ":!.deps", PYTEST_CACHE_EXCLUDE, PYCACHE_EXCLUDE)
        self._git("commit", "-m", f"checkpoint: {name}", "--allow-empty")
        self._git("tag", "-a", tag_name, "-m", f"checkpoint: {name}")
        self._checkpoints[name] = tag_name
        return name

    def restore(self, name: str, *, preserve_deps: bool = False) -> None:
        """Khôi phục chính xác nội dung repo về checkpoint đó.

        Kể cả khi sau checkpoint có file mới hoặc file bị xoá.
        """
        if name not in self._checkpoints:
            available = [k for k in self._checkpoints.keys() if not k.startswith("__")]
            raise CheckpointError(
                f"Không tìm thấy checkpoint {name!r}. Các checkpoint hiện có: {available}"
            )

        tag_name = self._checkpoints[name]
        self._git("reset", "--hard", tag_name)
        if preserve_deps:
            self._git("clean", "-fdx", "-e", ".deps", "-e", ".deps/**")
        else:
            self._git("clean", "-fdx")

    def diff(
        self,
        baseline: str | None = None,
        *,
        pathspecs: tuple[str, ...] = (),
        include_untracked: bool = True,
    ) -> str:
        """Trả về các thay đổi trong bản sao so với trạng thái gốc hoặc checkpoint nền.

        Mặc định so sánh với checkpoint 'base' được tạo lúc khởi tạo workspace.
        Nhận biết cả file mới tạo (untracked) bằng 'git add -N .' trước khi tính diff.
        """
        if baseline is None:
            base_tag = self._checkpoints.get("base", "base")
        else:
            if baseline not in self._checkpoints:
                raise CheckpointError(f"Checkpoint nền {baseline!r} không tồn tại để tính diff")
            base_tag = self._checkpoints[baseline]

        # Cache của pytest và bytecode không phải thay đổi mã: luôn loại khỏi diff.
        pathspecs = (*pathspecs, PYTEST_CACHE_EXCLUDE, PYCACHE_EXCLUDE)
        if not include_untracked:
            return self._git("diff", base_tag, "--", *pathspecs)

        # Đánh dấu các file untracked mới để git diff nhận biết chúng dưới dạng new file
        # Force intent-to-add để diff cũng thấy file mới bị .gitignore bỏ qua, trừ .deps/.
        self._git("add", "-f", "-N", "--", ".", ":!.deps", PYTEST_CACHE_EXCLUDE, PYCACHE_EXCLUDE)
        try:
            return self._git("diff", base_tag, "--", *pathspecs)
        finally:
            # Reset index để không làm bẩn trạng thái staging của người dùng
            self._git("reset")

    def resolve_path(self, rel_path: str) -> Path:
        """Chuyển đổi đường dẫn tương đối thành Path tuyệt đối, bảo đảm an toàn qua PathJail."""
        try:
            return self.jail.resolve(rel_path)
        except PathViolation as exc:
            raise WorkspacePathViolation(str(exc)) from exc

    def list_checkpoints(self) -> list[str]:
        """Danh sách tên các checkpoint hiện có (không bao gồm checkpoint nội bộ)."""
        return [k for k in self._checkpoints.keys() if not k.startswith("__")]

    def cleanup(self) -> None:
        """Xoá toàn bộ thư mục workspace."""
        if self.path.exists():
            self._remove_tree(self.path)

    def __enter__(self) -> Workspace:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        pass

