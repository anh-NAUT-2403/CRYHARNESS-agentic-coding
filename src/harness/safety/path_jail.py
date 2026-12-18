"""Path jail: nhốt mọi truy cập file của agent vào trong một thư mục gốc (workspace).

LLM có thể bị lừa (prompt injection) hoặc tự bịa đường dẫn, nên rào chắn nằm trong code,
không nằm trong prompt. Mọi tool đọc file đều phải đi qua `PathJail.resolve`.

Chặn:
- đường dẫn tuyệt đối, `..`, `~`, ký tự NUL, dấu `\\`
- symlink trỏ ra ngoài workspace (so sánh trên đường dẫn đã resolve thật)
- file/thư mục bí mật (denylist): `.env`, `*.pem`, `~/.ssh`, `.git/config`...
"""

from __future__ import annotations

from fnmatch import fnmatchcase
from pathlib import Path, PurePosixPath

# Tên file (khớp theo từng thành phần của đường dẫn, không phân biệt hoa thường)
DENY_NAME_PATTERNS: tuple[str, ...] = (
    ".env",
    ".env.*",
    "*.pem",
    "*.key",
    "*.p12",
    "*.pfx",
    "id_rsa*",
    "id_dsa*",
    "id_ecdsa*",
    "id_ed25519*",
    ".netrc",
    ".pypirc",
)
# File mẫu được phép dù khớp `.env.*`
ALLOW_NAME_PATTERNS: tuple[str, ...] = (".env.example", ".env.sample", ".env.template")
# Thư mục bí mật: bất kỳ thành phần nào của đường dẫn trùng tên đều bị chặn
DENY_DIR_NAMES: frozenset[str] = frozenset({".ssh", ".aws", ".gnupg", ".harness", ".git"})
# Đường dẫn cụ thể (tương đối so với gốc workspace)
DENY_REL_PATHS: frozenset[str] = frozenset({".git/config"})


class PathViolation(Exception):
    """Đường dẫn bị từ chối. `str(exc)` là lý do, an toàn để đưa lại cho LLM đọc."""


def is_denied_relative(rel: str) -> bool:
    """`rel` (posix, tương đối so với gốc) có nằm trong denylist không."""
    parts = PurePosixPath(rel).parts
    if rel.lower() in DENY_REL_PATHS:
        return True
    for part in parts:
        low = part.lower()
        if low in DENY_DIR_NAMES:
            return True
        if any(fnmatchcase(low, pat) for pat in ALLOW_NAME_PATTERNS):
            continue
        if any(fnmatchcase(low, pat) for pat in DENY_NAME_PATTERNS):
            return True
    return False


class PathJail:
    def __init__(self, root: str | Path, *, excluded_paths: frozenset[Path] = frozenset()) -> None:
        self.root = Path(root).resolve()
        self.excluded_paths = excluded_paths
        if not self.root.is_dir():
            raise NotADirectoryError(f"workspace không tồn tại: {root}")

    def resolve(self, user_path: str) -> Path:
        """Chuẩn hoá `user_path` (tương đối so với gốc) thành đường dẫn thật, hoặc ném lỗi.

        Không yêu cầu file tồn tại. Có kiểm tra symlink.
        """
        if not isinstance(user_path, str) or not user_path.strip():
            raise PathViolation("đường dẫn rỗng")
        if "\x00" in user_path:
            raise PathViolation("đường dẫn chứa ký tự NUL")
        if "\\" in user_path:
            raise PathViolation("đường dẫn không được chứa dấu '\\'; dùng '/'")
        if user_path.startswith("~"):
            raise PathViolation("không hỗ trợ '~'; chỉ dùng đường dẫn tương đối trong repo")
        pure = PurePosixPath(user_path)
        if pure.is_absolute():
            raise PathViolation("không cho phép đường dẫn tuyệt đối; dùng đường dẫn tương đối")
        if ".." in pure.parts:
            raise PathViolation("không cho phép '..' trong đường dẫn")

        try:
            real = (self.root / pure).resolve()
        except (OSError, RuntimeError):  # symlink vòng lặp (Python < 3.13 ném RuntimeError)
            raise PathViolation("không resolve được đường dẫn (symlink vòng lặp?)") from None
        if not real.is_relative_to(self.root):
            raise PathViolation("đường dẫn trỏ ra ngoài workspace")
        if any(real.is_relative_to(path) for path in self.excluded_paths):
            raise PathViolation("đường dẫn bị chặn trong workspace")
        rel = real.relative_to(self.root).as_posix()
        if rel != "." and is_denied_relative(rel):
            raise PathViolation("đường dẫn nằm trong danh sách bí mật bị chặn")
        # Kiểm tra cả dạng chưa resolve: symlink tên vô hại nhưng trỏ tới nơi bị chặn
        # đã bị bắt ở trên (vì `real` là đích thật); ngược lại tên bị chặn thì chặn luôn.
        if is_denied_relative(pure.as_posix()):
            raise PathViolation("đường dẫn nằm trong danh sách bí mật bị chặn")
        return real

    def relative(self, path: Path) -> str:
        """Đường dẫn posix tương đối so với gốc, cho đường dẫn đã resolve."""
        return path.relative_to(self.root).as_posix()

    def is_denied(self, path: Path) -> bool:
        """Dùng khi duyệt thư mục: `path` đã nằm trong workspace, có bị denylist không."""
        try:
            real = path.resolve()
            rel = real.relative_to(self.root).as_posix()
            literal = path.relative_to(self.root).as_posix()
        except (ValueError, OSError, RuntimeError):
            return True
        return (
            is_denied_relative(rel)
            or is_denied_relative(literal)
            or any(real.is_relative_to(excluded) for excluded in self.excluded_paths)
        )

