"""Chạy test pytest an toàn trong môi trường cô lập cấp hệ điều hành (UC-03 phrase 1).

Đặc điểm an toàn:
1. Cô lập mạng ở cấp hệ điều hành (bắt buộc, fail closed):
   - Trên Linux: Bắt buộc network/PID namespaces; kernel thu hồi mọi descendant khi pytest thoát.
   - Trên macOS: Yêu cầu Docker; sandbox-exec chỉ chặn mạng, không giữ được detached descendant.
   - Trên Windows: Yêu cầu môi trường container/sandbox đã tắt mạng (như Docker --network none). Nếu không có, từ chối chạy an toàn.
   - Phòng vệ theo chiều sâu: Vẫn nạp sitecustomize.py chặn socket runtime và xoá toàn bộ biến proxy.
2. Giới hạn thời gian (cố định tối đa 120 giây):
   - Caller không thể đặt timeout > 120s hoặc vô hiệu hoá timeout.
   - Khi hết hạn: Dừng pytest và toàn bộ cây tiến trình con qua psutil / taskkill / SIGKILL, cưỡng bức đóng pipe nếu tiến trình con giữ pipe, bảo đảm hàm trả về hữu hạn.
3. Làm sạch môi trường:
   - HOME / USERPROFILE / TMP / TEMP / TMPDIR trỏ vào thư mục tạm cô lập của lượt chạy.
   - Xoá sạch mọi biến môi trường chứa API key, token, password, credential, secret.
   - Không cho phép caller truyền extra_env tuỳ ý để phục hồi secret hoặc proxy.
4. Kiểm tra target:
   - Chỉ cho phép đường dẫn test nằm trong workspace; chặn path traversal và đường dẫn ngoài workspace.
5. Làm sạch kết quả:
   - Che giấu mọi giá trị bí mật khỏi traceback, error_message, stdout, stderr qua redact_secret_values; giới hạn độ dài traceback <= 800 ký tự.
"""

from __future__ import annotations

import ctypes
import json
import os
import re
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import threading
import time
import uuid
import xml.etree.ElementTree as ET
from ctypes import wintypes
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar, Literal

from harness.cancellation import OperationStopped
from harness.safety.path_jail import PathJail, PathViolation
from harness.safety.redaction import redact_secret_values

MAX_TIMEOUT_SECONDS: float = 120.0


class RunnerError(Exception):
    """Lỗi khởi chạy hoặc thực thi của test runner."""


class InvalidTargetError(RunnerError, ValueError):
    """Đường dẫn target kiểm thử không hợp lệ (thoát khỏi workspace hoặc không tồn tại)."""


class InvalidDockerImageError(RunnerError, ValueError):
    """Docker image reference không hợp lệ hoặc chứa cú pháp cờ lệnh CLI."""


class NetworkIsolationUnavailableError(RunnerError):
    """Ném ra khi môi trường hiện tại không hỗ trợ cơ chế cô lập mạng ở cấp hệ điều hành."""


class _WindowsBasicLimitInformation(ctypes.Structure):
    _fields_ = [
        ("PerProcessUserTimeLimit", ctypes.c_longlong),
        ("PerJobUserTimeLimit", ctypes.c_longlong),
        ("LimitFlags", wintypes.DWORD),
        ("MinimumWorkingSetSize", ctypes.c_size_t),
        ("MaximumWorkingSetSize", ctypes.c_size_t),
        ("ActiveProcessLimit", wintypes.DWORD),
        ("Affinity", ctypes.c_size_t),
        ("PriorityClass", wintypes.DWORD),
        ("SchedulingClass", wintypes.DWORD),
    ]


class _WindowsIoCounters(ctypes.Structure):
    _fields_ = [(name, ctypes.c_ulonglong) for name in (
        "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
        "ReadTransferCount", "WriteTransferCount", "OtherTransferCount",
    )]


class _WindowsExtendedLimitInformation(ctypes.Structure):
    _fields_ = [
        ("BasicLimitInformation", _WindowsBasicLimitInformation),
        ("IoInfo", _WindowsIoCounters),
        ("ProcessMemoryLimit", ctypes.c_size_t),
        ("JobMemoryLimit", ctypes.c_size_t),
        ("PeakProcessMemoryUsed", ctypes.c_size_t),
        ("PeakJobMemoryUsed", ctypes.c_size_t),
    ]


class _WindowsKillOnCloseJob:
    """Gắn tiến trình pytest vào Windows Job Object để đóng toàn bộ cây tiến trình an toàn."""

    _JOB_OBJECT_EXTENDED_LIMIT_INFORMATION = 9
    _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000

    def __init__(self, process: subprocess.Popen[str]) -> None:
        self._kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        self._kernel32.CreateJobObjectW.argtypes = [wintypes.LPVOID, wintypes.LPCWSTR]
        self._kernel32.CreateJobObjectW.restype = wintypes.HANDLE
        self._kernel32.SetInformationJobObject.argtypes = [
            wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD,
        ]
        self._kernel32.SetInformationJobObject.restype = wintypes.BOOL
        self._kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        self._kernel32.AssignProcessToJobObject.restype = wintypes.BOOL
        self._kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        self._kernel32.CloseHandle.restype = wintypes.BOOL

        self._handle = self._kernel32.CreateJobObjectW(None, None)
        if not self._handle:
            raise OSError(ctypes.get_last_error(), "CreateJobObjectW failed")
        limits = _WindowsExtendedLimitInformation()
        limits.BasicLimitInformation.LimitFlags = self._JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        ok = self._kernel32.SetInformationJobObject(
            self._handle,
            self._JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
            ctypes.byref(limits),
            ctypes.sizeof(limits),
        )
        if not ok:
            self.close()
            raise OSError(ctypes.get_last_error(), "SetInformationJobObject failed")

        process_handle = getattr(process, "_handle", None)
        if not isinstance(process_handle, int) or not self._kernel32.AssignProcessToJobObject(
            self._handle, wintypes.HANDLE(process_handle)
        ):
            self.close()
            raise OSError(ctypes.get_last_error(), "AssignProcessToJobObject failed")

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._kernel32.CloseHandle(self._handle)
            self._handle = None


class _ProcessTreeMonitor:
    """Ghi nhận descendants đã xác minh từ process tree, không nhận PID từ test/file."""

    def __init__(self, root_pid: int) -> None:
        self.root_pid = root_pid
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._identities: dict[int, float] = {}
        self._thread = threading.Thread(target=self._watch, daemon=True)
        self._thread.start()

    def _watch(self) -> None:
        try:
            import psutil
        except ImportError:
            return
        while not self._stop.is_set():
            try:
                descendants = psutil.Process(self.root_pid).children(recursive=True)
                found = {child.pid: child.create_time() for child in descendants}
                with self._lock:
                    self._identities.update(found)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
            self._stop.wait(0.02)

    def stop_and_kill(self, timeout: float) -> None:
        self._stop.set()
        self._thread.join(timeout=min(0.05, max(0.0, timeout)))
        with self._lock:
            identities = list(self._identities.items())
        try:
            import psutil
        except ImportError:
            return
        for pid, expected_create_time in identities:
            try:
                process = psutil.Process(pid)
                if abs(process.create_time() - expected_create_time) <= 0.01:
                    process.kill()
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue


def _handle_remove_readonly(func, path, exc_info):
    """Xử lý xoá file read-only trên Windows."""
    try:
        os.chmod(path, stat.S_IWRITE)
        func(path)
    except Exception:
        pass


def kill_process_tree(
    pid: int,
    timeout: float | None = None,
    *,
    process_group_id: int | None = None,
) -> None:
    """Dừng tiến trình và toàn bộ cây tiến trình con một cách triệt để, không để lại tiến trình mồ côi.

    Args:
        pid: ID của tiến trình cần dừng.
        timeout: Thời gian tối đa (giây) cho phép chờ tiến trình kết thúc.
                 Nếu None, dùng mặc định 1.0s. Nếu <= 0, gửi tín hiệu dừng ngay mà không chờ.
    """
    wait_timeout = max(0.0, timeout) if timeout is not None else 1.0

    # Popen uses start_new_session=True on POSIX, so pid is also its process-group ID.
    # Kill the group even if pytest has exited; a background child may still be alive.
    if process_group_id is not None and os.name != "nt":
        try:
            os.killpg(process_group_id, signal.SIGKILL)
        except ProcessLookupError:
            pass
        except OSError:
            try:
                os.kill(process_group_id, signal.SIGKILL)
            except OSError:
                pass
        return

    # 1. Thử dùng psutil nếu khả dụng. Nếu tiến trình cha đã thoát, không quét
    # PID hệ thống theo PPID vì PID có thể đã được tái sử dụng. Windows dùng Job Object.
    psutil_success = False
    try:
        import psutil

        parent = None
        try:
            parent = psutil.Process(pid)
            children = parent.children(recursive=True)
        except psutil.NoSuchProcess:
            parent = None
            children = []

        for child in reversed(children):
            try:
                child.kill()
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        if parent is not None:
            try:
                parent.kill()
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass

        wait_for = children + ([parent] if parent is not None else [])
        if wait_timeout > 0 and wait_for:
            _, alive = psutil.wait_procs(wait_for, timeout=wait_timeout)
            # [Vấn đề 2] Vòng kill thứ hai: gửi SIGKILL lần nữa cho tiến trình vẫn còn sống
            for proc in alive:
                try:
                    proc.kill()
                except Exception:
                    pass
            # Chờ thêm lần cuối đảm bảo tất cả đã kết thúc (tránh tiến trình mồ côi)
            if alive:
                final_wait = min(1.0, wait_timeout)
                _, still_alive = psutil.wait_procs(alive, timeout=final_wait)
                # Nếu vẫn còn sống: ghi nhận nhưng không throw exception (best-effort)
                for proc in still_alive:
                    try:
                        proc.kill()
                    except Exception:
                        pass
        psutil_success = True
    except Exception:
        pass

    # 2. Dự phòng theo hệ điều hành (không phụ thuộc riêng vào psutil)
    if not psutil_success:
        if sys.platform == "win32":
            if wait_timeout > 0:
                try:
                    subprocess.run(
                        ["taskkill", "/F", "/T", "/PID", str(pid)],
                        capture_output=True,
                        timeout=min(3.0, wait_timeout),
                        check=False,
                    )
                except Exception:
                    pass
            else:
                # Ngân sách chờ <= 0: Dừng ngay lập tức không chờ (non-waiting termination)
                try:
                    subprocess.Popen(
                        ["taskkill", "/F", "/T", "/PID", str(pid)],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                except Exception:
                    pass
                try:
                    os.kill(pid, signal.SIGTERM)
                except Exception:
                    pass
        else:
            try:
                pgid = os.getpgid(pid)
                os.killpg(pgid, signal.SIGKILL)
            except Exception:
                try:
                    os.kill(pid, signal.SIGKILL)
                except Exception:
                    pass


_DOCKER_IMAGE_FORBIDDEN_CHARS: frozenset[str] = frozenset('=;"\'`$<>|&\\{}()[]!*?~#')

_DOCKER_IMAGE_REGEX: re.Pattern[str] = re.compile(
    r"^(?:(?:(?=[a-zA-Z0-9-]{1,253}\b)(?:[a-zA-Z0-9](?:[a-zA-Z0-9-]*[a-zA-Z0-9])?\.)+[a-zA-Z0-9](?:[a-zA-Z0-9-]*[a-zA-Z0-9])?|localhost)(?::[0-9]+)?/)?"
    r"[a-z0-9]+(?:(?:[._]|__|[-]+)[a-z0-9]+)*(?:/[a-z0-9]+(?:(?:[._]|__|[-]+)[a-z0-9]+)*)*"
    r"(?::[a-zA-Z0-9_][a-zA-Z0-9_.-]{0,127})?"
    r"(?:@[a-zA-Z0-9_+.-]+:[a-fA-F0-9]{32,})?$",
    re.IGNORECASE,
)


def validate_docker_image(image: str) -> str:
    """Xác thực Docker/OCI image reference, từ chối cờ CLI và các định dạng không an toàn."""
    if not isinstance(image, str):
        raise InvalidDockerImageError(
            f"Docker image reference phải là chuỗi (str), nhận được: {type(image).__name__}"
        )
    trimmed = image.strip()
    if not trimmed:
        raise InvalidDockerImageError("Docker image reference không được rỗng")
    if image != trimmed or any(c.isspace() for c in image):
        raise InvalidDockerImageError(
            f"Docker image reference không được chứa ký tự khoảng trắng: {image!r}"
        )
    if image.startswith("-"):
        raise InvalidDockerImageError(
            f"Docker image reference không được bắt đầu bằng dấu gạch ngang (nguy cơ cờ CLI injection): {image!r}"
        )
    if any(c in _DOCKER_IMAGE_FORBIDDEN_CHARS for c in image):
        raise InvalidDockerImageError(
            f"Docker image reference chứa ký tự bị cấm hoặc cú pháp cờ lệnh: {image!r}"
        )
    if not _DOCKER_IMAGE_REGEX.match(image):
        raise InvalidDockerImageError(
            f"Docker image reference không đúng định dạng OCI/Docker hợp lệ: {image!r}"
        )
    return image


DEFAULT_PYTEST_VERSION = "8.3.4"
DEFAULT_DOCKER_IMAGE: str = f"harness-test-runner:py312-pytest{DEFAULT_PYTEST_VERSION}"
_GLOBAL_DOCKER_IMAGE: str | None = None


def set_default_docker_image(image: str | None) -> None:
    """Cấu hình Docker image mặc định ở cấp ứng dụng/project cho test runner."""
    global _GLOBAL_DOCKER_IMAGE
    if image is not None:
        _GLOBAL_DOCKER_IMAGE = validate_docker_image(image)
    else:
        _GLOBAL_DOCKER_IMAGE = None


# Chỉ cho phép các cờ giới hạn tài nguyên / quyền đã biết, không cho chèn cờ tuỳ ý (vd. -v).
_RESOURCE_LIMIT_FLAG = re.compile(
    r"^--(?:memory|memory-swap|cpus|pids-limit)=[0-9.]+[kmg]?$"
    r"|^--cap-drop=ALL$|^--security-opt=no-new-privileges$"
)


def validate_resource_limits(flags) -> list[str]:
    checked = []
    for flag in flags:
        if not isinstance(flag, str) or not _RESOURCE_LIMIT_FLAG.match(flag):
            raise ValueError(f"cờ giới hạn tài nguyên không hợp lệ: {flag!r}")
        checked.append(flag)
    return checked


def get_default_docker_image() -> str:
    """Lấy Docker image được cấu hình (thứ tự: cấu hình ứng dụng -> biến môi trường -> mặc định)."""
    raw = _GLOBAL_DOCKER_IMAGE or os.environ.get("HARNESS_DOCKER_IMAGE") or DEFAULT_DOCKER_IMAGE
    return validate_docker_image(raw)


class TimeoutClock:
    """Đồng hồ đếm ngược thống nhất cho toàn bộ lượt chạy (single deadline)."""

    def __init__(self, timeout_seconds: float) -> None:
        self.timeout_seconds = timeout_seconds
        self.start_time = time.monotonic()
        self.deadline = self.start_time + timeout_seconds

    def remaining(self) -> float:
        """Thời gian còn lại tính đến deadline (giây, tối thiểu 0.0)."""
        return max(0.0, self.deadline - time.monotonic())

    def elapsed(self) -> float:
        """Tổng thời gian đã trôi qua kể từ khi bắt đầu (giây)."""
        return time.monotonic() - self.start_time

    def is_expired(self) -> bool:
        """Kiểm tra deadline đã hết hạn chưa."""
        return self.deadline <= time.monotonic()


DEFAULT_CLEANUP_BUDGET: float = 5.0
MIN_TASKKILL_TIMEOUT: float = 0.05
MIN_CONTAINER_CLEANUP_TIMEOUT: float = 0.05
MIN_TEARDOWN_RESERVE: float = 0.10  # 0.05s dừng tiến trình (taskkill fallback) + 0.05s dọn container


def _calculate_cleanup_reserve(
    total_timeout: float,
    remaining: float | None = None,
    *,
    has_container: bool = True,
) -> float:
    """Tính toán ngân sách thời gian dự phòng cho khâu cleanup nằm trong giới hạn toàn lượt.

    Ngân sách cleanup được trích trước từ tổng thời gian timeout để bảo đảm
    các thao tác dọn dẹp (như dừng tiến trình và docker rm -f) hoàn tất mà không
    làm tổng thời gian chạy vượt quá deadline.

    Bao gồm thời gian tối thiểu của fallback taskkill trên Windows (0.05s) và dọn container (0.05s nếu có).

    Quy tắc:
    - Nếu remaining <= 0: trả về 0.0 (không cấp ngân sách ảo khi đã hết hạn).
    - Không bao giờ trả về giá trị lớn hơn remaining khi remaining được cung cấp.
    """
    if remaining is not None and remaining <= 0:
        return 0.0
    min_teardown = MIN_TEARDOWN_RESERVE if has_container else MIN_TASKKILL_TIMEOUT
    base_reserve = min(DEFAULT_CLEANUP_BUDGET, max(min_teardown, min(0.25, total_timeout * 0.2)))
    reserve = min(DEFAULT_CLEANUP_BUDGET, max(base_reserve, total_timeout * 0.1))
    if remaining is not None:
        reserve = min(reserve, remaining)
    return reserve


def _format_docker_mount_path(host_path: Path) -> str:
    """Chuẩn hoá đường dẫn host khi mount volume vào Docker container (-v).

    Bảo đảm tương thích với Docker Desktop trên Windows và POSIX:
    - Chuyển dấu phân cách thư mục thành dấu gạch chéo xuôi '/'.
    - Tránh các lỗi liên quan đến ký tự phân tách '\\' trên Windows.
    """
    return host_path.resolve().as_posix()


def _coverage_args(module: str, report_dir: str, *, basetemp: str) -> list[str]:
    module_dir = module.rpartition("/")[0] or "."
    return [
        "-p",
        "no:cacheprovider",
        "--rootdir=.",
        "--confcutdir=.",
        f"--basetemp={basetemp}",
        "--cov-reset",
        f"--cov={module_dir}",
        "--cov-branch",
        "--cov-fail-under=0",
        f"--cov-report=json:{report_dir}/coverage.json",
    ]


class NetworkIsolationProvider:
    """Giao diện trừu tượng cho cơ chế cô lập mạng ở cấp hệ điều hành."""

    name: str = "none"
    is_container: bool = False

    def is_available(self, timeout: float = 2.0) -> bool:
        """Kiểm tra cơ chế cô lập mạng có khả dụng và hoạt động được trên hệ thống này không."""
        raise NotImplementedError

    def verify_ready(self, timeout: float = 15.0) -> None:
        """Xác minh môi trường của provider đã sẵn sàng trước khi thực thi."""
        pass

    def wrap_command(self, cmd: list[str], root_path: Path | None = None) -> list[str]:
        """Bọc câu lệnh chạy pytest bên trong ranh giới cô lập mạng của HĐH."""
        return cmd

    def build_command(
        self,
        root_path: Path,
        sandbox_tmp: Path,
        target_args: list[str],
        env: dict[str, str],
        container_name: str | None = None,
        *,
        coverage_module: str | None = None,
    ) -> tuple[list[str], dict[str, str], Path]:
        """Xây dựng câu lệnh thực thi, môi trường và thư mục làm việc cho subprocess."""
        junit_xml = sandbox_tmp / "report.xml"
        base_cmd = [
            sys.executable, "-m", "pytest", "-p", "harness_nodeids",
            f"--junitxml={junit_xml}",
        ]
        if coverage_module is not None:
            base_cmd.extend(
                _coverage_args(
                    coverage_module, sandbox_tmp.as_posix(),
                    basetemp=(sandbox_tmp / "tmp" / "pytest").as_posix(),
                )
            )
            env = {**env, "COVERAGE_FILE": str(sandbox_tmp / "coverage.data")}
        if target_args:
            base_cmd.extend(target_args)
        cmd = self.wrap_command(base_cmd, root_path=root_path)
        return cmd, env, root_path

    def cleanup_container(self, container_name: str | None, timeout: float = DEFAULT_CLEANUP_BUDGET) -> bool:
        """Dọn dẹp container nếu provider sử dụng container engine."""
        return True

    def describe_requirement(self) -> str:
        """Mô tả điều kiện cần để kích hoạt cơ chế cô lập mạng trên hệ thống này."""
        return ""


class LinuxNamespaceProvider(NetworkIsolationProvider):
    """Cô lập mạng và vòng đời tiến trình bằng network/PID namespaces trên Linux.

    Pytest là PID 1 trong namespace riêng. Khi nó thoát hoặc bị kill, kernel
    tự dừng mọi descendant, kể cả double-fork, setsid và tiến trình đã mồ côi.
    --kill-child còn bảo đảm PID 1 bị dừng khi launcher unshare bị kill.
    /proc riêng giữ việc tìm PID và quản lý subprocess bên trong repo chính xác.
    """

    name: str = "linux_unshare"

    def __init__(self) -> None:
        self._cmd_prefix: list[str] | None = None

    def is_available(self, timeout: float = 2.0) -> bool:
        self._cmd_prefix = None
        if not sys.platform.startswith("linux"):
            return False
        if not shutil.which("unshare"):
            return False
        deadline = time.monotonic() + max(0.0, timeout)
        prefix = [
            "unshare", "--net", "--pid", "--fork", "--kill-child=SIGKILL", "--mount-proc",
        ]
        # Try an unprivileged user namespace first, then a privileged host.
        # Both paths must provide the full containment boundary, not just network.
        for user_flags in (["--map-root-user"], []):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            candidate = prefix + user_flags
            try:
                res = subprocess.run(
                    [*candidate, "true"],
                    capture_output=True,
                    timeout=min(1.0, remaining),
                )
                if res.returncode == 0:
                    self._cmd_prefix = candidate
                    return True
            except (OSError, subprocess.TimeoutExpired):
                continue
        return False

    def wrap_command(self, cmd: list[str], root_path: Path | None = None) -> list[str]:
        if self._cmd_prefix is None:
            raise NetworkIsolationUnavailableError(self.describe_requirement())
        return self._cmd_prefix + cmd

    def describe_requirement(self) -> str:
        return (
            "Linux hỗ trợ unshare với network/PID namespaces, --mount-proc và "
            "--kill-child=SIGKILL; nếu không, cần Docker với image đã chuẩn bị"
        )


class MacOSSandboxProvider(NetworkIsolationProvider):
    """Network-only legacy helper; public runner uses Docker for macOS cleanup."""

    name: str = "macos_sandbox"

    PROFILE: ClassVar[str] = (
        "(version 1)(deny default)(allow process-exec)(allow file-read*)(allow file-write*)(deny network*)"
    )

    def is_available(self, timeout: float = 2.0) -> bool:
        if sys.platform != "darwin":
            return False
        if not shutil.which("sandbox-exec"):
            return False
        sub_timeout = max(0.05, min(1.0, timeout))
        try:
            res = subprocess.run(
                ["sandbox-exec", "-p", self.PROFILE, "true"],
                capture_output=True,
                timeout=sub_timeout,
            )
            return res.returncode == 0
        except Exception:
            return False

    def wrap_command(self, cmd: list[str], root_path: Path | None = None) -> list[str]:
        return ["sandbox-exec", "-p", self.PROFILE] + cmd

    def describe_requirement(self) -> str:
        return "macOS 'sandbox-exec' với profile (deny network*)"


class DockerContainerProvider(NetworkIsolationProvider):
    """Cô lập mạng bằng Docker container chạy với cờ '--network none'.

    Đặc điểm vận hành an toàn:
    - Image chỉ định: python:3.12-slim (hoặc image cấu hình có sẵn dependencies của repo).
    - Không thể tự tải package qua Internet (do --network none), dependencies phải được cài đặt
      sẵn trong image cơ sở hoặc mount từ virtualenv đã chuẩn bị.
    - Mount workspace host vào /workspace và sandbox_tmp host vào /sandbox_tmp.
    - Chạy 'python -m pytest' bằng Python nội bộ của container (không dùng sys.executable host).
    - Đặt HOME ở /sandbox_tmp/home và dùng /tmp trong container cho file tạm của test.
    - Chuyển sitecustomize.py vào /sandbox_tmp/sitecustomize và đặt PYTHONPATH=/sandbox_tmp/sitecustomize:/workspace/src:/workspace.
    - Lưu JUnit XML vào /sandbox_tmp/report.xml để host thu thập sau khi container kết thúc.
    - Tự động dừng và xoá container (--name, docker rm -f) khi timeout, lỗi hoặc kết thúc.
    """

    name: str = "docker_container"
    is_container: bool = True

    def __init__(self, image: str | None = None, resource_limits: tuple[str, ...] = ()) -> None:
        raw = image if image is not None else get_default_docker_image()
        self.image: str = validate_docker_image(raw)
        self.last_cleanup_error: str | None = None
        # Cờ giới hạn tài nguyên thêm vào `docker run` (rỗng = hành vi cũ). MCP UC-11 dùng.
        self.resource_limits = tuple(validate_resource_limits(resource_limits))

    def is_available(self, timeout: float = 2.0) -> bool:
        """Tự xác minh Docker daemon có đang chạy và hoạt động được không."""
        if not shutil.which("docker"):
            return False
        sub_timeout = max(0.05, min(2.0, timeout))
        try:
            res = subprocess.run(
                ["docker", "info"],
                capture_output=True,
                timeout=sub_timeout,
                check=False,
            )
            return res.returncode == 0
        except Exception:
            return False

    def wrap_command(self, cmd: list[str], root_path: Path | None = None) -> list[str]:
        prefix = ["docker", "run", "--rm", "--network", "none", "--pull=never"]
        if root_path:
            prefix.extend(["-v", f"{_format_docker_mount_path(root_path)}:/workspace", "-w", "/workspace"])
        prefix.append(self.image)
        if cmd and (cmd[0] == sys.executable or cmd[0].endswith("python") or cmd[0].endswith("python.exe")):
            inner_cmd = ["python"] + cmd[1:]
        else:
            inner_cmd = cmd
        return prefix + inner_cmd

    def verify_ready(self, timeout: float = 15.0) -> None:
        """Xác minh hình ảnh Docker có sẵn cục bộ và đã cài đặt pytest (pre-flight checks)."""
        if timeout <= 0:
            raise TimeoutError("Deadline hết hạn trước khi tiền kiểm tra Docker image")

        start_time = time.monotonic()

        # 1. Kiểm tra image có tồn tại cục bộ hay không (không pull qua mạng)
        inspect_timeout = max(0.05, min(5.0, timeout))
        try:
            res_inspect = subprocess.run(
                ["docker", "image", "inspect", self.image],
                capture_output=True,
                text=True,
                timeout=inspect_timeout,
                check=False,
            )
            if res_inspect.returncode != 0:
                raise NetworkIsolationUnavailableError(
                    f"Docker image '{self.image}' không tồn tại cục bộ trên host. "
                    "Vì container test bắt buộc chạy với '--network none' và '--pull=never', "
                    "Docker không thể tự động pull image từ registry khi thực thi. "
                    f"Vui lòng build image trước (ví dụ: 'docker build -t {self.image} .') "
                    "hoặc pull image về máy host trước khi chạy test."
                )
        except subprocess.TimeoutExpired as exc:
            elapsed = time.monotonic() - start_time
            if elapsed >= timeout:
                raise TimeoutError("Deadline hết hạn trong khi kiểm tra Docker image") from exc
            raise NetworkIsolationUnavailableError(
                f"Quá thời gian kiểm tra Docker image '{self.image}' bằng 'docker image inspect'."
            ) from exc
        except NetworkIsolationUnavailableError:
            raise
        except Exception as exc:
            raise NetworkIsolationUnavailableError(
                f"Lỗi khi kiểm tra Docker image '{self.image}': {exc}"
            ) from exc

        # 2. Kiểm tra pytest đã được cài đặt sẵn bên trong image
        remaining_timeout = timeout - (time.monotonic() - start_time)
        if remaining_timeout <= 0:
            raise TimeoutError("Deadline hết hạn trước khi kiểm tra pytest trong container")

        pytest_timeout = max(0.05, min(10.0, remaining_timeout))
        try:
            res_pytest = subprocess.run(
                [
                    "docker",
                    "run",
                    "--rm",
                    "--network",
                    "none",
                    "--pull=never",
                    self.image,
                    "python",
                    "-m",
                    "pytest",
                    "--version",
                ],
                capture_output=True,
                text=True,
                timeout=pytest_timeout,
                check=False,
            )
            if res_pytest.returncode != 0:
                err_detail = (res_pytest.stderr or res_pytest.stdout or "").strip()
                raise NetworkIsolationUnavailableError(
                    f"Docker image '{self.image}' không có sẵn pytest hoặc không thể chạy pytest "
                    f"trong môi trường offline ('python -m pytest --version' thất bại). "
                    "Do container chạy ở chế độ cô lập hoàn toàn ('--network none'), không thể "
                    "cài đặt dependencies bằng 'pip install' khi đang chạy test. "
                    f"Chi tiết lỗi: {err_detail}. "
                    "Vui lòng cài đặt sẵn pytest và các dependencies của repository vào Docker image."
                )
        except subprocess.TimeoutExpired as exc:
            elapsed = time.monotonic() - start_time
            if elapsed >= timeout:
                raise TimeoutError("Deadline hết hạn trong khi kiểm tra pytest trong Docker image") from exc
            raise NetworkIsolationUnavailableError(
                f"Quá thời gian kiểm tra pytest trong Docker image '{self.image}'."
            ) from exc
        except NetworkIsolationUnavailableError:
            raise
        except Exception as exc:
            raise NetworkIsolationUnavailableError(
                f"Lỗi khi xác minh pytest trong Docker image '{self.image}': {exc}"
            ) from exc

    def build_command(
        self,
        root_path: Path,
        sandbox_tmp: Path,
        target_args: list[str],
        env: dict[str, str],
        container_name: str | None = None,
        *,
        coverage_module: str | None = None,
    ) -> tuple[list[str], dict[str, str], Path]:
        """Xây dựng câu lệnh docker run hoàn chỉnh cho container cô lập mạng."""
        ws_mount = f"{_format_docker_mount_path(root_path)}:/workspace"
        tmp_mount = f"{_format_docker_mount_path(sandbox_tmp)}:/sandbox_tmp"

        # Chuẩn hoá target kiểm thử bên trong container (/workspace)
        container_targets: list[str] = []
        for t in target_args:
            parts = t.split("::", 1)
            file_part = parts[0]
            sub_part = f"::{parts[1]}" if len(parts) > 1 else ""
            try:
                p = Path(file_part)
                if p.is_absolute() and p.is_relative_to(root_path):
                    rel_file = p.relative_to(root_path).as_posix()
                    container_targets.append(f"{rel_file}{sub_part}")
                    continue
            except Exception:
                pass
            container_targets.append(file_part.replace("\\", "/") + sub_part)

        # Lệnh chạy pytest bằng Python bên trong container
        inner_cmd = [
            "python",
            "-m",
            "pytest",
            "-p", "harness_nodeids",
            "--junitxml=/sandbox_tmp/report.xml",
        ]
        if coverage_module is not None:
            inner_cmd.extend(
                _coverage_args(coverage_module, "/sandbox_tmp", basetemp="/tmp/harness-pytest")
            )
        inner_cmd.extend(container_targets)

        cmd = ["docker", "run", "--rm", "--network", "none", "--pull=never"]
        if container_name:
            cmd.extend(["--name", container_name, "--label", f"harness_run={container_name}"])

        # Pytest's temporary capture files need container filesystem semantics on Windows.
        cmd.extend([
            "-v", ws_mount,
            "-v", tmp_mount,
            "-w", "/workspace",
            "-e", "HOME=/sandbox_tmp/home",
            "-e", "USERPROFILE=/sandbox_tmp/home",
            "-e", "TMP=/tmp",
            "-e", "TEMP=/tmp",
            "-e", "TMPDIR=/tmp",
            "-e", "PYTHONPATH=/sandbox_tmp/sitecustomize:/workspace/.deps:/workspace/src:/workspace",
            "-e", "PYTHONDONTWRITEBYTECODE=1",
            "-e", "PYTHONPYCACHEPREFIX=/sandbox_tmp/pycache",
        ])
        if coverage_module is not None:
            cmd.extend(["-e", "COVERAGE_FILE=/sandbox_tmp/coverage.data"])
        cmd.extend(self.resource_limits)
        cmd.extend([self.image, *inner_cmd])

        return cmd, env, root_path

    def cleanup_container(self, container_name: str | None, timeout: float = DEFAULT_CLEANUP_BUDGET) -> bool:
        """Dừng và xoá cưỡng bức container do Docker daemon tạo ra khi timeout hoặc kết thúc.

        Returns:
            True nếu container đã được xác nhận xoá hoặc không tồn tại.
            False nếu lệnh dọn dẹp thất bại, hết timeout hoặc daemon không phản hồi.
        """
        self.last_cleanup_error = None
        if not container_name:
            return True

        if timeout <= 0:
            self.last_cleanup_error = f"Ngân sách thời gian dọn dẹp không đủ (timeout={timeout}s <= 0)"
            return False

        # Giới hạn trong ngân sách thời gian hữu hạn, không ép mức tối thiểu vượt timeout caller truyền vào
        cleanup_timeout = min(DEFAULT_CLEANUP_BUDGET, timeout)
        try:
            res = subprocess.run(
                ["docker", "rm", "-f", container_name],
                capture_output=True,
                timeout=cleanup_timeout,
                check=False,
                text=True,
            )
            if res.returncode == 0:
                return True

            stderr = (res.stderr or "").strip()
            stdout = (res.stdout or "").strip()
            combined = f"{stderr} {stdout}".lower()
            if "no such container" in combined:
                return True

            self.last_cleanup_error = (
                f"docker rm -f thất bại (exit code {res.returncode}): {stderr or stdout or 'unknown error'}"
            )
            return False
        except subprocess.TimeoutExpired:
            self.last_cleanup_error = f"docker rm -f bị timeout sau {cleanup_timeout}s"
            return False
        except Exception as exc:
            self.last_cleanup_error = f"Lỗi khi thực thi docker rm -f: {exc}"
            return False

    def describe_requirement(self) -> str:
        return (
            f"Docker daemon đang hoạt động và hỗ trợ chạy container với cờ '--network none' "
            f"(image: '{self.image}'). "
            "Lưu ý: Do container không có mạng, dependencies của repo mục tiêu cần được cài đặt "
            "sẵn trong image cơ sở hoặc mount từ virtualenv đã chuẩn bị."
        )


class WindowsContainerProvider(NetworkIsolationProvider):
    """Đại diện cho môi trường Windows khi không có container cô lập mạng tự xác minh được."""

    name: str = "windows_container"

    def is_available(self, timeout: float = 2.0) -> bool:
        # Tuyệt đối không chấp nhận cờ hoặc biến môi trường do caller tự cung cấp.
        # Windows user-mode thông thường không có unprivileged network namespace cấp kernel.
        return False

    def wrap_command(self, cmd: list[str], root_path: Path | None = None) -> list[str]:
        return cmd

    def describe_requirement(self) -> str:
        return (
            "Windows yêu cầu Docker hoặc môi trường container thực tế với chính sách ngắt mạng '--network none'. "
            "Windows user-mode thông thường không hỗ trợ network namespace cấp kernel. "
            "Runner từ chối chạy ở chế độ thiếu cô lập mạng (fail closed)."
        )


def get_network_isolation_provider(
    docker_image: str | None = None,
    timeout: float = 2.0,
    docker_resource_limits: tuple[str, ...] = (),
) -> NetworkIsolationProvider:
    """Xác định cơ chế cô lập mạng phù hợp và tự xác minh được với nền tảng hiện tại.

    - Nếu caller truyền trực tiếp `docker_image`: Bắt buộc sử dụng DockerContainerProvider
      với image đã được xác thực (không âm thầm bỏ qua cấu hình caller đã truyền).
    - Nếu caller không truyền `docker_image`: Tự động chọn provider phù hợp với OS
      (Linux network/PID namespaces -> Docker container -> fail closed).
    """
    if docker_image is not None:
        validated_image = validate_docker_image(docker_image)
        return DockerContainerProvider(
            image=validated_image, resource_limits=docker_resource_limits
        )

    # 1. Trên Linux: ưu tiên network/PID namespaces.
    if sys.platform.startswith("linux"):
        linux_ns = LinuxNamespaceProvider()
        if linux_ns.is_available(timeout=timeout):
            return linux_ns

    # sandbox-exec on macOS does not contain orphaned descendants. Require Docker
    # there rather than falling back to best-effort process-tree polling.
    docker_p = DockerContainerProvider(
        image=get_default_docker_image(), resource_limits=docker_resource_limits
    )
    if docker_p.is_available(timeout=timeout):
        return docker_p

    # 4. Fallback theo nền tảng: trả về provider mặc định (sẽ fail closed khi is_available() == False)
    if sys.platform.startswith("linux"):
        return LinuxNamespaceProvider()
    return docker_p


@dataclass
class TestCaseResult:
    """Kết quả chi tiết của từng test case."""

    __test__: ClassVar[bool] = False

    node_id: str
    status: Literal["passed", "failed", "skipped", "error"]
    duration: float = 0.0
    message: str = ""


@dataclass(frozen=True)
class ModuleCoverage:
    covered_lines: int = 0
    num_statements: int = 0
    covered_branches: int = 0
    num_branches: int = 0

    @property
    def percent(self) -> float:
        total = self.num_statements + self.num_branches
        return 100 * (self.covered_lines + self.covered_branches) / total if total else 0.0


def _read_module_coverage(path: Path, module: str, root: Path) -> ModuleCoverage | None:
    try:
        files = json.loads(path.read_text(encoding="utf-8"))["files"]
        for filename, result in files.items():
            name = filename.replace("\\", "/").removeprefix("./")
            if name not in {module, f"/workspace/{module}", (root / module).as_posix()}:
                continue
            summary = result["summary"]
            coverage = ModuleCoverage(
                **{field: summary[field] for field in ModuleCoverage.__dataclass_fields__}
            )
            if (
                0 <= coverage.covered_lines <= coverage.num_statements
                and 0 <= coverage.covered_branches <= coverage.num_branches
            ):
                return coverage
            return None
        return None
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None


@dataclass
class TestReport:
    """Báo cáo tổng hợp kết quả chạy pytest."""

    __test__: ClassVar[bool] = False

    passed: int = 0
    failed: int = 0
    skipped: int = 0
    error: int = 0
    total: int = 0
    tests: list[TestCaseResult] = field(default_factory=list)
    exit_code: int | None = None
    timed_out: bool = False
    duration: float = 0.0
    error_message: str | None = None
    stdout: str = ""
    stderr: str = ""
    cleanup_success: bool = True
    cleanup_error: str | None = None
    coverage: ModuleCoverage | None = None

    @property
    def empty_test_suite(self) -> bool:
        return (
            self.exit_code == 5 and self.total == 0
            and self.error_message == "No tests were collected by pytest"
        )

    @property
    def is_success(self) -> bool:
        """Kiểm tra lượt chạy thành công hoàn toàn (không timeout, exit code 0, không fail/error, cleanup thành công)."""
        return (
            not self.timed_out
            and self.exit_code == 0
            and self.failed == 0
            and self.error == 0
            and self.error_message is None
            and self.cleanup_success
            and self.cleanup_error is None
        )


DENY_ENV_KEYWORDS: tuple[str, ...] = (
    "API_KEY",
    "APIKEY",
    "TOKEN",
    "SECRET",
    "PASSWORD",
    "PASSWD",
    "CREDENTIAL",
    "AUTH",
    "PRIVATE",
    "STRIPE",
    "CANARY",
    "OPENROUTER",
    "ANTHROPIC",
    "OPENAI",
    "GEMINI",
    "AWS",
    "DATABASE",
)

SAFE_ENV_VARS: frozenset[str] = frozenset(
    {
        "PATH",
        "SYSTEMROOT",
        "WINDIR",
        "COMSPEC",
        "PATHEXT",
        "LANG",
        "LC_ALL",
        "TERM",
        "VIRTUAL_ENV",
    }
)


def _build_isolated_env(
    root_path: Path,
    sandbox_tmp: Path,
    sitecustomize_dir: Path,
) -> dict[str, str]:
    """Tạo môi trường thực thi cô lập tối thiểu, xoá secret và cấu hình HOME/TEMP riêng."""
    home_dir = sandbox_tmp / "home"
    tmp_dir = sandbox_tmp / "tmp"
    home_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    env: dict[str, str] = {}
    for k, v in os.environ.items():
        k_upper = k.upper()
        # Loại bỏ mọi biến chứa thông tin bí mật
        if any(keyword in k_upper for keyword in DENY_ENV_KEYWORDS):
            continue
        # Giữ lại các biến hệ thống cần thiết
        if k_upper in SAFE_ENV_VARS or (
            sys.platform != "win32" and k_upper in {"SHELL", "USER", "LOGNAME"}
        ):
            env[k] = v

    # Đặt HOME và USERPROFILE cô lập
    env["HOME"] = str(home_dir)
    env["USERPROFILE"] = str(home_dir)
    if sys.platform == "win32" and home_dir.drive:
        env["HOMEDRIVE"] = str(home_dir.drive)
        env["HOMEPATH"] = str(home_dir)[len(home_dir.drive) :]
    else:
        env["HOMEPATH"] = str(home_dir)

    # Đặt TEMP và TMP cô lập
    env["TMP"] = str(tmp_dir)
    env["TEMP"] = str(tmp_dir)
    env["TMPDIR"] = str(tmp_dir)
    # A fresh cache per run prevents same-size, same-second patches using old bytecode.
    env["PYTHONPYCACHEPREFIX"] = str(sandbox_tmp / "pycache")

    # Xây dựng PYTHONPATH:
    # 1. sitecustomize_dir (để nạp rào chắn mạng phòng vệ chiều sâu)
    # 2. root_path (để import các module trong repo đang test)
    # 3. site-packages đã cài đặt (để pytest tìm được các plugin, pygments...)
    # Add both src/ and repository root. src-layout projects must import from the
    # copied workspace before any editable install or package in site-packages.
    python_paths = [
        str(sitecustomize_dir),
        str(root_path / ".deps"),
        str(root_path / "src"),
        str(root_path),
    ]
    try:
        import site

        user_site = site.getusersitepackages()
        if user_site and os.path.isdir(user_site) and user_site not in python_paths:
            python_paths.append(user_site)
        for sp in site.getsitepackages():
            if sp and os.path.isdir(sp) and sp not in python_paths:
                python_paths.append(sp)
    except Exception:
        pass

    existing_pypath = env.get("PYTHONPATH", "")
    if existing_pypath:
        python_paths.append(existing_pypath)
    env["PYTHONPATH"] = os.pathsep.join(python_paths)

    # Xoá proxy environment variables
    for proxy_var in (
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "http_proxy",
        "https_proxy",
        "ALL_PROXY",
        "all_proxy",
        "NO_PROXY",
        "no_proxy",
    ):
        env.pop(proxy_var, None)

    return env


def _setup_network_barrier(sitecustomize_dir: Path) -> None:
    """Tạo sitecustomize.py chặn socket runtime như một lớp phòng vệ chiều sâu bên trong sandbox."""
    sitecustomize_dir.mkdir(parents=True, exist_ok=True)
    barrier_code = '''"""Harness sandbox network barrier: blocks socket operations at runtime."""
import socket
import _socket

class NetworkAccessDenied(PermissionError):
    pass

def _block_connect(*args, **kwargs):
    raise NetworkAccessDenied("Network access is blocked by sandbox")

socket.socket.connect = _block_connect
socket.socket.connect_ex = lambda *args, **kwargs: 10013
socket.socket.bind = _block_connect
socket.create_connection = _block_connect
socket.getaddrinfo = _block_connect
socket.gethostbyname = _block_connect
socket.gethostbyname_ex = _block_connect
socket.getnameinfo = _block_connect

'''
    (sitecustomize_dir / "sitecustomize.py").write_text(barrier_code, encoding="utf-8")
    (sitecustomize_dir / "harness_nodeids.py").write_text(_NODEIDS_PLUGIN, encoding="utf-8")


# Giới hạn cho TỪNG test (chặt hơn, không thay giới hạn 120 s của cả lượt chạy). Một test bị lặp
# vô hạn chỉ bị đánh "failed" thay vì làm cả bộ test timeout và mất hết kết quả. Dùng SIGALRM nên
# chỉ có tác dụng trên Linux/macOS (trong Docker); nơi khác thì bỏ qua.
PER_TEST_TIMEOUT_SECONDS = 15
_NODEIDS_PLUGIN = f'''import signal

import pytest

PER_TEST_TIMEOUT_SECONDS = {PER_TEST_TIMEOUT_SECONDS}


def pytest_collection_modifyitems(items):
    for item in items:
        item.user_properties.append(("harness_node_id", item.nodeid))


def _timed_out(signum, frame):
    raise TimeoutError(
        f"harness: test chạy quá {{PER_TEST_TIMEOUT_SECONDS}}s, có thể bị lặp vô hạn hoặc treo"
    )


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item):
    try:
        previous = signal.signal(signal.SIGALRM, _timed_out)
    except (AttributeError, ValueError):  # Windows hoặc không ở main thread
        yield
        return
    signal.alarm(PER_TEST_TIMEOUT_SECONDS)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)
'''


def _truncate_and_redact(text: str, max_length: int = 800) -> str:
    """Che giá trị bí mật và cắt gọn độ dài của văn bản lỗi/traceback."""
    if not text:
        return ""
    redacted = redact_secret_values(text)
    if len(redacted) > max_length:
        return redacted[:max_length] + " ... [truncated]"
    return redacted


def run_pytest(
    root: str | Path,
    targets: list[str] | tuple[str, ...] | None = None,
    timeout_seconds: float = 120.0,
    *,
    raise_on_target_error: bool = True,
    docker_image: str | None = None,
    coverage_module: str | None = None,
    stop_event: threading.Event | None = None,
    docker_resource_limits: tuple[str, ...] = (),
) -> TestReport:
    """Chạy pytest an toàn bên trong workspace với cô lập mạng cấp HĐH và timeout tối đa 120s.

    API công khai này áp dụng một deadline duy nhất (tối đa 120s) bao trùm toàn bộ các bước:
    chọn provider, kiểm tra daemon, tiền kiểm tra image/pytest, khởi chạy và dọn dẹp container.

    Args:
        root: Thư mục gốc của workspace.
        targets: Danh sách file test hoặc node IDs cần chạy. Nếu None hoặc rỗng, chạy toàn bộ test trong root.
        timeout_seconds: Giới hạn thời gian toàn bộ lượt chạy (tối đa 120.0 giây, không thể vô hiệu hoá).
        raise_on_target_error: Nếu True, ném InvalidTargetError khi target vi phạm; nếu False, trả TestReport với lỗi.
        docker_image: Docker image được cấu hình để thực thi test (tuỳ chọn). Phải là Docker/OCI reference hợp lệ.
        coverage_module: File Python cần đo bằng pytest-cov, tương đối so với root.

    Returns:
        TestReport chứa trạng thái từng test, tổng số lượng, timed_out, exit_code và traceback ngắn đã che secret.

    Raises:
        ValueError: Nếu timeout_seconds vượt quá 120s hoặc không dương.
        InvalidDockerImageError: Nếu docker_image chứa cờ CLI hoặc không đúng định dạng OCI hợp lệ.
        InvalidTargetError: Nếu target chứa path traversal (..) hoặc trỏ ra ngoài workspace.
        NetworkIsolationUnavailableError: Nếu HĐH không hỗ trợ cơ chế cô lập mạng cấp hệ điều hành (fail closed),
            hoặc Docker image không tồn tại / thiếu pytest.
    """
    if timeout_seconds is None or timeout_seconds <= 0:
        raise ValueError("timeout_seconds phải là số thực dương và không được vô hiệu hoá")
    if timeout_seconds > MAX_TIMEOUT_SECONDS:
        raise ValueError(
            f"timeout_seconds ({timeout_seconds}s) không được vượt quá giới hạn tối đa {MAX_TIMEOUT_SECONDS}s"
        )

    # 1. Tạo deadline duy nhất ngay khi bắt đầu run_pytest
    clock = TimeoutClock(timeout_seconds)
    if stop_event is not None and stop_event.is_set():
        raise OperationStopped()

    if clock.is_expired():
        return TestReport(
            exit_code=-9 if sys.platform != "win32" else 1,
            timed_out=True,
            duration=round(clock.elapsed(), 3),
            error_message=f"Test run timed out after {timeout_seconds}s",
        )

    # 2. Lựa chọn provider (áp dụng timeout còn lại)
    try:
        provider = get_network_isolation_provider(
            docker_image=docker_image,
            timeout=clock.remaining(),
            docker_resource_limits=docker_resource_limits,
        )
    except (TimeoutError, subprocess.TimeoutExpired):
        return TestReport(
            exit_code=-9 if sys.platform != "win32" else 1,
            timed_out=True,
            duration=round(clock.elapsed(), 3),
            error_message=f"Test run timed out after {timeout_seconds}s",
        )

    # 3. Chạy kiểm thử an toàn dưới cùng một deadline
    return _run_pytest_with_provider(
        root=root,
        targets=targets,
        timeout_seconds=timeout_seconds,
        provider=provider,
        raise_on_target_error=raise_on_target_error,
        clock=clock,
        coverage_module=coverage_module,
        stop_event=stop_event,
    )


def _run_pytest_with_provider(
    root: str | Path,
    targets: list[str] | tuple[str, ...] | None,
    timeout_seconds: float,
    provider: NetworkIsolationProvider,
    *,
    raise_on_target_error: bool = True,
    clock: TimeoutClock | None = None,
    coverage_module: str | None = None,
    stop_event: threading.Event | None = None,
) -> TestReport:
    """Hàm thực thi nội bộ cho phép truyền provider phục vụ kiểm thử đơn vị nội bộ.

    Không xuất khẩu qua API công khai của module.
    """
    # 1. Kiểm tra và giới hạn timeout tối đa 120s
    if timeout_seconds is None or timeout_seconds <= 0:
        raise ValueError("timeout_seconds phải là số thực dương và không được vô hiệu hoá")
    if timeout_seconds > MAX_TIMEOUT_SECONDS:
        raise ValueError(
            f"timeout_seconds ({timeout_seconds}s) không được vượt quá giới hạn tối đa {MAX_TIMEOUT_SECONDS}s"
        )

    if clock is None:
        clock = TimeoutClock(timeout_seconds)

    root_path = Path(root).resolve()
    if not root_path.is_dir():
        raise FileNotFoundError(f"Root directory không tồn tại: {root}")

    jail = PathJail(root_path)
    if coverage_module is not None:
        try:
            module_path = jail.resolve(coverage_module)
            coverage_module = jail.relative(module_path)
            if (
                module_path.suffix != ".py"
                or not module_path.is_file()
                or ".git" in {part.casefold() for part in Path(coverage_module).parts}
            ):
                raise PathViolation("Coverage requires a Python source file inside the workspace")
        except PathViolation as exc:
            if raise_on_target_error:
                raise InvalidTargetError(str(exc)) from exc
            return TestReport(exit_code=-1, error_message=str(exc))

    # 2. Xác thực targets: chỉ cho phép đường dẫn nằm bên trong root_path
    target_args: list[str] = []
    if targets:
        for t in targets:
            if not isinstance(t, str) or not t.strip():
                continue
            file_part = t.split("::", 1)[0]
            try:
                resolved = jail.resolve(file_part)
            except PathViolation as exc:
                if raise_on_target_error:
                    raise InvalidTargetError(f"Target {t!r} không hợp lệ: {exc}") from exc
                return TestReport(
                    exit_code=-1,
                    error_message=f"Target {t!r} không hợp lệ: {exc}",
                )
            if not resolved.exists():
                if raise_on_target_error:
                    raise InvalidTargetError(f"Target {t!r} không tồn tại trong workspace")
                return TestReport(
                    exit_code=-1,
                    error_message=f"Target {t!r} không tồn tại trong workspace",
                )
            target_args.append(t)

    # 3. Kiểm tra cơ chế cô lập mạng cấp hệ điều hành (FAIL CLOSED)
    if clock.is_expired():
        return TestReport(
            exit_code=-9 if sys.platform != "win32" else 1,
            timed_out=True,
            duration=round(clock.elapsed(), 3),
            error_message=f"Test run timed out after {timeout_seconds}s",
        )

    try:
        is_avail = provider.is_available(timeout=clock.remaining())
    except TypeError:
        is_avail = provider.is_available()

    if not is_avail:
        if clock.is_expired():
            return TestReport(
                exit_code=-9 if sys.platform != "win32" else 1,
                timed_out=True,
                duration=round(clock.elapsed(), 3),
                error_message=f"Test run timed out after {timeout_seconds}s",
            )
        req = provider.describe_requirement()
        raise NetworkIsolationUnavailableError(
            f"Cơ chế cô lập mạng ở cấp hệ điều hành không khả dụng trên nền tảng '{sys.platform}'. "
            f"Điều kiện cần: {req}. "
            "Runner từ chối chạy ở chế độ thiếu an toàn (fail closed) để bảo đảm tiến trình test "
            "không thể truy cập mạng."
        )

    # 3.1. Xác minh môi trường của provider đã sẵn sàng trước khi thực thi
    if clock.is_expired():
        return TestReport(
            exit_code=-9 if sys.platform != "win32" else 1,
            timed_out=True,
            duration=round(clock.elapsed(), 3),
            error_message=f"Test run timed out after {timeout_seconds}s",
        )

    try:
        try:
            provider.verify_ready(timeout=clock.remaining())
        except TypeError:
            provider.verify_ready()
    except (TimeoutError, subprocess.TimeoutExpired):
        return TestReport(
            exit_code=-9 if sys.platform != "win32" else 1,
            timed_out=True,
            duration=round(clock.elapsed(), 3),
            error_message=f"Test run timed out after {timeout_seconds}s",
        )

    # 4. Khởi tạo thư mục tạm thời riêng biệt cho lần chạy
    sandbox_tmp = Path(tempfile.mkdtemp(prefix="harness_runner_"))
    container_name = f"harness_{uuid.uuid4().hex[:12]}"
    container_cleaned = False
    cleanup_failure_message: str | None = None

    def _safe_cleanup(c_name: str | None, timeout: float | None = None) -> bool:
        """Dọn dẹp an toàn container với ngân sách thời gian lấy trực tiếp từ TimeoutClock."""
        nonlocal container_cleaned, cleanup_failure_message
        if not c_name:
            return True
        if container_cleaned:
            return True

        remaining = min(timeout_seconds, clock.remaining())
        if timeout is not None:
            cleanup_to = min(DEFAULT_CLEANUP_BUDGET, min(timeout, remaining))
        else:
            cleanup_to = min(DEFAULT_CLEANUP_BUDGET, remaining)

        cleanup_to = round(cleanup_to, 4)
        pass_timeout = max(0.0, cleanup_to)

        try:
            try:
                success = provider.cleanup_container(c_name, timeout=pass_timeout)
            except TypeError:
                success = provider.cleanup_container(c_name)

            if success is None and not isinstance(provider, DockerContainerProvider):
                success = True

            if success and cleanup_to > 0:
                container_cleaned = True
                cleanup_failure_message = None
                return True
            else:
                if cleanup_to <= 0:
                    cleanup_failure_message = (
                        f"Không đủ ngân sách thời gian để dọn dẹp container {c_name} (timeout={cleanup_to}s <= 0)"
                    )
                else:
                    err = getattr(provider, "last_cleanup_error", None) or f"Lệnh dọn dẹp container {c_name} thất bại"
                    cleanup_failure_message = err
                return False
        except Exception as exc:
            cleanup_failure_message = f"Lỗi khi dọn dẹp container {c_name}: {exc}"
            return False

    try:
        site_dir = sandbox_tmp / "sitecustomize"
        junit_xml = sandbox_tmp / "report.xml"

        # Kích hoạt rào chắn runtime phòng vệ theo chiều sâu
        _setup_network_barrier(site_dir)

        # Chuẩn bị môi trường cô lập tối thiểu
        env = _build_isolated_env(root_path, sandbox_tmp, site_dir)

        # 5. Xây dựng câu lệnh pytest và bọc bằng cơ chế cô lập mạng HĐH
        coverage_options = {} if coverage_module is None else {"coverage_module": coverage_module}
        cmd, run_env, run_cwd = provider.build_command(
            root_path=root_path,
            sandbox_tmp=sandbox_tmp,
            target_args=target_args,
            env=env,
            container_name=container_name,
            **coverage_options,
        )

        has_container = isinstance(provider, DockerContainerProvider) or getattr(provider, "is_container", False)
        min_teardown_required = MIN_TEARDOWN_RESERVE if has_container else MIN_TASKKILL_TIMEOUT

        # Kiểm tra trước khi khởi chạy tiến trình:
        # Nếu deadline đã hết hạn hoặc quá gần (không đủ ngân sách tối thiểu cho dừng tiến trình và cleanup container),
        # từ chối khởi chạy pytest ngay tại đây mà KHÔNG tạo tiến trình hoặc container
        remaining_before_exec = clock.remaining()
        if remaining_before_exec < min_teardown_required or clock.is_expired():
            return TestReport(
                exit_code=-9 if sys.platform != "win32" else 1,
                timed_out=True,
                duration=round(clock.elapsed(), 3),
                error_message=(
                    f"Test run timed out after {timeout_seconds}s "
                    f"(thời gian còn lại {round(remaining_before_exec, 4)}s không đủ cho dừng tiến trình và cleanup)"
                ),
                cleanup_success=True,
            )

        # 6. Phân bổ ngân sách test execution và cleanup trong cùng một deadline duy nhất
        cleanup_reserve = _calculate_cleanup_reserve(
            timeout_seconds, remaining_before_exec, has_container=has_container
        )
        cleanup_reserve = max(min_teardown_required, cleanup_reserve)

        # Không cấp exec_timeout khiến phần còn lại thấp hơn ngân sách dừng/cleanup
        exec_timeout = remaining_before_exec - cleanup_reserve
        if exec_timeout <= 0:
            return TestReport(
                exit_code=-9 if sys.platform != "win32" else 1,
                timed_out=True,
                duration=round(clock.elapsed(), 3),
                error_message=(
                    f"Test run timed out after {timeout_seconds}s "
                    f"(không đủ ngân sách thực thi sau khi trích dự phòng dừng tiến trình và cleanup)"
                ),
                cleanup_success=True,
            )

        # Thực thi pytest trong tiến trình con riêng biệt
        if stop_event is not None and stop_event.is_set():
            raise OperationStopped()
        process_job: _WindowsKillOnCloseJob | None = None
        proc = subprocess.Popen(
            cmd,
            cwd=run_cwd,
            env=run_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=(sys.platform != "win32"),
        )
        process_monitor = _ProcessTreeMonitor(proc.pid) if os.name != "nt" else None

        timed_out = False
        timed_out_detail = ""
        stdout = ""
        stderr = ""
        process_tree_stop_attempted = False
        try:
            if os.name == "nt" and isinstance(getattr(proc, "_handle", None), int):
                try:
                    process_job = _WindowsKillOnCloseJob(proc)
                except OSError as exc:
                    try:
                        proc.kill()
                    except Exception:
                        pass
                    process_tree_stop_attempted = True
                    raise RunnerError(
                        f"Không thể gắn pytest vào Windows Job Object để quản lý tiến trình con: {exc}"
                    ) from exc

            # 6.1. Tính lại thời gian thực thi còn được phép sau khi Popen() trả về:
            # Trừ thời gian khởi động Popen() khỏi ngân sách thực thi để không bao giờ vượt deadline tổng
            remaining_after_popen = clock.remaining()
            cleanup_reserve_after_popen = _calculate_cleanup_reserve(
                timeout_seconds, remaining_after_popen, has_container=has_container
            )
            cleanup_reserve_after_popen = max(min_teardown_required, cleanup_reserve_after_popen)
            exec_timeout = remaining_after_popen - cleanup_reserve_after_popen

            if exec_timeout <= 0 or round(exec_timeout, 4) <= 0 or clock.is_expired():
                # Sau Popen() không còn ngân sách thực thi dương:
                # Dừng process/container ngay lập tức, cleanup trong ngân sách còn lại và trả timed_out=True
                timed_out = True
                timed_out_detail = " (hết ngân sách thực thi sau khi khởi chạy tiến trình)"
                rem_for_kill = clock.remaining()
                if has_container:
                    kill_timeout = min(MIN_TASKKILL_TIMEOUT, max(0.01, rem_for_kill * 0.4)) if rem_for_kill > 0 else 0.0
                else:
                    kill_timeout = min(1.0, rem_for_kill) if rem_for_kill > 0 else 0.0
                if has_container:
                    # Stop the host-side Docker CLI without scanning the host process table.
                    # docker rm -f below terminates the container and all of its descendants.
                    if os.name == "nt":
                        try:
                            proc.kill()
                        except Exception:
                            pass
                    elif os.name != "nt":
                        kill_process_tree(proc.pid, timeout=kill_timeout, process_group_id=proc.pid)
                    _safe_cleanup(container_name)
                else:
                    kill_process_tree(
                        proc.pid,
                        timeout=kill_timeout,
                        process_group_id=proc.pid if os.name != "nt" else None,
                    )
                process_tree_stop_attempted = True
                try:
                    if proc.stdout:
                        proc.stdout.close()
                    if proc.stderr:
                        proc.stderr.close()
                except Exception:
                    pass
            elif stop_event is None:
                stdout, stderr = proc.communicate(timeout=round(exec_timeout, 4))
            else:
                end = time.monotonic() + exec_timeout
                while not stop_event.is_set():
                    remaining = end - time.monotonic()
                    if remaining <= 0:
                        raise subprocess.TimeoutExpired(cmd, exec_timeout)
                    try:
                        stdout, stderr = proc.communicate(timeout=min(0.1, remaining))
                        break
                    except subprocess.TimeoutExpired:
                        continue
                else:
                    raise OperationStopped()
        except (subprocess.TimeoutExpired, OperationStopped) as exc:
            timed_out = True
            rem_for_kill = clock.remaining()
            if has_container:
                # Nếu có container, giới hạn thời gian kill để dành tối thiểu cho container cleanup
                kill_timeout = min(MIN_TASKKILL_TIMEOUT, max(0.01, rem_for_kill * 0.4)) if rem_for_kill > 0 else 0.0
            else:
                kill_timeout = min(1.0, rem_for_kill) if rem_for_kill > 0 else 0.0

            if has_container:
                # Stop the host-side Docker CLI promptly. docker rm -f then terminates
                # the container and every test descendant, without a host-wide PID scan.
                if os.name == "nt":
                    try:
                        proc.kill()
                    except Exception:
                        pass
                elif os.name != "nt":
                    kill_process_tree(proc.pid, timeout=kill_timeout, process_group_id=proc.pid)
                _safe_cleanup(container_name)
            else:
                kill_process_tree(
                    proc.pid,
                    timeout=kill_timeout,
                    process_group_id=proc.pid if os.name != "nt" else None,
                )
            process_tree_stop_attempted = True

            try:
                drain_to = min(0.2, max(0.01, clock.remaining())) if clock.remaining() > 0 else 0.0
                if drain_to > 0:
                    stdout, stderr = proc.communicate(timeout=drain_to)
                else:
                    stdout, stderr = "", ""
            except (subprocess.TimeoutExpired, Exception):
                try:
                    if proc.stdout:
                        proc.stdout.close()
                    if proc.stderr:
                        proc.stderr.close()
                except Exception:
                    pass
                stdout, stderr = "", ""
            if isinstance(exc, OperationStopped):
                raise
        finally:
            # Thu hồi toàn bộ cây tiến trình con và container nếu chưa được dọn dẹp
            rem_finally = clock.remaining()
            kill_to = min(MIN_TASKKILL_TIMEOUT, rem_finally) if rem_finally > 0 else 0.0
            if not process_tree_stop_attempted:
                if os.name != "nt":
                    kill_process_tree(proc.pid, timeout=kill_to, process_group_id=proc.pid)
                process_tree_stop_attempted = True
            if process_job is not None:
                process_job.close()
            if process_monitor is not None:
                process_monitor.stop_and_kill(clock.remaining())
            _safe_cleanup(container_name)

        duration = clock.elapsed()

        # Kiểm tra trạng thái dọn dẹp container
        is_clean = container_cleaned if container_name else True
        c_error = cleanup_failure_message if not is_clean else None

        # 7. Xử lý trường hợp timeout: toàn lượt chạm deadline hoặc test process bị hết giờ
        if timed_out or clock.is_expired():
            err_msg = f"Test run timed out after {timeout_seconds}s{timed_out_detail}"
            if c_error:
                err_msg = f"{err_msg} | Cleanup failure: {c_error}"
            return TestReport(
                exit_code=-9 if sys.platform != "win32" else 1,
                timed_out=True,
                duration=round(duration, 3),
                error_message=err_msg,
                stdout=_truncate_and_redact(stdout, max_length=2000),
                stderr=_truncate_and_redact(stderr, max_length=2000),
                cleanup_success=is_clean,
                cleanup_error=c_error,
            )

        # 8. Phân tích kết quả từ JUnit XML nếu có
        tests: list[TestCaseResult] = []
        if junit_xml.is_file():
            try:
                tree = ET.parse(junit_xml)
                for tc in tree.iter("testcase"):
                    classname = tc.get("classname", "")
                    name = tc.get("name", "")
                    node_id = f"{classname}.{name}" if classname else name
                    for prop in tc.findall("./properties/property"):
                        if prop.get("name") == "harness_node_id":
                            node_id = prop.get("value", node_id)
                            break
                    tc_time = float(tc.get("time", "0.0") or 0.0)

                    failure = tc.find("failure")
                    error = tc.find("error")
                    skipped = tc.find("skipped")

                    if failure is not None:
                        status: Literal["passed", "failed", "skipped", "error"] = "failed"
                        raw_msg = (failure.text or failure.get("message", "")).strip()
                    elif error is not None:
                        status = "error"
                        raw_msg = (error.text or error.get("message", "")).strip()
                    elif skipped is not None:
                        status = "skipped"
                        raw_msg = (skipped.text or skipped.get("message", "")).strip()
                    else:
                        status = "passed"
                        raw_msg = ""

                    cleaned_msg = _truncate_and_redact(raw_msg, max_length=800)
                    tests.append(
                        TestCaseResult(
                            node_id=node_id,
                            status=status,
                            duration=round(tc_time, 3),
                            message=cleaned_msg,
                        )
                    )
            except Exception:
                pass

        passed_count = sum(1 for t in tests if t.status == "passed")
        failed_count = sum(1 for t in tests if t.status == "failed")
        skipped_count = sum(1 for t in tests if t.status == "skipped")
        error_count = sum(1 for t in tests if t.status == "error")

        # Xử lý lỗi khởi chạy hoặc không có test nào được thu thập
        error_message: str | None = None
        if proc.returncode != 0 and len(tests) == 0:
            if proc.returncode == 5:
                error_message = "No tests were collected by pytest"
            else:
                error_message = _truncate_and_redact(stderr or stdout, max_length=800)

        final_err = error_message
        if c_error:
            final_err = f"{final_err} | Cleanup failure: {c_error}" if final_err else f"Cleanup failure: {c_error}"

        coverage = None
        if coverage_module is not None:
            coverage = _read_module_coverage(
                sandbox_tmp / "coverage.json", coverage_module, root_path
            )
            if coverage is None and (proc.returncode != 5 or not junit_xml.is_file()):
                detail = f"pytest-cov did not report valid coverage for '{coverage_module}'"
                final_err = f"{detail} | {final_err}" if final_err else detail

        return TestReport(
            passed=passed_count,
            failed=failed_count,
            skipped=skipped_count,
            error=error_count,
            total=len(tests),
            tests=tests,
            exit_code=proc.returncode,
            timed_out=False,
            duration=round(duration, 3),
            error_message=final_err,
            stdout=_truncate_and_redact(stdout, max_length=2000),
            stderr=_truncate_and_redact(stderr, max_length=2000),
            cleanup_success=is_clean,
            cleanup_error=c_error,
            coverage=coverage,
        )

    finally:
        # 9. Dọn dẹp an toàn thư mục tạm thời của lượt chạy
        if sandbox_tmp.exists():
            if sys.version_info >= (3, 12):
                shutil.rmtree(sandbox_tmp, onexc=_handle_remove_readonly)
            else:
                shutil.rmtree(sandbox_tmp, onerror=_handle_remove_readonly)

