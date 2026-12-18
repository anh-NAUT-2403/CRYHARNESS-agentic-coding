"""Kiểm thử tự động cho UC-03 phrase 1: Workspace và Safe Test Runner."""

import inspect
import os
import signal
import socket
import stat
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from harness.sandbox import (
    DEFAULT_CLEANUP_BUDGET,
    DEFAULT_DOCKER_IMAGE,
    MIN_CONTAINER_CLEANUP_TIMEOUT,
    MIN_TASKKILL_TIMEOUT,
    MIN_TEARDOWN_RESERVE,
    CheckpointError,
    InvalidDockerImageError,
    InvalidTargetError,
    NetworkIsolationUnavailableError,
    TestCaseResult,
    TestReport,
    Workspace,
    WorkspaceError,
    WorkspacePathViolation,
    get_default_docker_image,
    kill_process_tree,
    run_pytest,
    set_default_docker_image,
    validate_docker_image,
)
from harness.sandbox.runner import (
    DockerContainerProvider,
    NetworkIsolationProvider,
    WindowsContainerProvider,
    _build_isolated_env,
    _calculate_cleanup_reserve,
    _format_docker_mount_path,
    _run_pytest_with_provider,
    get_network_isolation_provider,
)
from harness.sandbox.workspace import _safe_copy_repo


class MockNetworkIsolationProvider(NetworkIsolationProvider):
    """Provider cô lập mạng giả lập dùng cho seam kiểm thử nội bộ runner."""

    name: str = "mock_isolation"

    def is_available(self, timeout: float = 2.0) -> bool:
        return True

    def verify_ready(self, timeout: float = 15.0) -> None:
        pass

    def wrap_command(self, cmd: list[str], root_path: Path | None = None) -> list[str]:
        return cmd

    def describe_requirement(self) -> str:
        return "Mock isolation provider for internal test seam"


@pytest.fixture
def mock_isolation() -> MockNetworkIsolationProvider:
    return MockNetworkIsolationProvider()


@pytest.fixture
def sample_repo(tmp_path: Path) -> Path:
    """Tạo một repository mẫu cục bộ với cấu trúc đơn giản để thử nghiệm."""
    repo = tmp_path / "origin_repo"
    repo.mkdir()
    (repo / "src").mkdir()
    (repo / "src" / "math_mod.py").write_text(
        "def add(a, b):\n    return a + b\n\ndef sub(a, b):\n    return a - b\n",
        encoding="utf-8",
    )
    (repo / "tests").mkdir()
    (repo / "tests" / "test_math.py").write_text(
        "from src.math_mod import add, sub\n"
        "def test_add():\n    assert add(1, 2) == 3\n"
        "def test_sub():\n    assert sub(5, 2) == 3\n",
        encoding="utf-8",
    )
    (repo / "README.md").write_text("# Origin Repo\n", encoding="utf-8")
    return repo


# --- 1. Test loop vô hạn bị dừng và trả timed_out=True ---


def test_infinite_loop_timeout_kills_process_tree(tmp_path, sample_repo, mock_isolation):
    """1. Test loop vô hạn bị dừng và trả timed_out=True (qua seam kiểm thử nội bộ)."""
    ws = Workspace(sample_repo, "run_hang", base_dir=tmp_path / "workspaces")
    hang_test = ws.path / "tests" / "test_hang.py"
    hang_test.write_text(
        "import time\n"
        "def test_hang():\n"
        "    while True:\n"
        "        time.sleep(0.05)\n",
        encoding="utf-8",
    )

    start = time.perf_counter()
    report = _run_pytest_with_provider(
        ws.path,
        targets=["tests/test_hang.py"],
        timeout_seconds=1.5,
        provider=mock_isolation,
    )
    duration = time.perf_counter() - start

    assert report.timed_out is True
    assert duration < 6.0  # Phải dừng nhanh chóng, không treo
    assert "timed out after 1.5s" in (report.error_message or "")
    assert report.is_success is False


# --- 2. Test spawn tiến trình con bị treo: cả cha và con đều được dừng; hàm trả về hữu hạn ---


def test_child_process_hanging_is_killed_and_returns_finitely(tmp_path, sample_repo, mock_isolation):
    """2. Test spawn tiến trình con bị treo: cả cha và con đều được dừng; hàm trả về hữu hạn."""
    ws = Workspace(sample_repo, "run_child_hang", base_dir=tmp_path / "workspaces")
    child_test = ws.path / "tests" / "test_child_hang.py"
    child_test.write_text(
        "import subprocess, sys\n"
        "def test_child():\n"
        "    p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(100)'])\n"
        "    p.wait()\n",
        encoding="utf-8",
    )

    start = time.perf_counter()
    report = _run_pytest_with_provider(
        ws.path,
        targets=["tests/test_child_hang.py"],
        timeout_seconds=1.5,
        provider=mock_isolation,
    )
    duration = time.perf_counter() - start

    assert report.timed_out is True
    assert duration < 6.0  # Hàm trả về hữu hạn, không treo
    assert report.is_success is False


# A test that returns successfully must not leave detached background work running.
def test_background_child_is_stopped_after_pytest_finishes(tmp_path, sample_repo, mock_isolation):
    ws = Workspace(sample_repo, "run_background_child", base_dir=tmp_path / "workspaces")
    marker = ws.path / "child_survived.txt"
    child_code = (
        "import pathlib, time\n"
        "time.sleep(0.8)\n"
        f"pathlib.Path({str(marker)!r}).write_text('still running', encoding='utf-8')\n"
    )
    (ws.path / "tests" / "test_background.py").write_text(
        "import os, subprocess, sys\n"
        "def test_start_background_child():\n"
        f"    subprocess.Popen([sys.executable, '-c', {child_code!r}], "
        "stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, "
        "start_new_session=(os.name != 'nt'))\n",
        encoding="utf-8",
    )

    report = _run_pytest_with_provider(
        ws.path,
        targets=["tests/test_background.py"],
        timeout_seconds=10.0,
        provider=mock_isolation,
    )
    time.sleep(1.0)
    assert report.is_success is True
    assert not marker.exists(), "pytest child process survived the completed test run"


def test_runner_ignores_attacker_supplied_pid_file(tmp_path, sample_repo, monkeypatch, mock_isolation):
    """PID giả trong file do caller chỉ định không được truyền hay dùng để kill tiến trình ngoài lượt."""
    sentinel = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        forged_pid_file = tmp_path / "forged-pids.txt"
        forged_pid_file.write_text(f"{sentinel.pid}\n", encoding="utf-8")
        monkeypatch.setenv("HARNESS_CHILD_PID_FILE", str(forged_pid_file))

        ws = Workspace(sample_repo, "run_forged_pid", base_dir=tmp_path / "workspaces")
        (ws.path / "tests" / "test_pid_env.py").write_text(
            "import os\n"
            "def test_pid_file_is_not_exposed():\n"
            "    assert 'HARNESS_CHILD_PID_FILE' not in os.environ\n",
            encoding="utf-8",
        )
        report = _run_pytest_with_provider(
            ws.path,
            targets=["tests/test_pid_env.py"],
            timeout_seconds=10.0,
            provider=mock_isolation,
        )

        assert report.is_success is True
        assert sentinel.poll() is None, "runner killed a process listed in a caller-controlled PID file"
    finally:
        sentinel.terminate()
        sentinel.wait(timeout=3)


# --- 3. Timeout không thể vượt quá 120 giây qua tham số caller ---


def test_timeout_cannot_exceed_120_seconds_or_be_disabled(tmp_path, sample_repo):
    """3. Timeout không thể vượt quá 120 giây qua tham số caller hoặc bị vô hiệu hoá."""
    ws = Workspace(sample_repo, "run_timeout_val", base_dir=tmp_path / "workspaces")

    with pytest.raises(ValueError, match="không được vượt quá"):
        run_pytest(ws.path, timeout_seconds=120.1)

    with pytest.raises(ValueError, match="không được vượt quá"):
        run_pytest(ws.path, timeout_seconds=300.0)

    with pytest.raises(ValueError, match="phải là số thực dương"):
        run_pytest(ws.path, timeout_seconds=0)

    with pytest.raises(ValueError, match="phải là số thực dương"):
        run_pytest(ws.path, timeout_seconds=-5.0)

    with pytest.raises(ValueError, match="phải là số thực dương"):
        run_pytest(ws.path, timeout_seconds=None)  # type: ignore[arg-type]


# src-layout projects must resolve imports from the workspace copy first.
def test_src_layout_import_uses_workspace_copy(tmp_path, sample_repo, mock_isolation):
    package = sample_repo / "src" / "copy_layout_probe"
    package.mkdir()
    (package / "__init__.py").write_text("SOURCE = 'origin'\n", encoding="utf-8")
    (sample_repo / "tests" / "test_src_layout.py").write_text(
        "from pathlib import Path\n"
        "import copy_layout_probe\n"
        "def test_imports_from_workspace_src():\n"
        "    assert copy_layout_probe.SOURCE == 'workspace'\n"
        "    assert Path(copy_layout_probe.__file__).resolve().is_relative_to(Path.cwd() / 'src')\n",
        encoding="utf-8",
    )

    ws = Workspace(sample_repo, "run_src_layout", base_dir=tmp_path / "workspaces")
    (ws.path / "src" / "copy_layout_probe" / "__init__.py").write_text(
        "SOURCE = 'workspace'\n", encoding="utf-8"
    )
    report = _run_pytest_with_provider(
        ws.path,
        targets=["tests/test_src_layout.py"],
        timeout_seconds=10.0,
        provider=mock_isolation,
    )

    assert report.is_success is True
    assert report.passed == 1


# --- 4. Không thể tắt network isolation qua API công khai hoặc tiêm provider ---


def test_network_isolation_cannot_be_disabled_via_api():
    """4. API công khai run_pytest không cho phép vô hiệu hóa isolation hoặc tiêm provider."""
    sig = inspect.signature(run_pytest)
    params = sig.parameters

    # Tuyệt đối không cho phép truyền provider qua API công khai
    assert "_isolation_provider" not in params
    assert "isolation_provider" not in params
    assert "provider" not in params

    # Tuyệt đối không có cờ tắt cô lập mạng hoặc nạp biến môi trường ngoài
    assert "network_disabled" not in params
    assert "extra_env" not in params
    assert "network" not in params
    assert "allow_network" not in params
    assert "enable_network" not in params


# --- 5. Isolation không khả dụng thì runner fail closed, không chạy pytest ở chế độ yếu hơn ---


def test_isolation_unavailable_fails_closed(tmp_path, sample_repo):
    """5. Isolation không khả dụng thì runner fail closed, không chạy pytest ở chế độ yếu hơn."""
    ws = Workspace(sample_repo, "run_fail_closed", base_dir=tmp_path / "workspaces")

    # 1. Gọi trực tiếp API công khai trên host hiện tại (win32 không có Docker/container) -> fail closed
    current_provider = get_network_isolation_provider()
    if not current_provider.is_available():
        with pytest.raises(NetworkIsolationUnavailableError) as exc_info:
            run_pytest(ws.path, targets=["tests/test_math.py"])
        assert "fail closed" in str(exc_info.value).lower()
        assert "không khả dụng" in str(exc_info.value).lower()

    # 2. Gọi qua seam nội bộ với provider bất kỳ có is_available() == False
    class UnavailableProvider(NetworkIsolationProvider):
        name = "unavailable_custom"

        def is_available(self) -> bool:
            return False

        def describe_requirement(self) -> str:
            return "Yêu cầu container cô lập mạng tự xác minh"

    with pytest.raises(NetworkIsolationUnavailableError) as exc_info:
        _run_pytest_with_provider(
            ws.path,
            targets=["tests/test_math.py"],
            timeout_seconds=120.0,
            provider=UnavailableProvider(),
        )
    assert "fail closed" in str(exc_info.value).lower()
    assert "Yêu cầu container cô lập mạng" in str(exc_info.value)


# --- 5b. Không tin biến môi trường làm bằng chứng network isolation ---


def test_environment_variables_not_trusted_as_proof_of_isolation(tmp_path, sample_repo, monkeypatch):
    """Không tin biến môi trường (như HARNESS_CONTAINER_NETWORK_ISOLATED) làm bằng chứng cô lập mạng."""
    # Caller cố tình đặt biến môi trường giả mạo
    monkeypatch.setenv("HARNESS_CONTAINER_NETWORK_ISOLATED", "1")
    monkeypatch.setenv("NETWORK_ISOLATED", "true")
    monkeypatch.setenv("SANDBOX_NETWORK_NONE", "1")

    ws = Workspace(sample_repo, "run_fake_env", base_dir=tmp_path / "workspaces")

    # WindowsContainerProvider vẫn phải trả is_available() == False
    win_prov = WindowsContainerProvider()
    assert win_prov.is_available() is False

    # Gọi API công khai vẫn fail closed, không tin biến môi trường
    if not get_network_isolation_provider().is_available():
        with pytest.raises(NetworkIsolationUnavailableError):
            run_pytest(ws.path, targets=["tests/test_math.py"])


def test_docker_container_provider_self_verification():
    """DockerContainerProvider tự xác minh qua Docker daemon thật hoặc fail closed."""
    docker_prov = DockerContainerProvider()

    # Kiểm tra khi không có docker trong PATH
    with patch("shutil.which", return_value=None):
        assert docker_prov.is_available() is False

    # Kiểm tra khi docker info thất bại (returncode != 0)
    with patch("shutil.which", return_value="docker"), patch(
        "subprocess.run", return_value=MagicMock(returncode=1)
    ):
        assert docker_prov.is_available() is False

    # Kiểm tra khi docker daemon phản hồi thành công (returncode == 0)
    with patch("shutil.which", return_value="docker"), patch(
        "subprocess.run", return_value=MagicMock(returncode=0)
    ):
        assert docker_prov.is_available() is True
        wrapped = docker_prov.wrap_command(["pytest"], root_path=Path("/tmp/ws"))
        assert "docker" in wrapped
        assert "--network" in wrapped
        assert "none" in wrapped
        assert "--pull=never" in wrapped


def test_docker_command_construction_and_container_paths(tmp_path, sample_repo):
    """Lệnh Docker run có image, --network none, mount đúng và đường dẫn container hợp lệ."""
    docker_prov = DockerContainerProvider(image="python:3.12-slim")
    ws = Workspace(sample_repo, "run_docker_cmd", base_dir=tmp_path / "workspaces")
    sandbox_tmp = tmp_path / "sandbox_tmp"
    sandbox_tmp.mkdir()

    cmd, env, cwd = docker_prov.build_command(
        root_path=ws.path,
        sandbox_tmp=sandbox_tmp,
        target_args=["tests/test_math.py::test_add"],
        env={"PATH": "/usr/bin"},
        container_name="test_cnt_987",
    )

    # 1. Cơ chế cô lập và tham số container
    assert cmd[0] == "docker"
    assert "run" in cmd
    assert "--rm" in cmd
    assert "--network" in cmd and cmd[cmd.index("--network") + 1] == "none"
    assert "--pull=never" in cmd
    assert "--name" in cmd and cmd[cmd.index("--name") + 1] == "test_cnt_987"

    # 2. Mounts chuẩn hoá Posix path
    expected_ws_mount = f"{_format_docker_mount_path(ws.path)}:/workspace"
    expected_tmp_mount = f"{_format_docker_mount_path(sandbox_tmp)}:/sandbox_tmp"
    assert expected_ws_mount in cmd
    assert expected_tmp_mount in cmd

    # 3. Thư mục làm việc trong container
    assert "-w" in cmd and cmd[cmd.index("-w") + 1] == "/workspace"

    # 4. Image và interpreter
    image_idx = cmd.index("python:3.12-slim")
    inner_cmd = cmd[image_idx + 1:]
    assert inner_cmd[0] == "python"
    assert inner_cmd[1] == "-m"
    assert inner_cmd[2] == "pytest"
    assert "--junitxml=/sandbox_tmp/report.xml" in inner_cmd
    assert "tests/test_math.py::test_add" in inner_cmd

    # 5. Môi trường container hợp lệ
    assert "-e" in cmd
    assert "HOME=/sandbox_tmp/home" in cmd
    assert {"TMP=/tmp", "TEMP=/tmp", "TMPDIR=/tmp"}.issubset(cmd)
    assert "PYTHONPATH=/sandbox_tmp/sitecustomize:/workspace/src:/workspace" in cmd

    # Không chứa đường dẫn ổ đĩa host Windows trong các tham số nội bộ container
    for arg in inner_cmd:
        assert ":\\" not in arg


def test_docker_no_secrets_or_proxy_passed_to_container(tmp_path, sample_repo, monkeypatch):
    """Không truyền secret hoặc proxy vào Docker container qua các flag -e."""
    fake_secret = "TOP_SECRET_CANARY_999888"
    monkeypatch.setenv("MOCK_SECRET_KEY", fake_secret)
    monkeypatch.setenv("DATABASE_PASSWORD", "db_pass_xyz")
    monkeypatch.setenv("HTTP_PROXY", "http://10.0.0.1:3128")
    monkeypatch.setenv("https_proxy", "http://10.0.0.1:3128")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-secret-token")

    ws = Workspace(sample_repo, "run_docker_sec", base_dir=tmp_path / "workspaces")
    sandbox_tmp = tmp_path / "sandbox_tmp"
    site_dir = sandbox_tmp / "sitecustomize"
    site_dir.mkdir(parents=True)

    clean_env = _build_isolated_env(ws.path, sandbox_tmp, site_dir)
    docker_prov = DockerContainerProvider()

    cmd, run_env, _ = docker_prov.build_command(
        root_path=ws.path,
        sandbox_tmp=sandbox_tmp,
        target_args=["tests/test_math.py"],
        env=clean_env,
        container_name="test_sec_cnt",
    )

    full_cmd_str = " ".join(cmd)
    assert fake_secret not in full_cmd_str
    assert "db_pass_xyz" not in full_cmd_str
    assert "sk-or-secret-token" not in full_cmd_str
    assert "10.0.0.1:3128" not in full_cmd_str

    # Kiểm tra toàn bộ flag -e không chứa biến nhạy cảm hay proxy
    for i, flag in enumerate(cmd):
        if flag == "-e":
            env_pair = cmd[i + 1]
            var_name = env_pair.split("=")[0].upper()
            assert "SECRET" not in var_name
            assert "PROXY" not in var_name
            assert "TOKEN" not in var_name
            assert "PASSWORD" not in var_name


def test_docker_timeout_cleans_container(tmp_path, sample_repo):
    """Docker container được dừng và xoá cưỡng bức khi runner bị timeout."""
    ws = Workspace(sample_repo, "run_docker_to", base_dir=tmp_path / "workspaces")
    docker_prov = DockerContainerProvider()

    # Giả lập Docker khả dụng nhưng lệnh communicate bị timeout
    mock_proc = MagicMock()
    mock_proc.pid = 99999
    mock_proc.communicate.side_effect = subprocess.TimeoutExpired(cmd=["docker", "run"], timeout=1.5)

    with patch.object(docker_prov, "is_available", return_value=True), \
         patch.object(docker_prov, "verify_ready"), \
         patch("subprocess.Popen", return_value=mock_proc), \
         patch.object(docker_prov, "cleanup_container", wraps=docker_prov.cleanup_container) as spy_cleanup, \
         patch("subprocess.run") as mock_subproc_run:

        report = _run_pytest_with_provider(
            ws.path,
            targets=["tests/test_math.py"],
            timeout_seconds=1.5,
            provider=docker_prov,
        )

        assert report.timed_out is True
        spy_cleanup.assert_called()
        cleaned_container_name = spy_cleanup.call_args[0][0]
        assert cleaned_container_name.startswith("harness_")
        # mock_subproc_run được gọi để xoá container với timeout có giới hạn trong ngân sách toàn lượt (không vượt quá timeout_seconds)
        rm_calls = [
            c for c in mock_subproc_run.call_args_list
            if c[0][0][:3] == ["docker", "rm", "-f"] and c[0][0][3] == cleaned_container_name
        ]
        assert len(rm_calls) >= 1
        cleanup_kwargs = rm_calls[0][1]
        assert cleanup_kwargs.get("timeout") <= 1.5
        assert cleanup_kwargs.get("timeout") > 0


def test_docker_daemon_unavailable_fails_closed(tmp_path, sample_repo):
    """Khi Docker daemon không khả dụng hoặc lệnh container thất bại thì fail closed."""
    ws = Workspace(sample_repo, "run_docker_unavail", base_dir=tmp_path / "workspaces")
    docker_prov = DockerContainerProvider()

    # 1. Daemon không chạy (docker info fail)
    with patch("shutil.which", return_value="docker"), \
         patch("subprocess.run", return_value=MagicMock(returncode=1)):
        assert docker_prov.is_available() is False
        with pytest.raises(NetworkIsolationUnavailableError) as exc_info:
            _run_pytest_with_provider(
                ws.path,
                targets=["tests/test_math.py"],
                timeout_seconds=120.0,
                provider=docker_prov,
            )
        assert "fail closed" in str(exc_info.value).lower()

    # 2. Không có binary docker
    with patch("shutil.which", return_value=None):
        assert docker_prov.is_available() is False
        with pytest.raises(NetworkIsolationUnavailableError):
            _run_pytest_with_provider(
                ws.path,
                targets=["tests/test_math.py"],
                timeout_seconds=120.0,
                provider=docker_prov,
            )


def test_docker_integration_loopback_blocked(tmp_path, sample_repo):
    """Integration test thực tế: Khi Docker daemon sẵn có, test trong container bị chặn kết nối loopback."""
    docker_prov = DockerContainerProvider()
    if not docker_prov.is_available():
        pytest.skip(
            "Docker daemon không khả dụng trên môi trường hiện tại; "
            "bỏ qua kiểm thử tích hợp Docker thực tế (fail-closed)."
        )

    ws = Workspace(sample_repo, "run_docker_integ", base_dir=tmp_path / "workspaces")
    net_test = ws.path / "tests" / "test_docker_net.py"
    net_test.write_text(
        "import socket\n"
        "def test_cannot_connect_loopback():\n"
        "    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)\n"
        "    s.settimeout(1.0)\n"
        "    s.connect(('127.0.0.1', 65432))\n",
        encoding="utf-8",
    )
    report = _run_pytest_with_provider(
        ws.path,
        targets=["tests/test_docker_net.py"],
        timeout_seconds=60.0,
        provider=docker_prov,
    )
    assert report.failed == 1
    assert report.is_success is False


def test_docker_image_configuration_sources(monkeypatch):
    """Cấu hình Docker image hoạt động theo thứ tự ưu tiên: tham số > global > env > default."""
    try:
        # 1. Mặc định
        set_default_docker_image(None)
        monkeypatch.delenv("HARNESS_DOCKER_IMAGE", raising=False)
        assert get_default_docker_image() == DEFAULT_DOCKER_IMAGE

        # 2. Qua biến môi trường HARNESS_DOCKER_IMAGE
        monkeypatch.setenv("HARNESS_DOCKER_IMAGE", "env-image:3.12")
        assert get_default_docker_image() == "env-image:3.12"

        # 3. Qua hàm set_default_docker_image (ghi đè env var)
        set_default_docker_image("global-image:custom")
        assert get_default_docker_image() == "global-image:custom"

        # 4. Khi gọi get_network_isolation_provider với tham số docker_image
        with patch("shutil.which", return_value="docker"), \
             patch("subprocess.run", return_value=MagicMock(returncode=0)):
            p = get_network_isolation_provider(docker_image="explicit-image:9.9")
            assert isinstance(p, DockerContainerProvider)
            assert p.image == "explicit-image:9.9"
    finally:
        set_default_docker_image(None)


def test_docker_verify_ready_missing_image_fails_closed():
    """Khi Docker image không tồn tại trên host, verify_ready() fail-closed kèm hướng dẫn."""
    docker_prov = DockerContainerProvider(image="missing-image:latest")

    def mock_run(cmd, *args, **kwargs):
        if cmd[:3] == ["docker", "image", "inspect"]:
            return MagicMock(returncode=1, stderr="Error: No such image")
        return MagicMock(returncode=0)

    with patch("subprocess.run", side_effect=mock_run):
        with pytest.raises(NetworkIsolationUnavailableError) as exc_info:
            docker_prov.verify_ready()
        err_msg = str(exc_info.value)
        assert "không tồn tại cục bộ" in err_msg
        assert "--pull=never" in err_msg
        assert "docker build" in err_msg


def test_docker_verify_ready_missing_pytest_fails_closed():
    """Khi Docker image thiếu pytest, verify_ready() fail-closed kèm thông báo dependencies."""
    docker_prov = DockerContainerProvider(image="no-pytest-image:latest")

    def mock_run(cmd, *args, **kwargs):
        if cmd[:3] == ["docker", "image", "inspect"]:
            return MagicMock(returncode=0, stdout="{}")
        if "pytest" in cmd:
            return MagicMock(returncode=1, stderr="No module named pytest")
        return MagicMock(returncode=0)

    with patch("subprocess.run", side_effect=mock_run):
        with pytest.raises(NetworkIsolationUnavailableError) as exc_info:
            docker_prov.verify_ready()
        err_msg = str(exc_info.value)
        assert "không có sẵn pytest" in err_msg
        assert "--network none" in err_msg
        assert "pip install" in err_msg


def test_docker_verify_ready_success():
    """Khi Docker image tồn tại và có sẵn pytest, verify_ready() hoàn thành thành công."""
    docker_prov = DockerContainerProvider(image="valid-image:latest")

    with patch("subprocess.run", return_value=MagicMock(returncode=0, stdout="pytest 8.3.0")):
        # Không ném ngoại lệ
        docker_prov.verify_ready()


def test_docker_image_validation_rejects_flag_injection_before_subprocess(sample_repo):
    """Các giá trị như --network=host, --privileged, chuỗi có khoảng trắng bị từ chối trước khi gọi subprocess."""
    dangerous_inputs = [
        "--network=host",
        "--privileged",
        "--mount=type=bind,source=/,target=/host",
        "-v /host:/root",
        "-i",
        "--ipc=host",
        "--pid=host",
        "python:3.12 slim",
        "python:3.12\ttag",
        "python:3.12\ntag",
        "python:3.12; rm -rf /",
        "image&whoami",
        "image|cat /etc/passwd",
        "image$(whoami)",
        "image`id`",
        "image:tag=123",
        ":tag_only",
        "-image:latest",
        "image:-badtag",
        "",
        "   ",
    ]

    for bad_input in dangerous_inputs:
        with patch("subprocess.run") as mock_subproc_run, patch("subprocess.Popen") as mock_popen:
            # 1. validate_docker_image trực tiếp từ chối
            with pytest.raises(InvalidDockerImageError):
                validate_docker_image(bad_input)

            # 2. set_default_docker_image từ chối
            with pytest.raises(InvalidDockerImageError):
                set_default_docker_image(bad_input)

            # 3. DockerContainerProvider khởi tạo từ chối
            with pytest.raises(InvalidDockerImageError):
                DockerContainerProvider(image=bad_input)

            # 4. run_pytest nhận tham số docker_image từ chối
            with pytest.raises(InvalidDockerImageError):
                run_pytest(sample_repo, docker_image=bad_input)

            # Khẳng định 100% không có bất kỳ subprocess Docker nào bị gọi
            mock_subproc_run.assert_not_called()
            mock_popen.assert_not_called()


def test_docker_valid_image_retains_isolation_flags(sample_repo, tmp_path):
    """Image hợp lệ được chấp nhận và các lệnh container luôn giữ vững --network none và --pull=never."""
    valid_images = [
        "python:3.12-slim",
        "harness-test-runner:latest",
        "ubuntu:22.04",
        "registry.corp.internal:5000/ns/app:1.0",
        "my_custom_image:v2.1.0",
    ]

    sandbox_tmp = tmp_path / "valid_cmd_tmp"
    sandbox_tmp.mkdir()

    for valid_img in valid_images:
        validated = validate_docker_image(valid_img)
        assert validated == valid_img

        provider = DockerContainerProvider(image=valid_img)
        cmd, _, _ = provider.build_command(
            root_path=sample_repo,
            sandbox_tmp=sandbox_tmp,
            target_args=["tests/test_math.py"],
            env={"PATH": "/usr/bin"},
            container_name="test_valid_cnt",
        )

        assert "--network" in cmd and cmd[cmd.index("--network") + 1] == "none"
        assert "--pull=never" in cmd
        assert valid_img in cmd
        # Image nằm sau các cờ và trước command nội bộ
        img_idx = cmd.index(valid_img)
        assert cmd[img_idx + 1] == "python"
        assert cmd[img_idx + 2] == "-m"
        assert cmd[img_idx + 3] == "pytest"


def test_docker_image_explicit_param_always_selects_docker_provider():
    """Khi caller truyền docker_image trên Linux/macOS, hệ thống nhất quán chọn Docker provider."""
    # Trên Linux
    with patch("sys.platform", "linux"), patch("shutil.which", return_value="docker"):
        p = get_network_isolation_provider(docker_image="python:3.12-slim")
        assert isinstance(p, DockerContainerProvider)
        assert p.image == "python:3.12-slim"

    # Trên macOS
    with patch("sys.platform", "darwin"), patch("shutil.which", return_value="docker"):
        p = get_network_isolation_provider(docker_image="harness-test-runner:latest")
        assert isinstance(p, DockerContainerProvider)
        assert p.image == "harness-test-runner:latest"


def test_single_deadline_bounds_preflight_and_test_execution(tmp_path, sample_repo):
    """Tổng thời gian pre-flight + test run bị giới hạn bởi một deadline duy nhất (120s tối đa)."""
    ws = Workspace(sample_repo, "run_deadline", base_dir=tmp_path / "workspaces")

    class DelayedPreflightProvider(NetworkIsolationProvider):
        name: str = "delayed_provider"
        is_container: bool = True

        def __init__(self) -> None:
            self.cleaned_container: str | None = None

        def is_available(self, timeout: float = 2.0) -> bool:
            return True

        def verify_ready(self, timeout: float = 15.0) -> None:
            # Tiền kiểm tra tiêu tốn 0.25s
            time.sleep(0.25)

        def wrap_command(self, cmd: list[str], root_path: Path | None = None) -> list[str]:
            return cmd

        def cleanup_container(self, container_name: str | None, timeout: float = 3.0) -> None:
            self.cleaned_container = container_name

    provider = DelayedPreflightProvider()

    # Tổng timeout cho toàn lượt là 0.9 giây
    # Pre-flight chiếm 0.25s, lệnh test chạy vòng lặp vô hạn và chạm deadline
    hang_test = ws.path / "tests" / "test_deadline_hang.py"
    hang_test.write_text(
        "import time\n"
        "def test_hang_forever():\n"
        "    while True:\n"
        "        time.sleep(0.05)\n",
        encoding="utf-8",
    )

    t0 = time.monotonic()
    report = _run_pytest_with_provider(
        ws.path,
        targets=["tests/test_deadline_hang.py"],
        timeout_seconds=0.9,
        provider=provider,
    )
    total_elapsed = time.monotonic() - t0

    assert report.timed_out is True
    # Tổng thời gian không được vượt quá timeout cộng biên độ nhỏ của OS
    assert total_elapsed < 1.6
    # Container được dọn dẹp khi timeout
    assert provider.cleaned_container is not None
    assert provider.cleaned_container.startswith("harness_")


def test_preflight_timeout_returns_timed_out_report(tmp_path, sample_repo):
    """Khi pre-flight bị treo hoặc vượt quá deadline toàn lượt, trả TestReport(timed_out=True)."""
    ws = Workspace(sample_repo, "run_preflight_to", base_dir=tmp_path / "workspaces")

    class HangingPreflightProvider(NetworkIsolationProvider):
        name: str = "hanging_preflight"

        def is_available(self, timeout: float = 2.0) -> bool:
            return True

        def verify_ready(self, timeout: float = 15.0) -> None:
            # Mô phỏng preflight kiểm tra image hoặc pytest bị treo
            time.sleep(timeout + 0.1)
            raise TimeoutError("Deadline expired in pre-flight")

    provider = HangingPreflightProvider()
    report = _run_pytest_with_provider(
        ws.path,
        targets=["tests/test_math.py"],
        timeout_seconds=0.5,
        provider=provider,
    )
    assert report.timed_out is True
    assert "timed out" in (report.error_message or "").lower()


def test_preflight_failure_raises_isolation_error_before_timeout(tmp_path, sample_repo):
    """Nếu pre-flight thất bại trước khi timeout (thiếu image/pytest), trả lỗi isolation, không nhầm thành test fail."""
    ws = Workspace(sample_repo, "run_preflight_err", base_dir=tmp_path / "workspaces")

    class FailingPreflightProvider(NetworkIsolationProvider):
        name: str = "failing_preflight"

        def is_available(self, timeout: float = 2.0) -> bool:
            return True

        def verify_ready(self, timeout: float = 15.0) -> None:
            raise NetworkIsolationUnavailableError("Image không có sẵn pytest")

    provider = FailingPreflightProvider()
    with pytest.raises(NetworkIsolationUnavailableError) as exc_info:
        _run_pytest_with_provider(
            ws.path,
            targets=["tests/test_math.py"],
            timeout_seconds=10.0,
            provider=provider,
        )
    assert "Image không có sẵn pytest" in str(exc_info.value)


# --- 6. Trong môi trường hỗ trợ isolation, test con không kết nối được loopback ---


def test_loopback_connection_blocked_in_isolation_environment(tmp_path, sample_repo):
    """6. Trong môi trường hỗ trợ isolation, test con không kết nối được loopback."""
    provider = get_network_isolation_provider()
    if not provider.is_available():
        pytest.skip(
            f"Hệ điều hành hiện tại ({sys.platform}) chưa có cơ chế cô lập mạng cấp HĐH tự xác minh "
            f"({provider.describe_requirement()}). "
            "Runner tuân thủ fail-closed và từ chối chạy khi thiếu cô lập cấp HĐH."
        )

    ws = Workspace(sample_repo, "run_net_iso", base_dir=tmp_path / "workspaces")
    net_test = ws.path / "tests" / "test_iso_net.py"
    net_test.write_text(
        "import socket\n"
        "def test_cannot_connect_loopback():\n"
        "    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)\n"
        "    s.settimeout(1.0)\n"
        "    s.connect(('127.0.0.1', 65432))\n",
        encoding="utf-8",
    )
    report = run_pytest(ws.path, targets=["tests/test_iso_net.py"])
    assert report.failed == 1
    assert report.is_success is False


# --- 7. Biến bí mật giả không có trong môi trường con và không xuất hiện trong kết quả ---


def test_parent_secret_environment_not_leaked_to_child(
    tmp_path, sample_repo, monkeypatch, mock_isolation
):
    """7. Biến bí mật giả không có trong môi trường con và không xuất hiện trong kết quả."""
    fake_token = "MOCK-API-TOKEN-CANARY-987654321"
    fake_db_pw = "super_secret_db_pass_123"
    monkeypatch.setenv("MOCK_SECRET_API_KEY", fake_token)
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-v1-secret-12345")
    monkeypatch.setenv("DATABASE_PASSWORD", fake_db_pw)
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "aws_secret_key_999")
    # A caller-controlled PID file must never be passed to the test process or trusted by the runner.
    monkeypatch.setenv("HARNESS_CHILD_PID_FILE", str(tmp_path / "attacker-controlled-pids.txt"))

    ws = Workspace(sample_repo, "run_secrets", base_dir=tmp_path / "workspaces")
    secret_test = ws.path / "tests" / "test_env_isolation.py"
    secret_test.write_text(
        f"import os\n"
        f"def test_secrets_not_leaked():\n"
        f"    assert 'MOCK_SECRET_API_KEY' not in os.environ\n"
        f"    assert 'OPENROUTER_API_KEY' not in os.environ\n"
        f"    assert 'DATABASE_PASSWORD' not in os.environ\n"
        f"    assert 'AWS_SECRET_ACCESS_KEY' not in os.environ\n"
        f"    assert 'HARNESS_CHILD_PID_FILE' not in os.environ\n"
        f"    env_blob = repr(dict(os.environ))\n"
        f"    assert '{fake_token}' not in env_blob\n"
        f"    assert '{fake_db_pw}' not in env_blob\n",
        encoding="utf-8",
    )

    report = _run_pytest_with_provider(
        ws.path,
        targets=["tests/test_env_isolation.py"],
        timeout_seconds=120.0,
        provider=mock_isolation,
    )
    assert report.passed == 1
    assert report.failed == 0
    assert report.is_success is True

    # Xác minh không xuất hiện trong stdout, stderr, error_message
    assert fake_token not in report.stdout
    assert fake_token not in report.stderr
    assert fake_db_pw not in report.stdout
    assert fake_db_pw not in report.stderr


# --- 8. .env và file credential giả không được chép; .env.example được giữ lại ---


def test_env_and_credentials_not_copied_example_kept(tmp_path, sample_repo):
    """8. .env và file credential giả không được chép; .env.example được giữ lại."""
    (sample_repo / ".env").write_text("SECRET_KEY=12345\n", encoding="utf-8")
    (sample_repo / ".env.local").write_text("LOCAL_SECRET=abc\n", encoding="utf-8")
    (sample_repo / ".env.production").write_text("PROD_SECRET=xyz\n", encoding="utf-8")
    (sample_repo / ".env.example").write_text("SAMPLE_KEY=fill_here\n", encoding="utf-8")
    (sample_repo / ".env.sample").write_text("SAMPLE_CONF=sample\n", encoding="utf-8")
    (sample_repo / ".env.template").write_text("TEMPLATE=val\n", encoding="utf-8")

    ssh_dir = sample_repo / ".ssh"
    ssh_dir.mkdir()
    (ssh_dir / "id_rsa").write_text("fake_private_key\n", encoding="utf-8")

    aws_dir = sample_repo / ".aws"
    aws_dir.mkdir()
    (aws_dir / "credentials").write_text("aws_key=123\n", encoding="utf-8")

    (sample_repo / "server.key").write_text("fake_key\n", encoding="utf-8")
    (sample_repo / "cert.pem").write_text("fake_pem\n", encoding="utf-8")
    (sample_repo / "public_info.txt").write_text("hello world\n", encoding="utf-8")

    ws = Workspace(sample_repo, "run_secret_filter", base_dir=tmp_path / "workspaces")

    # Bỏ qua tệp/thư mục bí mật
    assert not (ws.path / ".env").exists()
    assert not (ws.path / ".env.local").exists()
    assert not (ws.path / ".env.production").exists()
    assert not (ws.path / ".ssh").exists()
    assert not (ws.path / ".aws").exists()
    assert not (ws.path / "server.key").exists()
    assert not (ws.path / "cert.pem").exists()

    # Giữ lại mẫu và tệp thông thường
    assert (ws.path / ".env.example").exists()
    assert (ws.path / ".env.sample").exists()
    assert (ws.path / ".env.template").exists()
    assert (ws.path / "public_info.txt").exists()
    assert (ws.path / ".env.example").read_text(encoding="utf-8") == "SAMPLE_KEY=fill_here\n"


# --- 9. Chặn symlink tuyệt đối và symlink ra ngoài repo ---


def test_absolute_symlink_pointing_to_repo_file_not_copied(tmp_path, sample_repo):
    """Không chép symlink tuyệt đối từ repo nguồn vào workspace (tránh trỏ ngược repo gốc)."""
    target_file = sample_repo / "src" / "target.py"
    target_file.write_text("VAL = 42\n", encoding="utf-8")

    abs_link = sample_repo / "abs_link.py"

    symlink_created = False
    try:
        os.symlink(target_file.resolve(), abs_link)
        symlink_created = True
    except OSError:
        symlink_created = False

    if symlink_created:
        ws = Workspace(sample_repo, "run_abs_symlink", base_dir=tmp_path / "workspaces")
        # Symlink tuyệt đối KHÔNG được chép sang workspace
        assert not (ws.path / "abs_link.py").exists()
        # Thay đổi file trong workspace không thể làm thay đổi repo gốc
        target_in_ws = ws.path / "src" / "target.py"
        target_in_ws.write_text("VAL = 999\n", encoding="utf-8")
        assert target_file.read_text(encoding="utf-8") == "VAL = 42\n"
    else:
        # Kiểm tra logic kiểm tra symlink tuyệt đối của _safe_copy_repo qua mock
        mock_target = tmp_path / "mock_abs_ws"
        mock_target.mkdir()

        mock_src_file = MagicMock()
        mock_src_file.is_symlink.return_value = True
        mock_src_file.resolve.return_value = target_file.resolve()
        mock_src_file.name = "abs_link.py"

        with (
            patch("os.listdir", return_value=["abs_link.py"]),
            patch("pathlib.Path.__truediv__", return_value=mock_src_file),
            patch("os.readlink", return_value=str(target_file.resolve())),
            patch("os.symlink") as mock_symlink,
        ):
            _safe_copy_repo(sample_repo, mock_target)
            # Không được tạo symlink vì raw target là đường dẫn tuyệt đối
            mock_symlink.assert_not_called()


def test_symlink_pointing_outside_not_copied_into_workspace(tmp_path, sample_repo):
    """9. Symlink ra ngoài repo không làm nội dung bên ngoài xuất hiện trong bản sao."""
    outside_file = tmp_path / "outside_secret.txt"
    outside_file.write_text("CONFIDENTIAL_DATA_OUTSIDE_REPO", encoding="utf-8")

    symlink_file = sample_repo / "symlink_to_outside"

    symlink_created = False
    try:
        os.symlink(outside_file, symlink_file)
        symlink_created = True
    except OSError:
        symlink_created = False

    if symlink_created:
        ws = Workspace(sample_repo, "run_symlink", base_dir=tmp_path / "workspaces")
        assert not (ws.path / "symlink_to_outside").exists()
        for p in ws.path.rglob("*"):
            if p.is_file():
                assert "CONFIDENTIAL_DATA_OUTSIDE_REPO" not in p.read_text(
                    encoding="utf-8", errors="ignore"
                )
    else:
        # Kiểm tra qua kiểm tra đơn vị khi Windows host thiếu SeCreateSymbolicLinkPrivilege
        mock_target = tmp_path / "mock_ws"
        mock_target.mkdir()

        mock_src_file = MagicMock()
        mock_src_file.is_symlink.return_value = True
        mock_src_file.resolve.return_value = outside_file
        mock_src_file.name = "symlink_leak"

        with (
            patch("os.listdir", return_value=["symlink_leak"]),
            patch("pathlib.Path.__truediv__", return_value=mock_src_file),
            patch("os.readlink", return_value="../../outside_secret.txt"),
            patch("os.symlink") as mock_symlink,
        ):
            _safe_copy_repo(sample_repo, mock_target)
            mock_symlink.assert_not_called()


def test_directory_junction_is_not_copied(tmp_path, sample_repo, monkeypatch):
    link = sample_repo / "linked_dir"
    link.mkdir()
    (link / "linked_file.txt").touch()
    original = Path.lstat

    def lstat(path):
        metadata = original(path)
        if path == link:
            return SimpleNamespace(
                st_mode=metadata.st_mode, st_reparse_tag=stat.IO_REPARSE_TAG_MOUNT_POINT
            )
        return metadata

    monkeypatch.setattr(Path, "lstat", lstat)
    copy = tmp_path / "copy"
    _safe_copy_repo(sample_repo, copy)
    assert not (copy / link.name).exists()


def test_relative_symlink_pointing_within_repo_copied_safely(tmp_path, sample_repo):
    """Symlink tương đối an toàn bên trong repo được chuyển đổi chuẩn xác sang workspace."""
    rel_link = sample_repo / "tests" / "link_math.py"
    symlink_created = False
    try:
        os.symlink(os.path.join("..", "src", "math_mod.py"), rel_link)
        symlink_created = True
    except OSError:
        symlink_created = False

    if symlink_created:
        ws = Workspace(sample_repo, "run_rel_symlink", base_dir=tmp_path / "workspaces")
        ws_link = ws.path / "tests" / "link_math.py"
        assert ws_link.exists()
        # Đích của symlink trong workspace phải trỏ tới file trong workspace, không phải repo gốc
        resolved_ws_link = ws_link.resolve()
        assert resolved_ws_link.is_relative_to(ws.path)
        assert not resolved_ws_link.is_relative_to(sample_repo)
    else:
        # Kiểm tra logic cho phép symlink tương đối an toàn qua mock
        mock_target = tmp_path / "mock_rel_ws"
        mock_target.mkdir()
        (mock_target / "src").mkdir()
        (mock_target / "src" / "math_mod.py").write_text("pass", encoding="utf-8")

        mock_src_file = MagicMock()
        mock_src_file.is_symlink.return_value = True
        mock_src_file.resolve.return_value = (sample_repo / "src" / "math_mod.py").resolve()
        mock_src_file.name = "rel_link.py"

        with (
            patch("os.listdir", return_value=["rel_link.py"]),
            patch("pathlib.Path.__truediv__", return_value=mock_src_file),
            patch("os.readlink", return_value=os.path.join("src", "math_mod.py")),
            patch("os.symlink") as mock_symlink,
        ):
            _safe_copy_repo(sample_repo, mock_target)
            mock_symlink.assert_called_once()


# --- 10. Checkpoint/restore/diff vẫn hoạt động và không thay đổi repo gốc ---


def test_checkpoint_restore_and_diff_do_not_modify_origin_repo(tmp_path, sample_repo):
    """10. Checkpoint/restore/diff vẫn hoạt động và không thay đổi repo gốc."""
    origin_files_before = {
        p.relative_to(sample_repo): p.read_bytes()
        for p in sample_repo.rglob("*")
        if p.is_file()
    }

    ws = Workspace(sample_repo, "run_ckpt_diff", base_dir=tmp_path / "workspaces")
    math_file = ws.path / "src" / "math_mod.py"
    readme_file = ws.path / "README.md"
    new_file = ws.path / "src" / "created.py"

    orig_math_text = math_file.read_text(encoding="utf-8")

    # 1. Lưu checkpoint
    ws.checkpoint("cp1")

    # 2. Sửa, thêm, xoá file trong bản sao
    math_file.write_text("def add(a, b): return 99999\n", encoding="utf-8")
    new_file.write_text("x = 100\n", encoding="utf-8")
    readme_file.unlink()

    # 3. diff() nhận biết thay đổi
    diff_output = ws.diff()
    assert "diff --git a/src/math_mod.py b/src/math_mod.py" in diff_output
    assert "+def add(a, b): return 99999" in diff_output
    assert "diff --git a/src/created.py b/src/created.py" in diff_output
    assert "+x = 100" in diff_output

    # 4. restore() khôi phục
    ws.restore("cp1")
    assert math_file.read_text(encoding="utf-8") == orig_math_text
    assert not new_file.exists()
    assert readme_file.exists()

    # 5. Xác minh repo gốc KHÔNG hề bị thay đổi sau mọi thao tác
    origin_files_after = {
        p.relative_to(sample_repo): p.read_bytes()
        for p in sample_repo.rglob("*")
        if p.is_file()
    }
    assert origin_files_before == origin_files_after


# Prevent an overwrite workspace from colliding with or containing the source repo.
def test_workspace_refuses_source_or_parent_as_overwrite_target(tmp_path, sample_repo):
    marker = sample_repo / "keep.txt"
    marker.write_text("do not delete", encoding="utf-8")

    with pytest.raises(WorkspacePathViolation, match="bảo vệ repo gốc"):
        Workspace(sample_repo, sample_repo.name, base_dir=sample_repo.parent, overwrite=True)
    assert marker.read_text(encoding="utf-8") == "do not delete"

    nested_repo = tmp_path / "nested" / "origin_repo"
    nested_repo.mkdir(parents=True)
    nested_marker = nested_repo / "keep.txt"
    nested_marker.write_text("still here", encoding="utf-8")
    with pytest.raises(WorkspacePathViolation, match="bảo vệ repo gốc"):
        Workspace(nested_repo, "nested", base_dir=tmp_path, overwrite=True)
    assert nested_marker.read_text(encoding="utf-8") == "still here"


def test_restore_preserves_preexisting_ignored_files(tmp_path, sample_repo):
    (sample_repo / ".gitignore").write_text("*.localcache\n", encoding="utf-8")
    ignored_existing = sample_repo / "settings.localcache"
    ignored_existing.write_text("original ignored content", encoding="utf-8")

    ws = Workspace(sample_repo, "run_ignored_restore", base_dir=tmp_path / "workspaces")
    ignored_copy = ws.path / "settings.localcache"
    ignored_new = ws.path / "new.localcache"
    assert ignored_copy.read_text(encoding="utf-8") == "original ignored content"

    ws.checkpoint("before_changes")
    ignored_copy.unlink()
    ignored_new.write_text("created after checkpoint", encoding="utf-8")
    diff_text = ws.diff()
    assert "settings.localcache" in diff_text
    assert "new.localcache" in diff_text

    ws.restore("before_changes")
    assert ignored_copy.read_text(encoding="utf-8") == "original ignored content"
    assert not ignored_new.exists()


# --- 11. Target ngoài workspace/path traversal vẫn bị từ chối ---


def test_target_outside_workspace_or_traversal_rejected(tmp_path, sample_repo):
    """11. Target ngoài workspace/path traversal vẫn bị từ chối."""
    ws = Workspace(sample_repo, "run_traversal", base_dir=tmp_path / "workspaces")

    # Traversal qua '..'
    with pytest.raises(InvalidTargetError):
        run_pytest(ws.path, targets=["../outside.py"])

    # Đường dẫn tuyệt đối ngoài workspace
    outside_file = tmp_path / "external_test.py"
    outside_file.write_text("def test_x(): pass\n", encoding="utf-8")
    with pytest.raises(InvalidTargetError):
        run_pytest(ws.path, targets=[str(outside_file)])

    # Target không tồn tại bên trong workspace
    with pytest.raises(InvalidTargetError):
        run_pytest(ws.path, targets=["tests/non_existent.py"])

    # Kiểm tra tuỳ chọn raise_on_target_error=False
    report = run_pytest(ws.path, targets=["../outside.py"], raise_on_target_error=False)
    assert report.exit_code == -1
    assert "không hợp lệ" in (report.error_message or "")


# --- 12. Traceback vẫn được rút gọn và lọc bí mật ---


def test_traceback_truncated_and_secrets_redacted(tmp_path, sample_repo, mock_isolation):
    """12. Traceback vẫn được rút gọn và lọc bí mật."""
    ws = Workspace(sample_repo, "run_redact", base_dir=tmp_path / "workspaces")
    fail_test = ws.path / "tests" / "test_leak.py"

    secret_raw = "CANARY-LEAK-TOKEN-SECRET-998877"
    long_noise = "long_error_description_" * 80

    fail_test.write_text(
        f"def test_with_secret_leak():\n"
        f"    secret_val = '{secret_raw}'\n"
        f"    assert secret_val == '{long_noise}'\n",
        encoding="utf-8",
    )

    report = _run_pytest_with_provider(
        ws.path,
        targets=["tests/test_leak.py"],
        timeout_seconds=120.0,
        provider=mock_isolation,
    )
    assert report.failed == 1
    assert len(report.tests) == 1
    msg = report.tests[0].message

    # Không được lộ giá trị secret chưa che
    assert secret_raw not in msg
    # Phải có nhãn [REDACTED]
    assert "CANARY-[REDACTED]" in msg
    # Độ dài phải được cắt gọn
    assert len(msg) <= 850
    assert "... [truncated]" in msg


# --- Bổ sung các kiểm thử biên an toàn ---


def test_workspace_run_id_validation(tmp_path, sample_repo):
    """run_id chứa ký tự đặc biệt hoặc traversal bị từ chối ngay khi tạo."""
    with pytest.raises(ValueError, match="run_id không hợp lệ"):
        Workspace(sample_repo, "../escape", base_dir=tmp_path / "workspaces")

    with pytest.raises(ValueError, match="run_id không hợp lệ"):
        Workspace(sample_repo, "run@bad", base_dir=tmp_path / "workspaces")


def test_workspace_checkpoint_duplicate_and_unknown_restore(tmp_path, sample_repo):
    """Không cho phép trùng tên checkpoint và báo lỗi rõ khi restore checkpoint không tồn tại."""
    ws = Workspace(sample_repo, "run_dup_ckpt", base_dir=tmp_path / "workspaces")
    ws.checkpoint("step1")

    with pytest.raises(CheckpointError, match="đã tồn tại"):
        ws.checkpoint("step1")

    with pytest.raises(CheckpointError, match="Không tìm thấy checkpoint"):
        ws.restore("non_existent_checkpoint")


def test_run_pytest_empty_targets_runs_all_tests(tmp_path, sample_repo, mock_isolation):
    """Khi targets=None hoặc rỗng, runner tự động chạy toàn bộ test có trong workspace (seam nội bộ)."""
    ws = Workspace(sample_repo, "run_all", base_dir=tmp_path / "workspaces")
    report = _run_pytest_with_provider(
        ws.path,
        targets=None,
        timeout_seconds=120.0,
        provider=mock_isolation,
    )
    assert report.is_success is True
    assert report.passed == 2
    assert report.total == 2


# --- Bổ sung các kiểm thử cho Cleanup Budget & TimeoutClock ---


def test_cleanup_reserve_budget_calculation():
    """Hàm tính toán ngân sách cleanup trích trước từ deadline và thích ứng theo tổng thời gian."""
    # 1. Với timeout chuẩn 120s: trích tối đa DEFAULT_CLEANUP_BUDGET (5.0s)
    reserve_120 = _calculate_cleanup_reserve(120.0)
    assert reserve_120 == DEFAULT_CLEANUP_BUDGET
    assert reserve_120 == 5.0

    # 2. Với timeout 60s: trích tối đa 5.0s
    reserve_60 = _calculate_cleanup_reserve(60.0)
    assert reserve_60 == 5.0

    # 3. Với timeout 10s: trích 1.0s (10% của 10s)
    reserve_10 = _calculate_cleanup_reserve(10.0)
    assert reserve_10 == 1.0

    # 4. Với timeout ngắn 1.5s: trích tối thiểu 0.2s - 0.25s
    reserve_1_5 = _calculate_cleanup_reserve(1.5)
    assert 0.1 <= reserve_1_5 <= 0.3

    # 5. Thời gian còn lại 0, 0.01, 0.05 không tạo cleanup timeout lớn hơn thời gian còn lại
    assert _calculate_cleanup_reserve(120.0, remaining=0.0) == 0.0
    assert _calculate_cleanup_reserve(120.0, remaining=0.01) <= 0.01
    assert _calculate_cleanup_reserve(120.0, remaining=0.05) <= 0.05
    assert _calculate_cleanup_reserve(1.5, remaining=0.0) == 0.0
    assert _calculate_cleanup_reserve(1.5, remaining=0.01) <= 0.01
    assert _calculate_cleanup_reserve(1.5, remaining=0.05) <= 0.05
    assert _calculate_cleanup_reserve(120.0, remaining=-0.5) == 0.0


def test_docker_cleanup_does_not_exceed_caller_timeout():
    """cleanup_container không ép timeout tối thiểu 0.1s mà tuân thủ timeout caller truyền vào."""
    docker_prov = DockerContainerProvider(image="python:3.12-slim")

    with patch("subprocess.run") as mock_run:
        mock_run.return_value = MagicMock(returncode=0)

        # 1. Gọi với timeout=0.02
        success = docker_prov.cleanup_container("cnt_small", timeout=0.02)
        assert success is True
        mock_run.assert_called_with(
            ["docker", "rm", "-f", "cnt_small"],
            capture_output=True,
            timeout=0.02,
            check=False,
            text=True,
        )

        # 2. Gọi với timeout=0.005
        success = docker_prov.cleanup_container("cnt_tiny", timeout=0.005)
        assert success is True
        assert mock_run.call_args[1]["timeout"] == 0.005

        # 3. Gọi với timeout=0.0 hoặc âm: trả False ngay, không gọi subprocess
        mock_run.reset_mock()
        success_zero = docker_prov.cleanup_container("cnt_zero", timeout=0.0)
        assert success_zero is False
        assert "không đủ" in (docker_prov.last_cleanup_error or "").lower()
        mock_run.assert_not_called()


def test_kill_process_tree_time_deducted_from_cleanup_budget(tmp_path, sample_repo):
    """Thời gian dừng process tree được trừ khỏi ngân sách timeout của khâu cleanup container."""
    ws = Workspace(sample_repo, "run_kill_budget", base_dir=tmp_path / "workspaces")
    docker_prov = DockerContainerProvider(image="python:3.12-slim")

    mock_proc = MagicMock()
    mock_proc.pid = 77777
    mock_proc.communicate.side_effect = subprocess.TimeoutExpired(cmd=["docker", "run"], timeout=1.0)
    mock_proc.kill.side_effect = lambda: time.sleep(0.12)

    # Giả lập dừng Docker CLI tiêu tốn 0.12s (Windows dùng proc.kill; POSIX dùng process group).
    def fake_kill_process_tree(pid, timeout=None, *, process_group_id=None):
        time.sleep(0.12)

    with patch.object(docker_prov, "is_available", return_value=True), \
         patch.object(docker_prov, "verify_ready"), \
         patch("subprocess.Popen", return_value=mock_proc), \
         patch("harness.sandbox.runner.kill_process_tree", side_effect=fake_kill_process_tree), \
         patch.object(docker_prov, "cleanup_container", wraps=docker_prov.cleanup_container) as spy_cleanup, \
         patch("subprocess.run") as mock_run:

        mock_run.return_value = MagicMock(returncode=0)

        # Tổng timeout 0.6s
        report = _run_pytest_with_provider(
            ws.path,
            targets=["tests/test_math.py"],
            timeout_seconds=0.6,
            provider=docker_prov,
        )

        assert report.timed_out is True
        spy_cleanup.assert_called()
        if os.name == "nt":
            mock_proc.kill.assert_called_once()
        else:
            # Timeout truyền vào cleanup_container phải trừ thời gian dừng process group.
            assert spy_cleanup.call_args[1].get("timeout") <= 0.48
        cleanup_timeout_passed = spy_cleanup.call_args[1].get("timeout")
        assert cleanup_timeout_passed is not None
        assert cleanup_timeout_passed <= 0.6


def test_docker_rm_failure_reports_cleanup_error(tmp_path, sample_repo):
    """Khi docker rm -f thất bại (exit code != 0), báo lỗi cleanup và không đánh dấu container đã dọn."""
    ws = Workspace(sample_repo, "run_rm_fail", base_dir=tmp_path / "workspaces")
    docker_prov = DockerContainerProvider(image="python:3.12-slim")

    with patch.object(docker_prov, "is_available", return_value=True), \
         patch.object(docker_prov, "verify_ready"), \
         patch("subprocess.Popen") as mock_popen, \
         patch("subprocess.run") as mock_run:

        # Giả lập test chạy bình thường và thành công
        mock_proc = MagicMock()
        mock_proc.pid = 55555
        mock_proc.returncode = 0
        mock_proc.communicate.return_value = ("mock stdout", "")
        mock_popen.return_value = mock_proc

        # Nhưng docker rm -f trả về lỗi 1 (daemon error)
        mock_run.return_value = MagicMock(returncode=1, stderr="Error response from daemon: cannot remove container", stdout="")

        report = _run_pytest_with_provider(
            ws.path,
            targets=["tests/test_math.py"],
            timeout_seconds=5.0,
            provider=docker_prov,
        )

        # 1. Báo cáo ghi nhận cleanup thất bại
        assert report.cleanup_success is False
        assert report.cleanup_error is not None
        assert "cannot remove container" in report.cleanup_error
        # 2. Toàn lượt không được coi là success vì cleanup hỏng
        assert report.is_success is False
        assert "Cleanup failure" in (report.error_message or "")


def test_docker_rm_timeout_reports_cleanup_error(tmp_path, sample_repo):
    """Khi docker rm -f bị timeout, báo lỗi cleanup và không đánh dấu container đã dọn."""
    ws = Workspace(sample_repo, "run_rm_to", base_dir=tmp_path / "workspaces")
    docker_prov = DockerContainerProvider(image="python:3.12-slim")

    with patch.object(docker_prov, "is_available", return_value=True), \
         patch.object(docker_prov, "verify_ready"), \
         patch("subprocess.Popen") as mock_popen, \
         patch("subprocess.run") as mock_run:

        # Giả lập test process
        mock_proc = MagicMock()
        mock_proc.pid = 66666
        mock_proc.returncode = 0
        mock_proc.communicate.return_value = ("", "")
        mock_popen.return_value = mock_proc

        # docker rm -f ném TimeoutExpired
        mock_run.side_effect = subprocess.TimeoutExpired(cmd=["docker", "rm", "-f"], timeout=0.5)

        report = _run_pytest_with_provider(
            ws.path,
            targets=["tests/test_math.py"],
            timeout_seconds=5.0,
            provider=docker_prov,
        )

        assert report.cleanup_success is False
        assert report.cleanup_error is not None
        assert "timeout" in report.cleanup_error.lower()
        assert report.is_success is False


def test_successful_cleanup_not_called_repeatedly(tmp_path, sample_repo):
    """Khi cleanup container đã thành công một lần, các bước sau (finally) không gọi lại docker rm -f."""
    ws = Workspace(sample_repo, "run_rm_once", base_dir=tmp_path / "workspaces")
    docker_prov = DockerContainerProvider(image="python:3.12-slim")

    mock_proc = MagicMock()
    mock_proc.pid = 44444
    mock_proc.communicate.side_effect = subprocess.TimeoutExpired(cmd=["docker", "run"], timeout=1.0)

    with patch.object(docker_prov, "is_available", return_value=True), \
         patch.object(docker_prov, "verify_ready"), \
         patch("subprocess.Popen", return_value=mock_proc), \
         patch.object(docker_prov, "cleanup_container", wraps=docker_prov.cleanup_container) as spy_cleanup, \
         patch("subprocess.run") as mock_run:

        mock_run.return_value = MagicMock(returncode=0)

        report = _run_pytest_with_provider(
            ws.path,
            targets=["tests/test_math.py"],
            timeout_seconds=1.5,
            provider=docker_prov,
        )

        assert report.timed_out is True
        assert report.cleanup_success is True
        # Chỉ gọi đúng 1 lần duy nhất trong toàn bộ luồng
        assert spy_cleanup.call_count == 1


def test_cleanup_budget_prevents_exceeding_overall_deadline(tmp_path, sample_repo):
    """Lượt chạy không vượt quá deadline do cleanup cố định; ngân sách cleanup nằm trong deadline."""
    ws = Workspace(sample_repo, "run_cleanup_budget", base_dir=tmp_path / "workspaces")

    class TimedCleanupProvider(NetworkIsolationProvider):
        name: str = "timed_cleanup_provider"
        is_container: bool = True

        def __init__(self) -> None:
            self.cleanup_called: bool = False
            self.cleanup_timeout_received: float | None = None
            self.cleaned_container_name: str | None = None

        def is_available(self, timeout: float = 2.0) -> bool:
            return True

        def verify_ready(self, timeout: float = 15.0) -> None:
            pass

        def wrap_command(self, cmd: list[str], root_path: Path | None = None) -> list[str]:
            return cmd

        def cleanup_container(self, container_name: str | None, timeout: float = 5.0) -> None:
            self.cleanup_called = True
            self.cleanup_timeout_received = timeout
            self.cleaned_container_name = container_name
            # Mô phỏng lệnh docker rm -f tiêu tốn một phần thời gian nhỏ
            time.sleep(min(0.05, timeout))

    provider = TimedCleanupProvider()

    # Tạo một test treo vĩnh viễn
    hang_test = ws.path / "tests" / "test_cleanup_hang.py"
    hang_test.write_text(
        "import time\n"
        "def test_hang():\n"
        "    while True:\n"
        "        time.sleep(0.05)\n",
        encoding="utf-8",
    )

    timeout_limit = 0.8
    t0 = time.monotonic()
    report = _run_pytest_with_provider(
        ws.path,
        targets=["tests/test_cleanup_hang.py"],
        timeout_seconds=timeout_limit,
        provider=provider,
    )
    elapsed = time.monotonic() - t0

    # 1. Phải báo timed_out=True
    assert report.timed_out is True
    # 2. Tổng thời gian không được vượt quá deadline + độ trễ tiến trình nhỏ (không bị cộng 5.0s cố định)
    assert elapsed < 1.6
    # 3. Cleanup phải được gọi
    assert provider.cleanup_called is True
    assert provider.cleaned_container_name is not None
    assert provider.cleaned_container_name.startswith("harness_")
    # 4. Timeout truyền cho cleanup_container không được là 5.0s cố định mà phải <= timeout_limit
    assert provider.cleanup_timeout_received is not None
    assert provider.cleanup_timeout_received <= timeout_limit
    assert provider.cleanup_timeout_received < 5.0
    # 5. duration trong báo cáo phản ánh thời gian thực tế
    assert report.duration == pytest.approx(elapsed, abs=0.3)


def test_timeout_still_invokes_container_cleanup(tmp_path, sample_repo):
    """Khi test bị timeout, container vẫn được dừng/xoá và báo cáo ghi nhận timed_out=True."""
    ws = Workspace(sample_repo, "run_to_cleans", base_dir=tmp_path / "workspaces")
    docker_prov = DockerContainerProvider()

    mock_proc = MagicMock()
    mock_proc.pid = 88888
    # Mô phỏng tiến trình docker run bị treo và phát sinh TimeoutExpired
    mock_proc.communicate.side_effect = subprocess.TimeoutExpired(cmd=["docker", "run"], timeout=1.0)

    with patch.object(docker_prov, "is_available", return_value=True), \
         patch.object(docker_prov, "verify_ready"), \
         patch("subprocess.Popen", return_value=mock_proc), \
         patch.object(docker_prov, "cleanup_container", wraps=docker_prov.cleanup_container) as spy_cleanup, \
         patch("subprocess.run") as mock_run:

        report = _run_pytest_with_provider(
            ws.path,
            targets=["tests/test_math.py"],
            timeout_seconds=1.2,
            provider=docker_prov,
        )

        # 1. Báo cáo ghi nhận timeout
        assert report.timed_out is True
        assert "timed out after 1.2s" in (report.error_message or "")
        # 2. Cleanup container được gọi
        spy_cleanup.assert_called()
        cleaned_name = spy_cleanup.call_args[0][0]
        assert cleaned_name.startswith("harness_")
        # 3. docker rm -f được thực thi với timeout hữu hạn
        docker_rm_calls = [
            c for c in mock_run.call_args_list
            if c[0][0][:3] == ["docker", "rm", "-f"] and c[0][0][3] == cleaned_name
        ]
        assert len(docker_rm_calls) >= 1
        cleanup_kwargs = docker_rm_calls[0][1]
        assert cleanup_kwargs.get("timeout") is not None
        assert 0 < cleanup_kwargs.get("timeout") <= 1.2
        # 4. duration phản ánh thời gian thực tế
        assert report.duration > 0.0


def test_windows_fallback_taskkill_does_not_exceed_wait_timeout():
    """Fallback taskkill trên Windows không ép timeout tối thiểu 0.05s mà tuân thủ wait_timeout."""
    # Giả lập sys.platform == "win32" và psutil bị lỗi / không có
    with patch("sys.platform", "win32"), \
         patch.dict("sys.modules", {"psutil": None}), \
         patch("subprocess.run") as mock_run, \
         patch("subprocess.Popen") as mock_popen, \
         patch("os.kill") as mock_os_kill:

        # 1. Với timeout = 0.02s (< 0.05s): taskkill phải nhận đúng timeout=0.02
        kill_process_tree(pid=9999, timeout=0.02)
        mock_run.assert_called_with(
            ["taskkill", "/F", "/T", "/PID", "9999"],
            capture_output=True,
            timeout=0.02,
            check=False,
        )

        # 2. Với timeout = 0.0s: không gọi subprocess.run chờ vô ích; kích hoạt non-waiting termination
        mock_run.reset_mock()
        kill_process_tree(pid=9999, timeout=0.0)
        mock_run.assert_not_called()
        mock_popen.assert_called_once_with(
            ["taskkill", "/F", "/T", "/PID", "9999"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        mock_os_kill.assert_called_once_with(9999, signal.SIGTERM)


def test_windows_fallback_zero_wait_timeout_triggers_immediate_kill():
    """Khi không có psutil trên Windows và wait_timeout=0, hành động dừng ngay lập tức được kích hoạt."""
    with patch("sys.platform", "win32"), \
         patch.dict("sys.modules", {"psutil": None}), \
         patch("subprocess.Popen") as mock_popen, \
         patch("subprocess.run") as mock_run, \
         patch("os.kill") as mock_os_kill:

        kill_process_tree(pid=8888, timeout=0.0)

        # Không gọi subprocess.run chờ vô ích
        mock_run.assert_not_called()
        # Hành động dừng ngay không chờ phải được gọi
        mock_popen.assert_called_once_with(
            ["taskkill", "/F", "/T", "/PID", "8888"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        mock_os_kill.assert_called_once_with(8888, signal.SIGTERM)


def test_popen_startup_delay_deducted_from_exec_timeout(tmp_path, sample_repo):
    """Độ trễ khởi tạo Popen() được trừ khỏi ngân sách thực thi; proc.communicate chỉ nhận phần còn lại."""
    ws = Workspace(sample_repo, "run_popen_delay", base_dir=tmp_path / "workspaces")
    docker_prov = DockerContainerProvider(image="python:3.12-slim")

    mock_proc = MagicMock()
    mock_proc.pid = 77777
    mock_proc.returncode = 0
    mock_proc.communicate.return_value = ("mock stdout", "")

    # Giả lập Popen tiêu tốn 0.20s
    def fake_popen(*args, **kwargs):
        time.sleep(0.20)
        return mock_proc

    with patch.object(docker_prov, "is_available", return_value=True), \
         patch.object(docker_prov, "verify_ready"), \
         patch("subprocess.Popen", side_effect=fake_popen), \
         patch.object(docker_prov, "cleanup_container", return_value=True):

        timeout_total = 1.0
        # Ngân sách cleanup dự kiến cho 1.0s là ~0.10s
        # Nếu không trừ Popen, communicate sẽ nhận ~0.90s.
        # Với Popen mất 0.20s, communicate chỉ được nhận <= 0.72s.
        report = _run_pytest_with_provider(
            ws.path,
            targets=["tests/test_math.py"],
            timeout_seconds=timeout_total,
            provider=docker_prov,
        )

        mock_proc.communicate.assert_called_once()
        call_timeout = mock_proc.communicate.call_args[1].get("timeout")
        assert call_timeout is not None
        # Khẳng định timeout truyền vào communicate bị trừ đi độ trễ Popen
        assert call_timeout <= 0.72
        assert call_timeout < 0.85
        assert report.cleanup_success is True


def test_popen_delay_exhausts_exec_budget_terminates_immediately_and_times_out(tmp_path, sample_repo):
    """Khi Popen() mất quá nhiều thời gian khiến sau Popen không còn ngân sách thực thi dương:
    Runner dừng process/container ngay, dọn dẹp trong ngân sách còn lại và trả timed_out=True mà không gọi communicate.
    """
    ws = Workspace(sample_repo, "run_popen_exhaust", base_dir=tmp_path / "workspaces")
    docker_prov = DockerContainerProvider(image="python:3.12-slim")

    mock_proc = MagicMock()
    mock_proc.pid = 66666
    mock_proc.communicate.return_value = ("", "")

    # Tổng timeout 0.22s, min teardown reserve cho container là 0.10s.
    # Ngân sách ban đầu ~0.12s. Popen ngủ 0.15s -> sau Popen chỉ còn ~0.07s (< 0.10s teardown reserve).
    # exec_timeout sau Popen sẽ <= 0.
    def slow_popen(*args, **kwargs):
        time.sleep(0.15)
        return mock_proc

    with patch.object(docker_prov, "is_available", return_value=True), \
         patch.object(docker_prov, "verify_ready"), \
         patch("subprocess.Popen", side_effect=slow_popen), \
         patch.object(docker_prov, "cleanup_container", return_value=True) as spy_cleanup, \
         patch("harness.sandbox.runner.kill_process_tree") as spy_kill:

        report = _run_pytest_with_provider(
            ws.path,
            targets=["tests/test_math.py"],
            timeout_seconds=0.22,
            provider=docker_prov,
        )

        # 1. communicate không được gọi với timeout execution bình thường
        mock_proc.communicate.assert_not_called()
        # 2. Dừng Docker CLI và cleanup container ngay lập tức
        if os.name == "nt":
            mock_proc.kill.assert_called_once()
        else:
            spy_kill.assert_called()
        spy_cleanup.assert_called()
        # 3. Báo cáo ghi nhận timed_out=True
        assert report.timed_out is True
        assert "hết ngân sách thực thi sau khi khởi chạy tiến trình" in (report.error_message or "")
        assert report.cleanup_success is True


def test_very_short_remaining_before_popen_refuses_to_launch_and_does_not_overshoot(tmp_path, sample_repo):
    """Khi thời gian còn lại trước Popen < 0.05s (hoặc < min_teardown_required), runner từ chối Popen và không vượt ngân sách."""
    ws = Workspace(sample_repo, "run_short_rem", base_dir=tmp_path / "workspaces")
    docker_prov = DockerContainerProvider(image="python:3.12-slim")

    # Giả lập preflight verify_ready tiêu tốn thời gian khiến remaining trước Popen chỉ còn 0.03s (< 0.05s)
    class FastDepletingProvider(DockerContainerProvider):
        def verify_ready(self, timeout: float = 15.0) -> None:
            # Ngủ gần hết timeout để remaining còn lại cực ngắn (< 0.05s)
            time.sleep(0.06)

    provider = FastDepletingProvider(image="python:3.12-slim")

    with patch.object(provider, "is_available", return_value=True), \
         patch("subprocess.Popen") as mock_popen, \
         patch("subprocess.run") as mock_subproc_run:

        # Tổng timeout 0.08s, sau verify_ready ngủ 0.06s thì còn lại ~0.02s (< 0.05s)
        report = _run_pytest_with_provider(
            ws.path,
            targets=["tests/test_math.py"],
            timeout_seconds=0.08,
            provider=provider,
        )

        # 1. Tuyệt đối không khởi chạy tiến trình con pytest hoặc container
        mock_popen.assert_not_called()
        # 2. Báo cáo ghi nhận timeout do deadline quá gần trước Popen
        assert report.timed_out is True
        assert report.cleanup_success is True
        assert "không đủ cho dừng tiến trình và cleanup" in (report.error_message or "")
        # 3. Tổng thời gian không được vượt ngân sách timeout quá biên độ
        assert report.duration < 0.20


def test_exec_timeout_does_not_leave_remaining_lower_than_teardown_reserve():
    """Hàm phân bổ không bao giờ cấp exec_timeout khiến thời gian còn lại thấp hơn ngân sách dừng/cleanup."""
    # Khi total_timeout = 1.0s, remaining = 0.15s:
    # min_teardown_required cho container là MIN_TEARDOWN_RESERVE (0.10s)
    # cleanup_reserve tính được ít nhất là 0.10s
    # exec_timeout = remaining - cleanup_reserve <= 0.05s
    # đảm bảo phần còn lại cho teardown >= 0.10s
    reserve_container = _calculate_cleanup_reserve(1.0, remaining=0.15, has_container=True)
    assert reserve_container >= MIN_TEARDOWN_RESERVE
    assert 0.15 - reserve_container <= 0.15 - MIN_TEARDOWN_RESERVE

    # Khi không có container, min_teardown là MIN_TASKKILL_TIMEOUT (0.05s)
    reserve_no_cnt = _calculate_cleanup_reserve(1.0, remaining=0.08, has_container=False)
    assert reserve_no_cnt >= MIN_TASKKILL_TIMEOUT
    assert 0.08 - reserve_no_cnt <= 0.08 - MIN_TASKKILL_TIMEOUT


def test_uc3_runs_created_reproduction_before_accepting_evidence(sample_repo, mock_isolation):
    from harness.agents import run_bugfix_agent
    from harness.llm import FakeLLM, reply_tools, tool_call
    from harness.safety import PathJail
    from harness.schemas import IssueInput
    from harness.tracing import Tracer

    # Fixed local fixture: use the runner's test seam to execute actual pytest.
    (sample_repo / "pytest.ini").write_text("[pytest]\n", encoding="utf-8")
    target = "test_repro.py::test_negative"
    submission = reply_tools(
        tool_call(
            "submit_reproduce",
            failing_tests=[target],
            relevant_tests=[target],
            relevance_reason="Checks the negative value",
            summary="Expected -1",
        )
    )
    model = FakeLLM(
        [
            reply_tools(
                tool_call(
                    "apply_patch",
                    path="test_repro.py",
                    # Test tự viết phải gọi vào code của repo (src/math_mod.py).
                    content=(
                        "from src.math_mod import add\n\n"
                        "def test_negative():\n    assert add(1, 0) == -1\n"
                    ),
                )
            ),
            submission,
            reply_tools(tool_call("run_tests", target=target)),
            submission,
        ]
    )
    result = run_bugfix_agent(
        "reproduce",
        IssueInput(title="Wrong sign"),
        llm=model,
        jail=PathJail(sample_repo),
        project_root=Path(__file__).resolve().parents[1],
        tracer=Tracer(),
        runner_fn=lambda **kw: _run_pytest_with_provider(provider=mock_isolation, **kw),
    )
    assert result.repairs == 1
    assert result.output.failing_tests == [target]
    assert "assert 1 == -1" in model.calls[-1].messages[-1].content
