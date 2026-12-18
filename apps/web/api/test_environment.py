"""Prepare the default test image before running pytest offline."""

import subprocess
import sys
import threading

from harness.safety import redact_secret_values
from harness.sandbox import (
    DEFAULT_DOCKER_IMAGE,
    NetworkIsolationUnavailableError,
    get_default_docker_image,
)
from harness.sandbox.runner import DEFAULT_PYTEST_VERSION

_image_lock = threading.Lock()
_DOCKERFILE = (
    "FROM python:3.12-slim\n"
    f"RUN python -m pip install --no-cache-dir pytest=={DEFAULT_PYTEST_VERSION} pytest-cov pytz\n"
    "WORKDIR /workspace\n"
)


def prepare_test_image(tracer):
    if sys.platform != "win32" or get_default_docker_image() != DEFAULT_DOCKER_IMAGE:
        return
    tracer.event("environment.prepare", image=DEFAULT_DOCKER_IMAGE)
    try:
        with _image_lock:
            daemon = subprocess.run(
                ["docker", "info"], capture_output=True, text=True, timeout=10, check=False
            )
            if daemon.returncode:
                raise NetworkIsolationUnavailableError(
                    "Docker daemon chưa hoạt động. Mở Docker Desktop rồi thử lại với issue mới."
                )
            probe = subprocess.run(
                [
                    "docker",
                    "run",
                    "--rm",
                    "--network",
                    "none",
                    "--pull=never",
                    "--entrypoint",
                    "python",
                    DEFAULT_DOCKER_IMAGE,
                    "-c",
                    "import pytest; import pytest_cov; import pytz; "
                    f"assert pytest.__version__ == {DEFAULT_PYTEST_VERSION!r}, pytest.__version__",
                ],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            if probe.returncode == 0:
                tracer.event("environment.ready", image=DEFAULT_DOCKER_IMAGE, reused=True)
                return
            tracer.event("environment.build", image=DEFAULT_DOCKER_IMAGE)
            # The build receives only this trusted Dockerfile, never repo code or credentials.
            built = subprocess.run(
                ["docker", "build", "--tag", DEFAULT_DOCKER_IMAGE, "-"],
                input=_DOCKERFILE,
                capture_output=True,
                text=True,
                timeout=300,
                check=False,
            )
            if built.returncode:
                detail = redact_secret_values((built.stderr or built.stdout or "")[-1500:])
                raise NetworkIsolationUnavailableError(
                    "Không chuẩn bị được image pytest. Bước build cần Internet. " + detail
                )
            tracer.event("environment.ready", image=DEFAULT_DOCKER_IMAGE, reused=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        message = (
            "Không gọi được Docker hoặc quá thời gian chuẩn bị image pytest. "
            "Kiểm tra Docker Desktop và kết nối mạng."
        )
        tracer.event("environment.error", message=message)
        raise NetworkIsolationUnavailableError(message) from exc
    except NetworkIsolationUnavailableError as exc:
        tracer.event("environment.error", message=str(exc))
        raise
