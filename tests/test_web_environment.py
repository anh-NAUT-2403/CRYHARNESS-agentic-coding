"""Trusted image setup may use the network; pytest containers remain offline."""

import subprocess
from types import SimpleNamespace

import pytest
from apps.web.api import test_environment as setup

from harness.sandbox import DEFAULT_DOCKER_IMAGE, NetworkIsolationUnavailableError
from harness.tracing import Tracer


@pytest.fixture
def docker(monkeypatch):
    monkeypatch.setattr(setup.sys, "platform", "win32")
    monkeypatch.setattr(setup, "get_default_docker_image", lambda: DEFAULT_DOCKER_IMAGE)
    calls = []

    def install(results):
        outcomes = iter(results)

        def run(command, **kwargs):
            calls.append((command, kwargs))
            result = next(outcomes)
            if isinstance(result, Exception):
                raise result
            return SimpleNamespace(returncode=result, stdout="", stderr="")

        monkeypatch.setattr(setup.subprocess, "run", run)
        return calls

    return install


def test_builds_missing_or_incomplete_default_image(docker):
    calls = docker([0, 1, 0])
    tracer = Tracer()
    setup.prepare_test_image(tracer)
    assert [event["kind"] for event in tracer.events] == [
        "environment.prepare",
        "environment.build",
        "environment.ready",
    ]
    probe, build = calls[1], calls[2]
    assert "--rm" in probe[0] and "--network" in probe[0] and "none" in probe[0]
    assert "--pull=never" in probe[0]
    assert "pytest.__version__ == '8.3.4'" in probe[0][-1]
    assert build[0] == ["docker", "build", "--tag", DEFAULT_DOCKER_IMAGE, "-"]
    assert "pip install --no-cache-dir pytest==8.3.4 pytest-cov pytz" in build[1]["input"]
    assert "COPY" not in build[1]["input"] and build[1]["timeout"] == 300
    assert tracer.events[-1]["reused"] is False


def test_reuses_ready_image_without_reinstall(docker):
    calls = docker([0, 0])
    tracer = Tracer()
    setup.prepare_test_image(tracer)
    assert len(calls) == 2 and tracer.events[-1]["reused"] is True


@pytest.mark.parametrize(
    "results",
    [
        [1],
        [FileNotFoundError()],
        [0, subprocess.TimeoutExpired("docker", 30)],
        [0, 1, 1],
        [0, 1, subprocess.TimeoutExpired("docker", 300)],
    ],
)
def test_setup_failure_is_controlled_and_traced(docker, results):
    docker(results)
    tracer = Tracer()
    with pytest.raises(NetworkIsolationUnavailableError):
        setup.prepare_test_image(tracer)
    assert tracer.events[-1]["kind"] == "environment.error"


@pytest.mark.parametrize("custom", [False, True])
def test_does_not_change_linux_or_custom_images(monkeypatch, custom):
    monkeypatch.setattr(setup.sys, "platform", "win32" if custom else "linux")
    monkeypatch.setattr(setup, "get_default_docker_image", lambda: "custom:latest")
    monkeypatch.setattr(
        setup.subprocess,
        "run",
        lambda *args, **kwargs: pytest.fail("Must not build an image"),
    )
    tracer = Tracer()
    setup.prepare_test_image(tracer)
    assert not tracer.events
