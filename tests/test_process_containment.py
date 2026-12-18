"""Regression tests for descendants that outlive their original parent."""

import subprocess
import sys
import time

import pytest

from harness.sandbox import run_pytest, runner


@pytest.mark.skipif(sys.platform != "linux", reason="Requires Linux namespaces")
@pytest.mark.parametrize("hang", [False, True], ids=["success", "timeout"])
def test_double_fork_is_cleaned_without_process_monitor(tmp_path, monkeypatch, hang):
    provider = runner.LinuxNamespaceProvider()
    if not provider.is_available():
        pytest.skip(provider.describe_requirement())

    import fcntl

    # Polling can miss a short-lived intermediate parent entirely. Cleanup must
    # still work when the monitor never records any descendants.
    monkeypatch.setattr(runner._ProcessTreeMonitor, "_watch", lambda self: None)
    (tmp_path / "test_daemon.py").write_text(
        "import fcntl, os, time\n"
        "from pathlib import Path\n"
        "def test_daemon():\n"
        "    child = os.fork()\n"
        "    if child == 0:\n"
        "        os.setsid()\n"
        "        if os.fork() != 0:\n"
        "            os._exit(0)\n"
        "        with open('daemon.lock', 'w') as lock:\n"
        "            fcntl.flock(lock, fcntl.LOCK_EX)\n"
        "            Path('ready').touch()\n"
        "            deadline = time.monotonic() + 15\n"
        "            while not Path('stop').exists() and time.monotonic() < deadline:\n"
        "                time.sleep(0.01)\n"
        "        os._exit(0)\n"
        "    os.waitpid(child, 0)\n"
        "    deadline = time.monotonic() + 3\n"
        "    while not Path('ready').exists() and time.monotonic() < deadline:\n"
        "        time.sleep(0.01)\n"
        "    assert Path('ready').exists()\n"
        f"    if {hang!r}:\n"
        "        time.sleep(30)\n",
        encoding="utf-8",
    )
    try:
        report = run_pytest(tmp_path, ["test_daemon.py"], timeout_seconds=5)
        assert (tmp_path / "ready").exists(), report.stdout + report.stderr
        assert report.timed_out is hang
        if not hang:
            assert report.is_success, report
            assert report.passed == 1

        # A kernel lock proves the daemon actually died, without trusting a PID
        # from the test (PID numbers also differ inside the new namespace).
        with (tmp_path / "daemon.lock").open("r+") as lock:
            deadline = time.monotonic() + 1
            while True:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    if time.monotonic() >= deadline:
                        pytest.fail("Detached grandchild survived the test run")
                    time.sleep(0.01)
    finally:
        # Let a leaked daemon exit even when running this regression against
        # the old implementation. Never send signals to test-supplied PIDs.
        (tmp_path / "stop").touch()


def test_network_only_namespace_is_not_considered_available(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(runner.shutil, "which", lambda name: "/usr/bin/unshare")

    def probe(cmd, **kwargs):
        # Model a host where network namespaces work but PID namespaces don't.
        return subprocess.CompletedProcess(cmd, 1 if "--pid" in cmd else 0)

    monkeypatch.setattr(subprocess, "run", probe)
    assert not runner.LinuxNamespaceProvider().is_available()
    monkeypatch.setattr(runner.DockerContainerProvider, "is_available", lambda *a, **kw: True)
    assert isinstance(runner.get_network_isolation_provider(), runner.DockerContainerProvider)


def test_macos_requires_container_process_containment(monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(runner.MacOSSandboxProvider, "is_available", lambda *a, **kw: True)
    monkeypatch.setattr(runner.DockerContainerProvider, "is_available", lambda *a, **kw: True)
    assert isinstance(runner.get_network_isolation_provider(), runner.DockerContainerProvider)

