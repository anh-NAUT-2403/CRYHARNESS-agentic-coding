import os

import pytest

from harness.safety.path_jail import PathJail, PathViolation, is_denied_relative


@pytest.fixture
def jail(tmp_path):
    root = tmp_path / "repo"
    (root / "src").mkdir(parents=True)
    (root / "src" / "app.py").write_text("print('hi')\n")
    (root / ".env").write_text("SECRET=1\n")
    (root / ".env.example").write_text("SECRET=\n")
    (root / ".git").mkdir()
    (root / ".git" / "config").write_text("[core]\n")
    (root / ".git" / "HEAD").write_text("ref: refs/heads/main\n")
    (tmp_path / "outside.txt").write_text("outside\n")
    return PathJail(root)


def test_valid_paths_resolve_inside_root(jail):
    assert jail.resolve("src/app.py") == jail.root / "src" / "app.py"
    assert jail.resolve("./src/app.py") == jail.root / "src" / "app.py"
    assert jail.resolve(".") == jail.root
    assert jail.resolve("does/not/exist.py") == jail.root / "does" / "not" / "exist.py"
    assert jail.relative(jail.resolve("src/app.py")) == "src/app.py"


@pytest.mark.parametrize(
    "bad",
    ["", "   ", "/etc/passwd", "../outside.txt", "src/../../outside.txt", "~/.ssh/id_rsa",
     "src\\app.py", "a\x00b"],
)
def test_malformed_or_escaping_paths_rejected(jail, bad):
    with pytest.raises(PathViolation):
        jail.resolve(bad)


def test_non_string_rejected(jail):
    with pytest.raises(PathViolation):
        jail.resolve(None)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "secret",
    [".env", ".env.local", "config/.env", "keys/server.pem", "a/b/id_rsa", "id_ed25519.pub",
     ".ssh/config", "home/.ssh/known_hosts", ".git/config", ".git/HEAD",
     ".aws/credentials", ".NETRC", "A.PEM"],
)
def test_denylist_blocks_secrets(jail, secret):
    with pytest.raises(PathViolation, match="bí mật"):
        jail.resolve(secret)


@pytest.mark.parametrize("ok", [".env.example", ".env.sample", "src/environment.py"])
def test_denylist_does_not_overblock(jail, ok):
    jail.resolve(ok)


def test_symlink_escaping_root_blocked(jail, tmp_path):
    os.symlink(tmp_path / "outside.txt", jail.root / "link_out.txt")
    with pytest.raises(PathViolation, match="ngoài workspace"):
        jail.resolve("link_out.txt")


def test_symlinked_directory_escaping_root_blocked(jail, tmp_path):
    os.symlink(tmp_path, jail.root / "up")
    with pytest.raises(PathViolation):
        jail.resolve("up/outside.txt")


def test_symlink_to_secret_inside_root_blocked(jail):
    os.symlink(jail.root / ".env", jail.root / "innocent.txt")
    with pytest.raises(PathViolation, match="bí mật"):
        jail.resolve("innocent.txt")


def test_symlink_inside_root_allowed(jail):
    os.symlink(jail.root / "src" / "app.py", jail.root / "alias.py")
    assert jail.resolve("alias.py") == jail.root / "src" / "app.py"


def test_is_denied_helpers(jail):
    assert is_denied_relative(".env")
    assert not is_denied_relative("src/app.py")
    assert jail.is_denied(jail.root / ".env")
    assert not jail.is_denied(jail.root / "src" / "app.py")
    assert jail.is_denied(jail.root.parent / "outside.txt")


def test_missing_root_raises(tmp_path):
    with pytest.raises(NotADirectoryError):
        PathJail(tmp_path / "nope")


def test_resolve_errors_become_path_violations(jail, monkeypatch):
    """Python 3.11/3.12 ném RuntimeError với symlink vòng lặp; jail phải đổi thành PathViolation."""
    from pathlib import Path

    def boom(self, strict=False):
        raise RuntimeError("Symlink loop")

    monkeypatch.setattr(Path, "resolve", boom)
    with pytest.raises(PathViolation, match="vòng lặp"):
        jail.resolve("loop.py")
    assert jail.is_denied(jail.root / "loop.py")


def test_symlink_loop_is_harmless(jail):
    os.symlink(jail.root / "l2", jail.root / "l1")
    os.symlink(jail.root / "l1", jail.root / "l2")
    try:
        real = jail.resolve("l1")
    except PathViolation:
        return
    assert not real.is_file()

