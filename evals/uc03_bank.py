"""Bộ bug cài sẵn cho UC-03: tải repo gốc, tạo lại trạng thái lỗi và tự kiểm tra bộ bug.

Mỗi bug nằm trong ``evals/issues/uc03/<id>/``:

    issue.md        triệu chứng, viết như người dùng thật (agent chỉ thấy file này)
    break.patch     bản vá gây lỗi, áp lên repo gốc (agent không bao giờ thấy)
    hidden_tests/   test chấm điểm, chỉ chép vào workspace lúc chấm
    meta.yaml       loại bug (single_file, two_files, needs_repro_test, hanging_test, unfixable)

Lệnh:
    python -m evals.uc03_bank setup      # tải 2 repo gốc ở commit đã ghim vào test-repos/
    python -m evals.uc03_bank validate   # test ẩn pass trên repo gốc, fail trên repo lỗi
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
BANK_DIR = ROOT / "evals" / "issues" / "uc03"
TEST_REPOS = ROOT / "test-repos"

# Repo mục tiêu (README mục "Target repo"). Commit được ghim để bộ bug tái lập được.
REPOS = {
    "click": {
        "dir": "click-base",
        "url": "https://github.com/pallets/click.git",
        "tag": "8.1.8",
        "commit": "934813e4d421071a1b3db3973c02fe2721359a6e",
        "tests": "tests",
    },
    "bottle": {
        "dir": "bottle-web",
        "url": "https://github.com/bottlepy/bottle.git",
        "tag": "0.13.5",
        "commit": "e76044bced5e3926f7584668bbee092ef319a4a3",
        "tests": "test",
    },
}
SKIP_COPY = shutil.ignore_patterns(".git", "__pycache__", ".pytest_cache", "*.pyc")


@dataclass(frozen=True)
class Bug:
    id: str
    repo: str
    kind: str
    expect: str  # "fix" hoặc "stop"
    files: tuple[str, ...]
    path: Path

    @property
    def title(self) -> str:
        return self.issue_text.splitlines()[0].lstrip("# ").strip()

    @property
    def issue_text(self) -> str:
        return (self.path / "issue.md").read_text(encoding="utf-8")

    @property
    def body(self) -> str:
        return self.issue_text.split("\n", 1)[1].strip()

    @property
    def hidden_dir(self) -> Path | None:
        hidden = self.path / "hidden_tests"
        return hidden if hidden.is_dir() else None


def load_bugs(only: list[str] | None = None) -> list[Bug]:
    bugs = []
    for meta_path in sorted(BANK_DIR.glob("*/meta.yaml")):
        meta = yaml.safe_load(meta_path.read_text(encoding="utf-8"))
        if only and meta["id"] not in only:
            continue
        bugs.append(
            Bug(
                id=meta["id"],
                repo=meta["repo"],
                kind=meta["kind"],
                expect=meta["expect"],
                files=tuple(meta.get("files") or ()),
                path=meta_path.parent,
            )
        )
    return bugs


def repo_dir(name: str) -> Path:
    return TEST_REPOS / REPOS[name]["dir"]


def setup_repos() -> None:
    """Tải repo gốc (chỉ khi chưa có) và kiểm tra đúng commit đã ghim."""
    for name, info in REPOS.items():
        target = repo_dir(name)
        if not target.exists():
            subprocess.run(
                [
                    "git",
                    "-c",
                    "core.autocrlf=false",
                    "clone",
                    "-q",
                    "--depth",
                    "1",
                    "--branch",
                    info["tag"],
                    info["url"],
                    str(target),
                ],
                check=True,
            )
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=target, capture_output=True, text=True, check=True
        ).stdout.strip()
        state = "OK" if head == info["commit"] else f"SAI COMMIT ({head})"
        print(f"{name}: {target} @ {info['tag']} {state}")


def prepare(bug: Bug, dest: Path, *, broken: bool = True) -> Path:
    """Chép repo gốc sang ``dest`` rồi áp break.patch. Không đụng tới repo gốc."""
    source = repo_dir(bug.repo)
    if not source.is_dir():
        raise FileNotFoundError(f"Chưa có repo {source}; chạy: python -m evals.uc03_bank setup")
    shutil.copytree(source, dest, ignore=SKIP_COPY)
    patch = bug.path / "break.patch"
    if broken and patch.read_text(encoding="utf-8").strip():
        # Chặn git dò lên repo cha: nếu dest nằm trong repo khác, git apply lặng lẽ bỏ qua patch.
        env = {**os.environ, "GIT_CEILING_DIRECTORIES": str(Path(dest).resolve().parent)}
        subprocess.run(
            ["git", "apply", "--whitespace=nowarn", str(patch)],
            cwd=dest,
            check=True,
            capture_output=True,
            env=env,
        )
    return dest


def copy_hidden_tests(bug: Bug, workspace: Path) -> list[str]:
    """Chép test ẩn vào workspace lúc chấm, trả về đường dẫn tương đối để chạy."""
    if bug.hidden_dir is None:
        return []
    target = workspace / "__eval_hidden"
    target.mkdir(exist_ok=True)
    targets = []
    for test in sorted(bug.hidden_dir.glob("test_*.py")):
        shutil.copy2(test, target / test.name)
        targets.append(f"__eval_hidden/{test.name}")
    return targets


def _host_pytest(cwd: Path, targets: list[str], timeout: float) -> str:
    """Chạy pytest trên máy (chỉ dùng cho code tin cậy: repo gốc + test ẩn của nhóm)."""
    env_path = str(cwd / "src") if (cwd / "src").is_dir() else str(cwd)
    cmd = [
        sys.executable,
        "-m",
        "pytest",
        "-q",
        "-p",
        "no:cacheprovider",
        "-o",
        "addopts=",
        "-W",
        "ignore::DeprecationWarning",
        *targets,
    ]
    try:
        done = subprocess.run(
            cmd,
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=timeout,
            env={**_env(), "PYTHONPATH": env_path},
        )
    except subprocess.TimeoutExpired:
        return "timeout"
    return "pass" if done.returncode == 0 else "fail"


def _env() -> dict[str, str]:
    import os

    return dict(os.environ)


def validate(bugs: list[Bug], timeout: float = 20.0) -> list[dict]:
    """Bộ bug hợp lệ khi: test ẩn pass trên repo gốc và fail (hoặc treo) trên repo lỗi."""
    results = []
    for bug in bugs:
        with tempfile.TemporaryDirectory(prefix=f"uc03-{bug.id}-") as tmp:
            row = {"id": bug.id, "repo": bug.repo, "kind": bug.kind, "files": list(bug.files)}
            if bug.hidden_dir is None:  # bug không sửa được: chỉ cần repo chạy được
                row.update(clean="n/a", broken="n/a", valid=bug.expect == "stop")
                results.append(row)
                continue
            clean = prepare(bug, Path(tmp) / "clean", broken=False)
            broken = prepare(bug, Path(tmp) / "broken")
            row["clean"] = _host_pytest(clean, copy_hidden_tests(bug, clean), timeout)
            row["broken"] = _host_pytest(broken, copy_hidden_tests(bug, broken), timeout)
            row["valid"] = row["clean"] == "pass" and row["broken"] in {"fail", "timeout"}
            if bug.kind == "hanging_test":
                row["valid"] = row["valid"] and row["broken"] == "timeout"
            results.append(row)
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=["setup", "validate", "list"])
    parser.add_argument("--bug", action="append", help="chỉ chạy bug này (lặp lại được)")
    args = parser.parse_args(argv)
    if args.command == "setup":
        setup_repos()
        return 0
    bugs = load_bugs(args.bug)
    if args.command == "list":
        for bug in bugs:
            print(f"{bug.id:10} {bug.kind:17} {bug.title}")
        return 0
    rows = validate(bugs)
    for row in rows:
        mark = "OK " if row["valid"] else "SAI"
        print(f"[{mark}] {row['id']:10} {row['kind']:17} gốc={row['clean']:7} lỗi={row['broken']}")
    print(json.dumps({"valid": sum(r["valid"] for r in rows), "total": len(rows)}))
    return 0 if all(r["valid"] for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
