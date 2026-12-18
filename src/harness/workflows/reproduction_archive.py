"""Per-repository archive of regression tests verified by UC-03."""

import hashlib
import json
import os
from pathlib import Path

from harness.safety import PathJail, redact_secret_values
from harness.safety.path_jail import PathViolation
from harness.sandbox import Workspace


def _archive_dir(workspace: Workspace) -> Path:
    source = workspace.repo_src
    key = hashlib.sha256(os.path.normcase(str(source)).encode()).hexdigest()[:16]
    directory = workspace.base_dir / ".agent_tests" / f"{source.name}-{key}"
    if directory.resolve() != directory:
        raise ValueError("Test archive cannot use redirected directories")
    return directory


def save_tests(
    workspace: Workspace, title: str, contents: dict[str, bytes], targets: list[str]
) -> tuple[Path, list[str]] | None:
    files = {
        name: data
        for name, data in contents.items()
        if workspace.jail.resolve(name).read_bytes() == data
    }
    if not files:
        return None
    directory = _archive_dir(workspace) / workspace.run_id
    directory.mkdir(parents=True, exist_ok=False)
    jail = PathJail(directory)
    tests = {}
    for name, data in files.items():
        path = jail.resolve(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        tests[name] = {
            "nodes": [node for node in targets if node.startswith(f"{name}::")],
            "sha256": hashlib.sha256(data).hexdigest(),
        }
    # A run is visible to readers only once all its files and metadata are written.
    pending = directory / "manifest.tmp"
    pending.write_text(
        json.dumps(
            {"issue": redact_secret_values(title)[:200], "tests": tests}, ensure_ascii=False
        ),
        encoding="utf-8",
    )
    pending.replace(directory / "manifest.json")
    return directory, list(files)


def recent_tests(workspace: Workspace) -> tuple[list[dict], dict[str, tuple[str, str]]]:
    directory = _archive_dir(workspace)
    manifests = [
        (manifest.stat().st_mtime_ns, manifest)
        for manifest in directory.glob("*/manifest.json")
        if manifest.resolve() == manifest and manifest.is_file()
    ]
    catalog = []
    contents = {}
    seen = set()
    for _, manifest in sorted(manifests, reverse=True)[:3]:
        try:
            data = json.loads(manifest.read_text(encoding="utf-8"))
            tests = data["tests"]
            if not isinstance(tests, dict):
                continue
        except (OSError, ValueError, KeyError, TypeError):
            continue
        jail = PathJail(manifest.parent)
        for name, metadata in tests.items():
            try:
                if workspace.jail.resolve(name).exists():
                    continue
                path = jail.resolve(name)
                if path != manifest.parent / name:
                    continue
                content = path.read_bytes()
                digest = hashlib.sha256(content).hexdigest()
                if digest != metadata["sha256"] or (name, digest) in seen:
                    continue
                test_id = f"{manifest.parent.name}/{name}"
                entry = (name, content.decode("utf-8"))
                catalog.append(
                    {
                        "reuse_test": test_id,
                        "path": name,
                        "issue": data["issue"],
                        "nodes": metadata["nodes"],
                    }
                )
                contents[test_id] = entry
                seen.add((name, digest))
            except (OSError, ValueError, PathViolation, KeyError, TypeError):
                continue
    return catalog, contents
