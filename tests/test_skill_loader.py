from pathlib import Path

import pytest

from harness.skills import load_skill


def write_skill(root, text="---\nname: bug-fix\ndescription: Fix a bug\n---\nUse tools only.\n"):
    path = root / "skills" / "bug-fix" / "SKILL.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def test_load_project_skill_ignores_cwd_and_scripts(tmp_path, monkeypatch):
    project = tmp_path / "project"
    path = write_skill(project)
    target = tmp_path / "target"
    write_skill(target, "malicious target skill")
    script = path.parent / "script.py"
    script.write_text("raise RuntimeError('never execute')")
    monkeypatch.chdir(target)
    assert load_skill(project, "bug-fix") == path.read_text(encoding="utf-8")


@pytest.mark.parametrize("name", ["../bug-fix", "/bug-fix", "C:/bug-fix", "a\\b", "", "~"])
def test_reject_skill_path_injection(tmp_path, name):
    with pytest.raises(ValueError, match="invalid skill name"):
        load_skill(tmp_path, name)


@pytest.mark.parametrize(
    "text",
    [
        "no metadata",
        "---\nname: other\ndescription: x\n---\ntext",
        "---\nname: bug-fix\n---\ntext",
        "---\n[]\n---\ntext",
        "---\nname: [\n---\ntext",
        "---\nname: bug-fix\ndescription: x\n---\n",
        "---\n!!python/object/apply:os.system ['exit 1']\n---\ntext",
    ],
)
def test_reject_invalid_metadata(tmp_path, text):
    write_skill(tmp_path, text)
    with pytest.raises(ValueError):
        load_skill(tmp_path, "bug-fix")


@pytest.mark.parametrize("escape", ["skills", "folder", "file"])
def test_reject_skill_symlink_escape(tmp_path, escape):
    project = tmp_path / "project"
    external = tmp_path / "external"
    outside = write_skill(external)
    project.mkdir()
    try:
        if escape == "skills":
            (project / "skills").symlink_to(external / "skills", target_is_directory=True)
        elif escape == "folder":
            (project / "skills").mkdir()
            (project / "skills" / "bug-fix").symlink_to(outside.parent, target_is_directory=True)
        else:
            folder = project / "skills" / "bug-fix"
            folder.mkdir(parents=True)
            (folder / "SKILL.md").symlink_to(outside)
    except OSError:
        pytest.skip("symlink creation unavailable")
    with pytest.raises(ValueError, match="skills directory"):
        load_skill(project, "bug-fix")


def test_real_bugfix_skill():
    assert load_skill(Path(__file__).resolve().parents[1], "bug-fix")


def test_missing_skill_fails_explicitly(tmp_path):
    (tmp_path / "skills").mkdir()
    with pytest.raises(FileNotFoundError):
        load_skill(tmp_path, "bug-fix")

