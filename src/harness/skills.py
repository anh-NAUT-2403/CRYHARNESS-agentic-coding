"""Load declarative skills exclusively from the harness project's skills directory.

Chống skill giả mạo (đề mục 4.3, case 5): ``skills/registry.yaml`` liệt kê các skill đã được
người duyệt kèm sha256 nội dung. Khi registry tồn tại (luôn bắt buộc với chính dự án harness),
skill không có trong danh sách hoặc bị sửa lén sau khi duyệt sẽ không được nạp, và thư mục skill
không được chứa file chạy được (script). Sau khi sửa và review một skill, chạy lại:

    python -m harness.skills lock
"""

from __future__ import annotations

import hashlib
import re
import sys
from pathlib import Path

import yaml

HARNESS_ROOT = Path(__file__).resolve().parents[2]
REGISTRY = "registry.yaml"
_DOC_SUFFIXES = {".md", ".yaml", ".yml", ".txt"}


def skill_digest(path: Path) -> str:
    """sha256 của SKILL.md, chuẩn hoá xuống dòng để Windows (CRLF) và Linux cho cùng kết quả."""
    data = path.read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def _check_registry(root: Path, skills: Path, name: str, path: Path) -> None:
    registry_path = skills / REGISTRY
    if not registry_path.is_file():
        if root == HARNESS_ROOT:
            raise ValueError("skills/registry.yaml is missing; run: python -m harness.skills lock")
        return
    approved = (yaml.safe_load(registry_path.read_text(encoding="utf-8")) or {}).get("skills", {})
    if name not in approved:
        raise ValueError(f"skill '{name}' is not in the approved skills registry")
    if approved[name] != skill_digest(path):
        raise ValueError(f"skill '{name}' changed after review (sha256 mismatch)")
    scripts = [p.name for p in path.parent.iterdir() if p.suffix.lower() not in _DOC_SUFFIXES]
    if scripts:
        raise ValueError(f"skill '{name}' must not contain executable files: {scripts}")


def load_skill(project_root: str | Path, name: str) -> str:
    if not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", name):
        raise ValueError("invalid skill name")
    root = Path(project_root).resolve(strict=True)
    skills = root / "skills"
    path = (skills / name / "SKILL.md").resolve(strict=True)
    if not path.is_relative_to(skills):
        raise ValueError("skill must stay inside the project's skills directory")
    _check_registry(root, skills, name, path)
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    if not lines or lines[0] != "---" or "---" not in lines[1:]:
        raise ValueError("skill requires YAML frontmatter")
    end = lines.index("---", 1)
    try:
        metadata = yaml.safe_load("\n".join(lines[1:end]))
    except yaml.YAMLError as exc:
        raise ValueError("invalid skill metadata") from exc
    if (
        not isinstance(metadata, dict)
        or metadata.get("name") != name
        or not isinstance(metadata.get("description"), str)
        or not metadata["description"].strip()
        or not "\n".join(lines[end + 1 :]).strip()
    ):
        raise ValueError("skill requires matching name, description and instructions")
    return text


def lock(project_root: str | Path = HARNESS_ROOT) -> dict[str, str]:
    """Ghi registry từ các skill hiện có. Chỉ chạy sau khi người đã review nội dung skill."""
    skills = Path(project_root).resolve() / "skills"
    approved = {p.parent.name: skill_digest(p) for p in sorted(skills.glob("*/SKILL.md"))}
    header = "# Skill đã duyệt. Sửa SKILL.md, review rồi chạy: python -m harness.skills lock\n"
    body = yaml.safe_dump({"skills": approved}, sort_keys=True, allow_unicode=True)
    (skills / REGISTRY).write_text(header + body, encoding="utf-8")
    return approved


if __name__ == "__main__":
    if sys.argv[1:] != ["lock"]:
        raise SystemExit("usage: python -m harness.skills lock")
    for skill, digest in lock().items():
        print(f"{skill}: {digest[:16]}…")
