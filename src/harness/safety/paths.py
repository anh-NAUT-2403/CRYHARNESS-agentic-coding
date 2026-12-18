"""Xác minh đường dẫn LLM: tồn tại trong PathJail, có bằng chứng điều tra."""

from __future__ import annotations

from pathlib import PurePosixPath

from .path_jail import PathJail, PathViolation


def keep_existing_files(
    jail: PathJail,
    candidates: list[str],
    evidence_files: set[str] | list[str] | dict[str, str] | None = None,
) -> tuple[list[str], list[str]]:
    """Xác minh và lọc danh sách file ảnh hưởng do agent đề xuất.

    Quy trình:
    1. Kiểm tra file trong PathJail: tồn tại, không traversal, symlink escape hay bí mật.
    2. Nếu `evidence_files` được cung cấp (tập hợp file mà agent đã thực sự đọc hoặc tìm kiếm
       thành công trong quá trình điều tra), kiểm tra xem candidate có bằng chứng hay không.
    3. Nếu file tồn tại nhưng không có bằng chứng từ quá trình điều tra,
       loại bỏ file và ghi cảnh báo.
    """
    kept: list[str] = []
    warnings: list[str] = []

    normalized_evidence: set[str] | None = None
    if evidence_files is not None:
        normalized_evidence = {str(PurePosixPath(f).as_posix()) for f in evidence_files if f}

    for raw in candidates:
        try:
            real = jail.resolve(raw)
        except PathViolation as exc:
            warnings.append(f"dropped affected file {raw!r}: {exc}")
            continue
        if not real.is_file():
            warnings.append(f"dropped affected file {raw!r}: not found in repository")
            continue
        rel = str(PurePosixPath(jail.relative(real)))

        if normalized_evidence is not None:
            # File phải có bằng chứng trực tiếp từ tool điều tra
            if rel not in normalized_evidence:
                warnings.append(
                    f"dropped affected file {raw!r}: "
                    "file exists but lacks investigation evidence of relevance"
                )
                continue

        if rel not in kept:
            kept.append(rel)
    return kept, warnings
