"""Parse and apply text-only unified diffs without changing file contents implicitly."""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass, replace


@dataclass
class Hunk:
    old_start: int
    old_count: int
    new_start: int
    new_count: int
    lines: list[str]

    def side(self, tags: str) -> list[str]:
        return [line[1:] for line in self.lines if line[0] in tags]


@dataclass
class FilePatch:
    old_path: str | None
    new_path: str | None
    hunks: list[Hunk]

    @property
    def path(self) -> str:
        return self.new_path or self.old_path or ""


HEADER = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@(?:.*)$")
NO_NEWLINE = "\\ No newline at end of file"


def _path(header: str, prefix: str) -> str | None:
    value = header[4:].rstrip("\r\n").split("\t", 1)[0]
    if value.startswith('"'):
        value = ast.literal_eval(value)
    if not isinstance(value, str) or not value:
        raise ValueError("Đường dẫn diff rỗng hoặc không hợp lệ")
    if value == "/dev/null":
        return None
    return value.removeprefix(prefix)


def parse_unified_diff(text: str) -> list[FilePatch]:
    """Accept Git and plain unified headers; reject incomplete or unsupported patches."""
    lines = text.splitlines(keepends=True)
    patches: list[FilePatch] = []
    current: FilePatch | None = None
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith(("diff --git ", "index ", "new file mode 100", "deleted file mode 100")):
            current = None
            i += 1
            continue
        if line.startswith("--- "):
            if i + 1 >= len(lines) or not lines[i + 1].startswith("+++ "):
                raise ValueError("Thiếu header +++ của unified diff")
            old, new = _path(line, "a/"), _path(lines[i + 1], "b/")
            if old is None and new is None:
                raise ValueError("Diff phải có đường dẫn nguồn hoặc đích")
            if old is not None and new is not None and old != new:
                raise ValueError("Không hỗ trợ đổi tên file; hãy dùng diff cùng đường dẫn")
            current = FilePatch(old, new, [])
            patches.append(current)
            i += 2
            continue
        match = HEADER.fullmatch(line.rstrip("\r\n"))
        if match and current is not None:
            old_start, old_count, new_start, new_count = (
                int(value) if value is not None else 1 for value in match.groups()
            )
            if (old_count and old_start == 0) or (new_count and new_start == 0):
                raise ValueError("Vị trí hunk không hợp lệ")
            if old_count == new_count == 0:
                raise ValueError("Hunk rỗng")
            hunk = Hunk(old_start, old_count, new_start, new_count, [])
            i += 1
            old_seen = new_seen = 0
            while old_seen < old_count or new_seen < new_count:
                if i >= len(lines) or lines[i][0] not in " +-\\":
                    raise ValueError("Số dòng hunk không khớp header")
                body = lines[i]
                if body.rstrip("\r\n") == NO_NEWLINE:
                    _remove_newline(hunk)
                elif body[0] in " +-":
                    # A transport newline is optional on the final diff line.
                    hunk.lines.append(body if body.endswith("\n") else body + "\n")
                    old_seen += body[0] in " -"
                    new_seen += body[0] in " +"
                else:
                    raise ValueError("Dòng hunk không hợp lệ")
                if old_seen > old_count or new_seen > new_count:
                    raise ValueError("Số dòng hunk vượt header")
                i += 1
            if i < len(lines) and lines[i].rstrip("\r\n") == NO_NEWLINE:
                _remove_newline(hunk)
                i += 1
            current.hunks.append(hunk)
            continue
        if not line.strip():
            i += 1
            continue
        raise ValueError(f"Dòng ngoài unified diff hoặc hunk sai: {line.rstrip()!r}")

    if not patches or any(not patch.hunks and patch.old_path is not None for patch in patches):
        raise ValueError("Không tìm thấy hunk hợp lệ trong unified diff")
    return patches


def _remove_newline(hunk: Hunk) -> None:
    if not hunk.lines or not hunk.lines[-1].endswith("\n"):
        raise ValueError("Marker không có newline không hợp lệ")
    hunk.lines[-1] = hunk.lines[-1].removesuffix("\n").removesuffix("\r")


def apply_hunks(original: str, hunks: list[Hunk]) -> str:
    """Apply exact contexts and positions, preserving every original line ending."""
    # read_file/LLM transport uses LF; retain the source convention for uniform CRLF files.
    if (
        "\r\n" in original
        and "\n" not in original.replace("\r\n", "")
        and not any("\r\n" in line for hunk in hunks for line in hunk.lines)
    ):
        hunks = [
            replace(hunk, lines=[line.replace("\n", "\r\n") for line in hunk.lines])
            for hunk in hunks
        ]
    source = original.splitlines(keepends=True)
    result: list[str] = []
    cursor = 0
    for hunk in hunks:
        position = hunk.old_start - (hunk.old_count != 0)
        expected = hunk.side(" -")
        if position < cursor or position > len(source):
            raise ValueError(f"Vị trí hunk không hợp lệ tại dòng {hunk.old_start}")
        if source[position : position + hunk.old_count] != expected:
            raise ValueError(f"Lệch ngữ cảnh tại dòng {hunk.old_start}")
        result.extend(source[cursor:position])
        if len(result) != hunk.new_start - (hunk.new_count != 0):
            raise ValueError("Vị trí đích của hunk không khớp")
        result.extend(hunk.side(" +"))
        cursor = position + hunk.old_count
    return "".join(result + source[cursor:])
