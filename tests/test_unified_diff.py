from __future__ import annotations

import pytest

from harness.safety.unified_diff import apply_hunks, parse_unified_diff


@pytest.mark.parametrize(
    "hunk_header,body,message",
    [
        ("@@ -1,99 +1,99 @@\n", "-old\n+new\n", "Số dòng hunk không khớp header"),
        (
            "@@ -1 +1 @@\n",
            "-old\n+new\n+extra\n",
            "Dòng ngoài unified diff hoặc hunk sai",
        ),
    ],
)
def test_parse_unified_diff_rejects_incorrect_hunk_counts(hunk_header, body, message):
    patch = f"--- a/sample.py\n+++ b/sample.py\n{hunk_header}{body}"

    with pytest.raises(ValueError, match=message):
        parse_unified_diff(patch)


def test_parse_unified_diff_rejects_unprefixed_prose():
    patch = (
        "--- a/sample.py\n"
        "+++ b/sample.py\n"
        "@@ -1,1 +1,1 @@\n"
        "-old\n"
        "+new\n"
        "unexpected prose\n"
    )

    with pytest.raises(ValueError, match="Dòng ngoài unified diff"):
        parse_unified_diff(patch)


def test_parse_unified_diff_keeps_exact_context_validation():
    parsed = parse_unified_diff(
        "--- a/sample.py\n"
        "+++ b/sample.py\n"
        "@@ -1,1 +1,1 @@\n"
        "-value = 0\n"
        "+value = 1\n"
    )

    with pytest.raises(ValueError, match="Lệch ngữ cảnh"):
        apply_hunks("value = 2\n", parsed[0].hunks)
