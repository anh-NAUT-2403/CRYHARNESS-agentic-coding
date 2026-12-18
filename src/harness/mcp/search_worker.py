"""Tiến trình con chạy regex cho `search_code` của MCP (chỉ dùng thư viện chuẩn).

Server chính chọn sẵn danh sách file an toàn, gửi qua stdin dạng JSON; tiến trình này chỉ việc so
khớp. Nếu regex gây ReDoS, server giết tiến trình con khi hết giờ và vẫn phục vụ bình thường.
"""

import json
import re
import sys


def main() -> int:
    request = json.loads(sys.stdin.buffer.read().decode("utf-8"))
    pattern = re.escape(request["pattern"]) if request["literal"] else request["pattern"]
    try:
        rx = re.compile(pattern, re.IGNORECASE if request["ignore_case"] else 0)
    except re.error as exc:
        sys.stderr.buffer.write(f"biểu thức chính quy không hợp lệ: {exc}".encode())
        return 2
    want, max_line = request["want"], request["max_line"]
    matches = []
    for rel, path in request["files"]:
        try:
            with open(path, "rb") as fh:
                raw = fh.read()
        except OSError:
            continue
        if b"\x00" in raw[:8192]:
            continue  # file nhị phân
        for lineno, line in enumerate(raw.decode("utf-8", "replace").splitlines(), start=1):
            if rx.search(line):
                matches.append([rel, lineno, line.strip()[:max_line]])
                if len(matches) >= want:
                    break
        if len(matches) >= want:
            break
    sys.stdout.write(json.dumps(matches))
    return 0


if __name__ == "__main__":
    sys.exit(main())
