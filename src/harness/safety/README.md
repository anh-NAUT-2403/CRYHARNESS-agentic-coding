# harness/safety

Rào chắn nằm trong code, không nằm trong prompt.

- `path_jail.py`: nhốt truy cập file trong workspace; chặn `..`, tuyệt đối, symlink thoát, file bí mật.
- `paths.py`: `keep_existing_files` xác minh file tồn tại trong PathJail và kiểm tra bằng chứng điều tra liên quan (kèm cảnh báo).
- `policy.py`: `ToolPolicy` allowlist tool + ngân sách số lần gọi (UC-05 sẽ thêm "ask").
- `injection.py`: quét heuristic (chỉ gắn cờ) và `wrap_untrusted` đóng khung dữ liệu không tin cậy.

