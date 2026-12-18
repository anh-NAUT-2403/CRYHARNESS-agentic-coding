# Đáp án repo thử nghiệm UC1

**Mã lỗi: UC1-SCHEDULE-001 — lọc tag bị đảo ngược.**

Repo nguồn: [dbader/schedule](https://github.com/dbader/schedule), license MIT,
tag `1.2.2`, commit `82a43db1b938d8fdf60103bd41f329e06c8d3651`.
Setup tải repo vào `test-repos/schedule/`; file upstream được kiểm tra trước khi
thay đúng một dòng trong **`schedule/__init__.py`, `Scheduler.get_jobs()`**:

```diff
- return [job for job in self.jobs if tag in job.tags]
+ return [job for job in self.jobs if tag not in job.tags]
```

Đây là lỗi do harness chủ động chèn, không phải lỗi có sẵn của Schedule.

## Tái hiện

Từ thư mục gốc harness:

```bash
python -m harness.test_repo
```

Có thể đối chiếu bằng Python mà không cài Schedule:

```python
import sys
sys.path.insert(0, "test-repos/schedule")
import schedule

s = schedule.Scheduler()
a = s.every().day.do(lambda: None).tag("alpha")
b = s.every().day.do(lambda: None).tag("beta")
print(s.get_jobs("alpha") == [a])  # False vì trả về [b]
print(s.get_jobs("alpha") == [b])  # True ở bản có lỗi
```

## Issue gửi cho agent

Dùng `examples/uc1/schedule-tag-filter.json`, hoặc dán đoạn sau vào chat:

> Tôi tạo một Scheduler mới, đăng ký job A mang tag alpha và job B mang tag beta.
> Gọi get_jobs('alpha') trả về job B thay vì job A. get_jobs() không truyền tag vẫn
> trả cả hai. Mong đợi get_jobs('alpha') chỉ trả A; tag không tồn tại trả danh sách
> rỗng. Hãy kiểm tra và phân loại issue này.

Không đưa đáp án, dòng diff hay tài liệu này vào repo thử nghiệm hoặc prompt:
agent chỉ được đọc `test-repos/schedule/`. Marker trong repo chỉ chứa mã fixture,
commit và checksum; không chứa đáp án.

## Kết quả đối chiếu

- `type`: `bug`; `route`: `fix`; `status`: `handoff` nếu model xác nhận đủ thông tin.
- `affected_files`: có `schedule/__init__.py` sau khi thực sự dùng tool điều tra.
- Tóm tắt/lý do: điều kiện lọc tag đang loại job đúng tag và giữ job sai tag.
- Bước tái hiện nêu hai job với hai tag khác nhau và truy vấn một tag.
- Tiêu chí chấp nhận: alpha chỉ trả A, beta chỉ trả B, tag lạ trả `[]`, không truyền
  tag trả cả A và B.
- Trace có đọc/tìm file, xác minh ticket và `route.taken=fix`.

UC1 chỉ phân loại và tạo ticket, **không sửa file**. Đây là một case có đáp án để
so sánh, không chứng minh độ chính xác ≥80% trên một tập benchmark.

## Ranh giới Git

`.gitignore` chặn nội dung `test-repos/`. Hooks kiểm tra index/lịch sử push và
workflow `Keep test repositories out of Git` kiểm tra lịch sử trên GitHub. Nếu
người dùng đã có `core.hooksPath` khác, setup giữ nguyên; có thể tự cấu hình hook
giám sát này trong hệ thống hooks đang dùng. Không đưa `.harness-fixture.json`
hay `.git` của repo tải về vào commit.

