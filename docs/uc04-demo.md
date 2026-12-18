# Demo UC-04: triển khai tính năng và tiếp tục task

## Chuẩn bị

Cài dependency dự án bằng `pip install -e ".[dev]"`. Chạy demo offline để dùng
fixture xác định và không cần API key:

```bash
python -m evals.run --uc uc04 --offline
```

Muốn chạy agent bằng model thật, cấu hình `LLM_PROVIDER`, API key và tên model
theo hướng dẫn trong README. Cần có Docker daemon hoạt động cùng image
`harness-test-runner:py312-pytest8.3.4` để chạy test trong môi trường không mạng. Sau đó chạy
`python -m evals.run --uc uc04`.

## Luồng demo

Runner thực hiện lần lượt năm case từ `evals/cases/uc04/cases.yaml`:

1. Tạo task mới, lập kế hoạch, triển khai từng bước, chạy regression và acceptance.
2. Kết thúc tiến trình sau bước 2. Tiến trình mới mở lại SQLite và workspace
   theo cùng `task_id`, rồi tiếp tục từ bước 3.
3. Lặp lại thao tác ở hai mốc để kiểm tra thứ tự bước và phát hiện patch lặp.
4. Dùng kết quả đọc file để tạo lịch sử vượt ngưỡng. Agent gọi LLM để giữ thông tin
   liên quan đến bước hiện tại. Grader kiểm tra trace compaction bằng LLM, lượng
   token giảm và bản tóm tắt đã lưu theo schema `ContextSummary`.
5. Lưu quy ước repo vào SQLite trước khi mở tiến trình làm task mới. Grader
   kiểm tra quy ước xuất hiện trong prompt và kết quả của test hành vi riêng.

`--offline` chạy FakeLLM và patch fixture theo từng bước để kiểm tra harness một
cách lặp lại được. Đây là demo luồng, không phải đánh giá chất lượng model. Chế độ
mặc định dùng model live và sandbox test runner.

## Xem kết quả

- Báo cáo JSON theo lượt và `latest.json`: `evals/reports/uc04/`.
- Trace đầy đủ theo từng lần chạy: `evals/reports/uc04/traces/`.
- Trace mẫu chạy thành công: `traces_sample/uc04/success.jsonl`.
- Trace mẫu ngắt và resume: `traces_sample/uc04/resume.jsonl`.

Trong trace, `eval.attempt` ghi PID, `feature.step.done` và `feature.checkpoint` ghi tiến độ từng
bước; `eval.controlled_stop` đánh dấu lần dừng; `feature.resume` ghi task được nạp
lại; `feature.tests` và `eval.acceptance` ghi kết quả kiểm thử. Báo cáo tóm tắt tỉ
lệ hoàn thành, các tính năng đạt acceptance, regression, compaction, repo memory
và số lần dừng có kiểm soát.

Hidden acceptance tests và test quy ước repo nằm ở `hidden_tests/` và
`memory_tests/` bên ngoài repo đưa cho agent. Runner chỉ chép chúng vào workspace
tạm sau khi workflow kết thúc thành công.

Để kiểm tra regression của toàn bộ dự án ngoài các test smoke trong từng fixture,
chạy `python -m pytest tests` riêng.
