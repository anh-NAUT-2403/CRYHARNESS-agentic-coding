# Chạy case UC1 có lỗi chủ đích

Cài và cấu hình OpenAI hoặc OpenRouter theo README gốc. Lần đầu không cần clone repo bằng tay:

```bash
python -m harness.test_repo
python -m harness.live_triage --issue examples/uc1/schedule-tag-filter.json
```

Lệnh đầu tải bản Schedule đã ghim vào `test-repos/schedule/`, xác minh SHA và chèn
một lỗi lọc tag. Các lần sau dùng lại thư mục hiện có. Repo được Git bỏ qua và
có hooks/CI kiểm tra.

Lệnh thứ hai gọi model thật, in ticket/route/token và đường dẫn trace JSONL trong
`runs/live-uc1`. CLI đọc `LLM_PROVIDER` cùng cặp key/model tương ứng từ biến môi trường
(`OPENAI_API_KEY`/`OPENAI_MODEL` hoặc `OPENROUTER_API_KEY`/`OPENROUTER_MODEL`),
không tự nạp `.env`. Web tự đọc và ưu tiên hai giá trị trong `.env` ở thư mục gốc.
Có thể dùng `gpt-4.1-mini` qua OpenAI hoặc `openai/gpt-6-luna` qua OpenRouter;
model cần hỗ trợ tools và được tài khoản của bạn cấp quyền/số dư.

Mở chat bằng `python -m apps.web`, chọn **Mở thư mục** và mở
`test-repos/schedule/`, rồi dán nội dung issue trong file JSON.
Đáp án và diff lỗi nằm ở [docs/uc1-test-case.md](../../docs/uc1-test-case.md), bên
ngoài repo agent được đọc. UC1 dừng sau phân loại/bàn giao, không chạy UC3.

