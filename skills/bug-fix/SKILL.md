---
name: bug-fix
description: Tái hiện và sửa lỗi Python trong workspace cô lập của UC3.
---

# Sửa lỗi Python

## Khi nào dùng
Dùng cho issue loại `bug` đã định tuyến `fix` trên repository Python có `pytest`.

## Đầu vào và đầu ra
- **Đầu vào:** mô tả issue/ticket, kết quả baseline (nếu có), `observed_code` và lịch sử vòng trước trong workspace cô lập.
- **Đầu ra:** kết quả có cấu trúc nộp qua công cụ của bước đang làm (`review_baseline`, `submit_reproduce`, `submit_diagnose`, `submit_patch`), giữ nguyên tên tệp, tên hàm và test ID; diễn giải ngắn gọn bằng tiếng Việt.

## Các bước
1. **Tái hiện (`reproduce`):** Nếu test đỏ trong baseline đã chứng minh đúng lỗi, nộp qua `review_baseline` và nêu assertion khớp triệu chứng; nếu thiếu, ghi rõ `uncovered_behaviors`. Thử test có sẵn hoặc test đã lưu trước khi viết thêm; chạy đúng pytest node ID. Nếu cần viết test, tạo một tệp `test_*.py` mới với mã Python hợp lệ, chạy để xác nhận test fail rồi nộp `submit_reproduce`. Nếu runner hỏng, nộp `blocked` kèm lý do.
2. **Chẩn đoán (`diagnose`):** Xem `observed_code` và `rag_hints` (nếu có) trước rồi chỉ đọc thêm đoạn còn thiếu. Khi có tool `rag_search`, hãy chủ động chuyển triệu chứng người dùng thành thuật ngữ kỹ thuật, tách câu hỏi nhỏ theo từng luồng và lần theo chuỗi lời gọi hàm trước khi kết luận. Nộp nguyên nhân gốc, vị trí (`file`, `line`) đã kiểm tra và các bước sửa tối thiểu qua `submit_diagnose`.
3. **Sửa lỗi (`patch`):** Dùng `apply_patch` với `path`, đoạn `old` khớp duy nhất và `new` thay thế (không ghi đè cả tệp). Tạo tệp mới bằng `path` và `content`. Báo đúng các tệp thực sự thay đổi trong `submit_patch`; harness sẽ chạy toàn bộ suite để xác minh.

## Ràng buộc
- Khi issue có lịch sử chat, yêu cầu hiện tại xác định phạm vi. Dùng tin nhắn cũ về cùng lỗi để bổ sung dữ kiện. Chỉ tái hiện các triệu chứng và hành vi mong đợi người dùng nêu.
- Chỉ dùng công cụ được cấp trong workspace; không truy cập mạng, không chạy shell tùy ý, không đọc `.env` hay tệp bí mật.
- Không sửa hoặc xóa assertion của test có sẵn hay cấu hình `pytest`.
- Giữ diff gọn; giải trình trong `explanation` nếu vượt 3 tệp hoặc 100 dòng.

## Ví dụ
- Sửa mã: `apply_patch(path="src/pkg/calc.py", old="return a - b", new="return a + b")`
- Chạy test mục tiêu: `run_tests(target="tests/test_calc.py::test_add")`

## Kiểm tra cuối
- [ ] Mọi tệp, dòng và test ID đều khớp bằng chứng thực tế trong workspace.
- [ ] Test mục tiêu fail trước khi sửa, pass sau khi sửa và không gây regression.
- [ ] Không sửa test có sẵn, không lộ bí mật trong diff hay báo cáo.
