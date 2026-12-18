# evals/cases

Eval case theo UC và case tấn công (security/). Chạy toàn bộ suite UC-04 bằng
`python -m evals.run --uc uc04`; thêm `--offline` để chạy fixture xác định mà
không gọi model API. Mặc định runner dùng chế độ live.

## UC-04 và hidden acceptance tests

Danh sách năm case nằm tại `evals/cases/uc04/cases.yaml`. Mỗi case tham chiếu một
fixture trong `evals/issues/features/feature-01/`, `feature-02/` hoặc `feature-03/`.
Thư mục `repo/` là toàn bộ mã nguồn agent có thể đọc và sửa. Bộ test chấp nhận
`hidden_tests/`, test quy ước `memory_tests/` và patch mẫu `offline_steps.yaml`
nằm cạnh `repo/`, ngoài workspace và prompt của agent.

Sau khi workflow hoàn tất thành công, runner mới chép test ẩn vào workspace tạm,
chạy chúng để chấm và ghi kết quả vào báo cáo. Không đặt hidden test trong `repo/`,
không thêm nó vào test target thông thường và không đưa nội dung test vào issue.
Lệnh chạy ghi JSON dưới `evals/reports/uc04/` và trace các lần chạy dưới
`evals/reports/uc04/traces/`.

