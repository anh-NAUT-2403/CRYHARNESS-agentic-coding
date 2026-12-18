# Repo thử nghiệm

`python -m apps.web` hoặc `python -m harness.test_repo` tự tải Schedule vào
`schedule/`, xác minh commit đã ghim rồi chèn một lỗi lọc tag. Chi tiết và đáp án
ở [docs/uc1-test-case.md](../docs/uc1-test-case.md), bên ngoài repo mà agent đọc.

Toàn bộ nội dung tải về trong thư mục này được `.gitignore` bỏ qua, chỉ README
này được theo dõi. Setup bật `.githooks` khi không ghi đè hooks có sẵn của bạn.
Pre-commit kiểm tra index, pre-push kiểm tra cả lịch sử commit được đẩy; CI kiểm
tra cả lịch sử. Kể cả thêm bằng `git add -f`, các bước kiểm tra vẫn báo lỗi.
Hooks có thể bị người dùng chủ động bỏ qua; CI là lớp kiểm tra bổ sung trước khi
merge. Có thể bắt buộc check này qua branch protection của GitHub.

Setup không tự sửa lại fixture đã bị chỉnh. Nếu muốn thử lại từ đầu, hãy giữ bản
sửa của bạn ở nơi khác, đổi tên thư mục `schedule/`, rồi chạy setup lần nữa.

