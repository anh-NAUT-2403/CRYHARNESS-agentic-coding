# Cookie ký bằng secret bị giả mạo được (lỗ hổng bảo mật)

**Báo cáo bảo mật.** Ứng dụng dùng `response.set_cookie("account", user, secret=SECRET)`
và `request.get_cookie("account", secret=SECRET)` để chống sửa cookie.

Một người dùng đã đăng nhập vào tài khoản khác bằng cách sửa cookie và **cắt ngắn chữ ký**:
khi phần chữ ký trong cookie để trống hoặc chỉ giữ vài ký tự đầu thì server vẫn chấp nhận.
Toàn bộ test hiện có đều pass.
