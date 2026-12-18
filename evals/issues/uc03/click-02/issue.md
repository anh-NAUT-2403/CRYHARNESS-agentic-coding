# Kiểu BOOL không nhận giá trị 'on'

Tool của mình đọc cờ từ biến môi trường, ví dụ `FEATURE_X=on`. Option khai báo `type=bool`.

```
$ FEATURE_X=on app
Error: Invalid value for '--feature-x': 'on' is not a valid boolean.
```
Trong khi `FEATURE_X=off` vẫn chạy bình thường, và tài liệu của click liệt kê `on/off` là giá trị hợp lệ.
