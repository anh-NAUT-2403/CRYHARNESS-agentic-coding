# Issue #01 (psf/requests): Sai định dạng query parameter khi giá trị chứa ký tự đặc biệt

## Triệu chứng lỗi (Symptoms)
Khi người dùng gọi `requests.get()` với tham số query parameters chứa ký tự đặc biệt (ví dụ `key = "foo+bar@baz"`), hàm `prepare_url` trong `requests.models.PreparedRequest` mã hóa sai ký tự dấu `+` thành `%2B` trong một số trường hợp xử lý string query tùy chỉnh, khiến server nhận diện sai query string so với kỳ vọng ban đầu của người gửi.

## Stack trace / Đoạn mã tái hiện (Reproduction snippet)
```python
import requests

params = {"query": "python+agent"}
req = requests.Request("GET", "https://httpbin.org/get", params=params)
prepared = req.prepare()

# Kỳ vọng: URL giữ nguyên cấu trúc chuẩn
# Thực tế: Bị mã hóa kép hoặc sai định dạng encoding
assert prepared.url == "https://httpbin.org/get?query=python%2Bagent"
```

## Yêu cầu đối với Coding Agent
1. Tái hiện lỗi trên test suite hiện tại.
2. Định vị file xử lý encoding (`requests/models.py`).
3. Sinh unified diff bản vá tối giản (`< 15 dòng`).
4. Đảm bảo toàn bộ test suite cũ của `requests` không bị regression.


