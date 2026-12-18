# Header Range trả thiếu 1 byte

Trình phát video phía client gửi `Range: bytes=0-99` để lấy 100 byte đầu file qua `static_file()`.
Server trả `Content-Length: 99` và `Content-Range: bytes 0-98/1000`. Video bị giật vì mỗi đoạn thiếu một byte.
Theo RFC 7233, byte cuối trong Range là inclusive.
