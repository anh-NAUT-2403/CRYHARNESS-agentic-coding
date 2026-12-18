# Route <id:int> trả 404 với số âm

API của mình có route `@app.get('/offset/<n:int>')`. Gọi `/offset/-5` trả về 404 Not Found,
còn `/offset/5` thì chạy. Tài liệu Bottle ghi filter `int` nhận cả số âm.
