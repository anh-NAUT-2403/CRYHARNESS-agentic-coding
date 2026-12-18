# IntRange với clamp=True kẹp sai giá trị khi biên mở

Mình khai báo option `--level` kiểu `click.IntRange(0, 5, min_open=True, max_open=True, clamp=True)`.
Theo tài liệu, giá trị ngoài khoảng phải được kẹp về giá trị hợp lệ gần nhất, tức `1` hoặc `4`.

Thực tế:
```
$ app --level -3   ->  level = -1
$ app --level 99   ->  level = 6
```
Giá trị sau khi kẹp còn nằm ngoài khoảng cho phép. Với biên đóng (`min_open=False`) thì không bị.
