# Argument đứng sau nargs=-1 nhận giá trị bị đảo ngược

Lệnh copy của mình: `cp SRC... DST1 DST2`, khai báo:

```python
@click.argument("src", nargs=-1)
@click.argument("dst", nargs=2)
```
Chạy `app cp a b c x y` thì `dst == ("y", "x")` thay vì `("x", "y")`.
Với `nargs=1` ở cuối thì đúng.
