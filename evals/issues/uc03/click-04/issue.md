# Trang --help hiển thị tên option sai thứ tự và sai dấu phân cách

Từ bản mới, trang `--help` hiển thị option khác hẳn trước:

```python
@click.command()
@click.option("-v", "--verbose/--quiet", default=False)
def cli(verbose): ...
```
Mong đợi:
```
  -v, --verbose / --quiet
```
Thực tế:
```
  --verbose, -v, --quiet
```
Tên dài đứng trước tên ngắn, và không còn phân biệt được đâu là cờ bật, đâu là cờ tắt.
