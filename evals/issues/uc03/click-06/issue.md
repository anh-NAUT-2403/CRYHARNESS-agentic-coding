# Choice(case_sensitive=False) vẫn phân biệt hoa thường

Option `--env` khai báo `type=click.Choice(["dev", "prod"], case_sensitive=False)`.

```
$ app --env PROD
Error: Invalid value for '--env': 'PROD' is not one of 'dev', 'prod'.
```
Rõ ràng đã tắt phân biệt hoa thường. Gõ `prod` thì chạy được.
