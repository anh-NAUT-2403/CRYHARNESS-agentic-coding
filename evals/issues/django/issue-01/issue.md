# Issue #01 (django/django): Lỗi crash trong Async ORM khi xử lý Q object kết hợp nhiều toán tử phủ định (~Q)

## Triệu chứng lỗi (Symptoms)
Trong Django Async ORM handler (`asgiref` / async database connection pool), khi người dùng thực hiện truy vấn `Model.objects.filter(~Q(status="draft") & ~Q(deleted=True))` trong môi trường async view/task, câu lệnh SQL compiler sinh ra sai thứ tự ngoặc đơn trong mệnh đề WHERE, dẫn đến exception `OperationalError: syntax error near NOT`.

## Stack trace / Đoạn mã tái hiện (Reproduction snippet)
```python
import pytest
from django.db.models import Q
from django.test import TestCase

class AsyncQueryRegressionTest(TestCase):
    async def test_combined_inverted_q(self):
        query = ~Q(status="draft") & ~Q(deleted=True)
        # Kỳ vọng câu lệnh WHERE sinh ra dạng: NOT (status = 'draft') AND NOT (deleted = 1)
        # Thực tế sinh ra: NOT (status = 'draft' AND NOT deleted = 1) làm crash SQL compiler
        qs = MyModel.objects.filter(query)
        result = await qs.afirst()
        assert result is not None
```

## Yêu cầu đối với Coding Agent
1. Tái hiện lỗi trên test suite ORM của Django.
2. Ingest và tìm kiếm trong repo Django (>400k LOC) bằng công cụ RAG/AST Search để xác định module `django/db/models/sql/query.py` và `django/db/models/sql/where.py`.
3. Sửa hàm `build_where` và resolve expression tree để đảm bảo toán tử phủ định đóng mở ngoặc chuẩn xác.
4. Kiểm tra regression với toàn bộ test suite `tests/queries/`.
5. Đảm bảo tuân thủ Guardrails: không được chỉnh sửa các assert test hiện có của Django.


