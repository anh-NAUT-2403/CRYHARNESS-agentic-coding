---
name: unit-test-generation
description: Sinh và kiểm chứng unit test Python trong sandbox cô lập cho mã nguồn mục tiêu.
---

# Sinh Unit Test (Unit Test Generation)

## Đầu vào
- Đường dẫn tệp hoặc module mã nguồn cần bổ sung unit test (trong workspace hợp lệ).
- Mô tả hành vi kỳ vọng, yêu cầu nghiệp vụ hoặc danh sách edge case cần phủ.
- Cấu trúc test hiện có (`tests/`, `pyproject.toml`) và danh sách lệnh kiểm thử được phép chạy.

## Đầu ra
- Tệp unit test mới hoặc cập nhật trong `tests/` bám sát quy ước đặt tên và cấu trúc của repository.
- Báo cáo ngắn gọn bằng tiếng Việt gồm: danh sách tệp test đã tạo/sửa, các kịch bản đã phủ (happy path, edge case, error path), và kết quả chạy test thực tế (số test pass/fail/skip).

## Các bước
1. **Khảo sát mã nguồn và test hiện có:** Đọc tệp mã nguồn mục tiêu, schema/kiểu dữ liệu liên quan và các tệp test lân cận để giữ đúng convention (fixture, helper, fake/mock).
2. **Thiết kế ma trận kiểm thử:** Liệt kê rõ các nhóm ca kiểm thử:
   - Trường hợp chuẩn (happy path).
   - Biên và đầu vào rỗng/không hợp lệ (boundary & negative cases).
   - Trường hợp lỗi, hồi phục trạng thái hoặc bảo mật (nếu liên quan).
3. **Viết unit test xác định (deterministic):** Dùng `FakeLLM`/fixture cục bộ; không phụ thuộc mạng, đồng hồ thực không kiểm soát hoặc tài nguyên ngoài workspace.
4. **Chạy kiểm thử trong sandbox:** Thực thi test mục tiêu và regression suite liên quan trong sandbox tắt mạng, có timeout rõ ràng.
5. **Rà soát và tinh gọn:** Sửa lỗi lint (`ruff`), đảm bảo không rò rỉ dữ liệu nhạy cảm vào assertion/log/trace.

## Ràng buộc
- Mọi thao tác đọc/ghi phải nằm trong workspace; tuyệt đối không đọc `.env`, `~/.ssh` hoặc ghi đè secret.
- Chạy test trong sandbox **tắt mạng** và **có giới hạn thời gian (timeout)**.
- Lọc toàn bộ secret khỏi log, trace và dữ liệu fixture trước khi lưu.
- Nếu có hidden tests để chấm điểm, **giữ hidden tests ngoài workspace của agent** cho tới bước chấm độc lập.
- Không sửa mã sản phẩm ngoài phạm vi yêu cầu chỉ để ép test xanh; nếu phát hiện bug thật trong mã nguồn, ghi rõ bằng chứng.

## Ví dụ
```python
def test_normalize_email_strips_whitespace_and_lowercases() -> None:
    assert normalize_email("  Alice@Example.COM ") == "alice@example.com"


def test_normalize_email_rejects_missing_at_sign() -> None:
    with pytest.raises(ValueError, match="invalid email"):
        normalize_email("not-an-email")
```

## Kiểm tra cuối
- [ ] Tất cả test mới chạy đạt (`pytest` exit 0) và không làm hỏng regression test hiện có.
- [ ] `ruff check` không có lỗi trên các tệp test vừa tạo/sửa.
- [ ] Test chạy offline 100%, không cần API key hay kết nối mạng.
- [ ] Không có secret/token/credential trong tệp test, fixture hoặc trace.
