# Subcommand lồng nhau bị treo khi tìm ctx.obj

CLI của mình có 3 cấp: `app db migrate`. Ở lệnh `migrate` mình gọi `ctx.find_object(Config)`
(hoặc dùng `@click.make_pass_decorator(Config)`). Khi nhóm gốc chưa gán `ctx.obj`, lệnh treo mãi,
CPU 100%, không báo lỗi gì. Mong đợi: trả về `None` hoặc báo lỗi rõ ràng.

Chạy pytest cũng có vài test treo không bao giờ xong.
