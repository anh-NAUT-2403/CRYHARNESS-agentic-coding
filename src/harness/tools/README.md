# harness/tools

Công cụ agent gọi được. Mỗi tool khai báo `name`, `description`, `scope` (read/write/exec) và
`input_model` (Pydantic). Tool trả `ToolResult`, không ném exception cho lỗi thường gặp.

- `fs.py`: `list_dir`, `read_file` (có số dòng, phân trang, giới hạn kích thước).
- `search.py`: `search_code` (ripgrep nếu có, fallback Python; lọc file bí mật ở cả hai đường).
- `registry.py`: `ToolRegistry` lọc theo scope; tool ngoài scope không tồn tại với agent.
- `read_only_registry(jail)`: bộ tool của Triager.

