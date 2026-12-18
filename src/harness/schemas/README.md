# harness/schemas

Kiểu dữ liệu dùng chung (tầng thấp nhất, ai cũng được import).

- `issue.py`: `IssueInput`, `TicketDraft` (phần LLM điền), `IssueTicket` (đầu ra UC-01),
  `derive_route` (route do code quyết định).
- `tooling.py`: `ToolSpec` và `json_schema_for` (JSON Schema đã inline `$ref`).

