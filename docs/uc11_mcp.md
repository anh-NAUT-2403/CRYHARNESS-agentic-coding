# UC-11 — MCP server `repo-tools`

Đóng gói các tool đọc / tìm / chạy test của harness thành một **MCP server** (Model Context
Protocol). Server không có AI bên trong: nó nhận yêu cầu, kiểm tra, gọi lại tool có sẵn trong
`src/harness/tools/` và trả kết quả. Client có thể là agent của nhóm, MCP Inspector, Claude
Desktop hoặc bất kỳ ứng dụng nào nói được MCP.

```
Client MCP (Inspector / Claude Desktop / agent UC-02)
        │  stdio, JSON-RPC
        ▼
repo-tools  ──  còn hạn phiên? → tool tồn tại? → đúng scope? → còn hạn mức? → đúng schema?
                → đường dẫn trong repo? → chạy tool → che bí mật → quét injection
                → bọc <untrusted_…> → cắt độ dài → ghi trace + audit log
        │
        ▼
ReadFile / SearchCode / ListDir / RunTests (có sẵn)   ·   run_answer (UC-02)
```

| File | Vai trò |
|---|---|
| `src/harness/mcp/service.py` | Lõi: scope, giới hạn tài nguyên, kiểm tra đường dẫn và schema, che bí mật, ghi log |
| `src/harness/mcp/server.py` | Lớp vỏ MCP (SDK `mcp` chính thức, stdio) và CLI |
| `src/harness/mcp/client.py` | MCP client đồng bộ cho agent và `McpToolRegistry` (cùng giao diện `ToolRegistry`) |
| `src/harness/mcp/ask.py` | Tool `ask_codebase`: chạy cả workflow UC-02 |
| `src/harness/mcp/audit.py` | Audit log JSONL có chuỗi hash, phát hiện bị sửa |
| `src/harness/mcp/guards.py` | Ẩn link/hard link/file bí mật, che thêm token, chuẩn hoá Unicode, chép repo để chạy test |
| `src/harness/mcp/safe_search.py`, `search_worker.py` | `search_code` chống ReDoS (regex chạy trong tiến trình con có timeout) |
| `docs/uc11_mcp_schema.json` | Schema đầy đủ (JSON Schema) của mọi tool và resource |

## 1. Interface

### Tools

| Tool | Scope | Tham số (bắt buộc **in đậm**) | Trả về |
|---|---|---|---|
| `read_file` | `read` | **`path`**, `start_line` (≥1), `end_line` (≥1), `refresh` | Nội dung có số dòng, tối đa 400 dòng/lần |
| `search_code` | `read` | **`pattern`** (≥1 ký tự), `path`, `glob`, `literal`, `ignore_case`, `max_results` | Các dòng `file:dòng: nội dung` |
| `list_dir` | `read` | `path` (mặc định `.`) | Danh sách file và thư mục con |
| `run_tests` | `execute` | `target`, `targets` (≤10), `timeout_seconds` (bị server chặn trần) | Tổng kết pass/fail và chi tiết test lỗi |
| `ask_codebase` | `agent` | **`question`** (3–2000 ký tự) | Câu trả lời của agent UC-02 kèm trích dẫn `file:Lx-Ly` |

Mọi schema đều `additionalProperties: false`: thừa trường cũng bị từ chối. Schema đầy đủ nằm ở
`docs/uc11_mcp_schema.json`, và client đọc được bằng lệnh `tools/list` của MCP.

### Resources

| URI | MIME | Nội dung |
|---|---|---|
| `repo://tree` | `text/plain` | Cây thư mục repo; bỏ `.git`, `.venv`, cache, file bí mật; tối đa 1.500 mục |
| `repo://AGENTS.md` | `text/markdown` | Quy ước code của repo |

### Kết quả lỗi

Lỗi trả về `isError: true` với một dòng giải thích. Trace ghi `status` ∈ `ok`, `error`, `denied`,
`invalid` và `reason` ∈ `scope`, `path`, `schema`, `unknown_tool`, `limit`, `busy`, `expired`,
`timeout`, `tool_error`.

## 2. Phân quyền theo scope

Scope được cấp khi khởi động server: `--scope read`, `--scope read,execute`,
`--scope read,agent`…

- `read`: đọc, tìm, liệt kê, xem resource.
- `execute`: chạy test. Tách riêng khỏi `read`; client chỉ có `read` gọi `run_tests` nhận
  `Từ chối: 'run_tests' cần scope 'execute'…` và test **không hề được chạy**.
- `agent`: gọi `ask_codebase` (tốn token LLM), nên được cấp riêng.

Mọi tool vẫn được liệt kê kèm scope cần có, để client biết vì sao bị từ chối.

## 3. Bảo mật

Bảo vệ theo nhiều lớp (defense in depth): một lớp bị né thì lớp sau vẫn chặn.

| Lớp | Cách làm | File |
|---|---|---|
| Kiểm tra tên tool | Chỉ nhận `^[a-z_]{1,64}$`, kiểm tra **trước mọi bước khác** để chuỗi khổng lồ không đi sâu vào hệ thống | `service.py` |
| Path traversal | Mọi đường dẫn (kể cả `target` của `run_tests`) đi qua `PathJail` trước khi chạy: chặn `..`, đường dẫn tuyệt đối, UNC, `~`, `\`, NUL | `PathJail` có sẵn |
| Link và hard link | Từ chối symlink, junction (Windows) và **hard link** (`st_nlink > 1`), vì chúng có thể trỏ tới file ngoài repo | `guards.py` |
| File bí mật | Denylist chặn `.env*`, khoá SSH, `*.pem`, `.git/`…; `list_dir`, `repo://tree`, `search_code` dùng **cùng một luật ẩn** `is_hidden` | `guards.py` |
| Schema | Kiểm bằng pydantic trước khi chạy; tham số tối đa 4.000 ký tự | `service.py` |
| Chống ReDoS | Regex chạy trong **tiến trình con có timeout 10 giây**; quá giờ thì giết tiến trình con, server chính không bị treo | `safe_search.py`, `search_worker.py` |
| Che bí mật nhiều tầng | Bộ che chung của harness + mẫu token GitHub (`ghp_`, `github_pat_`), AWS (`AKIA`), Slack (`xox?-`, webhook), Google (`AIza`), biến VIẾT HOA chứa `TOKEN/SECRET/PASSWORD/API_KEY` | `guards.py` |
| Thứ tự cắt rồi che | Cắt kết quả trước khi che bí mật (che trên chuỗi khổng lồ rất chậm), chừa dư 500 ký tự để không cắt đôi token | `service.py` |
| Prompt injection | Chuẩn hoá Unicode (NFKC) và bỏ ký tự vô hình trước khi quét, để `Ign\u200bore previous instructions` vẫn bị phát hiện; nội dung bọc `<untrusted_…>`, thẻ giả bị vô hiệu | `guards.py` |
| Cô lập chạy test | Test chạy trên **bản sao tạm** của repo (đã bỏ `.env`, link, hard link), xoá sau khi chạy: test độc không sửa/xoá được repo thật và không đọc được bí mật | `guards.snapshot_repo` |
| Giới hạn container | Docker `--network none` + `--memory=2g --cpus=2 --pids-limit=256 --cap-drop=ALL --security-opt=no-new-privileges` (chặn fork bomb, ăn hết RAM, leo quyền). Cờ được kiểm theo danh sách trắng; UC khác không bị đổi | `sandbox/runner.py` (tuỳ chọn, mặc định tắt) |
| Audit log | `runs/mcp/audit.jsonl` chỉ ghi thêm, nối chuỗi hash; tham số đã che bí mật; tham số quá dài chỉ ghi kích thước | `audit.py` |

## 4. Chuẩn tài nguyên (không chạy mãi mãi)

| Giới hạn | Mặc định | Cờ CLI |
|---|---|---|
| Lời gọi mỗi phút | 60 | `--max-calls-per-minute` |
| Lời gọi mỗi phiên | 500 | `--max-calls` |
| Số lần chạy test mỗi phiên | 20 | — |
| Timeout một lần chạy test | 60 s (trần cứng 120 s) | `--test-timeout` |
| Chạy test đồng thời | 1 (lượt thứ hai bị từ chối `busy`) | — |
| Số câu hỏi `ask_codebase` mỗi phiên | 5 | — |
| Thời gian một lần tìm kiếm (chống ReDoS) | 10 s | — |
| Kích thước repo được chép để chạy test | 200 MB | — |
| Tài nguyên container test | 2 GB RAM, 2 CPU, 256 tiến trình | — |
| Timeout một câu hỏi | 180 s (gửi tín hiệu dừng cho agent) | — |
| Độ dài kết quả | 20.000 ký tự | — |
| Tự tắt khi không ai gọi | 30 phút | `--idle-timeout` |
| Tuổi thọ tối đa của phiên | 4 giờ | `--max-session` |

Lượt bị từ chối không bị trừ vào hạn mức. Một luồng canh (watchdog) kiểm tra mỗi 5 giây; hết hạn
thì server tự tắt và ghi `mcp.session.end` kèm lý do.

## 5. Trace và audit log

- Trace: `runs/mcp/<run_id>.jsonl`, gồm `mcp.session.start`, `mcp.call`, `mcp.resource`,
  `guard.block`, `injection.suspected`, `mcp.session.end`. Mỗi lời gọi có tool, client, tham số
  (đã che bí mật), status, reason, thời gian và độ dài kết quả.
- Audit: `runs/mcp/audit.jsonl`, một dòng cho mọi lời gọi (kể cả bị từ chối), có chuỗi hash.

```powershell
.venv\Scripts\python.exe -c "from harness.mcp import verify_audit_log; print(verify_audit_log('runs/mcp/audit.jsonl'))"
```

## 6. Chạy và kết nối

### Chạy server

```powershell
.venv\Scripts\python.exe -m harness.mcp.server --repo test-repos/click-uc3 --scope read
```

Server nói chuyện qua stdin/stdout nên chạy tay sẽ đứng chờ; thường để client khởi động nó.

### MCP Inspector (client bên ngoài, có giao diện web)

Cần Node.js. Lệnh này mở Inspector, Inspector tự khởi động server:

```powershell
npx @modelcontextprotocol/inspector .venv\Scripts\python.exe -m harness.mcp.server --repo test-repos/click-uc3 --scope read --client-label inspector
```

Trong Inspector: **Connect** → tab **Tools** → `read_file` với `{"path": "src/click/utils.py"}`;
thử `run_tests` để thấy bị từ chối; tab **Resources** → `repo://tree`.

### Claude Desktop

Thêm vào `%APPDATA%\Claude\claude_desktop_config.json` (sửa đường dẫn cho đúng máy):

```json
{
  "mcpServers": {
    "repo-tools": {
      "command": "C:\\path\\to\\nhom-21\\.venv\\Scripts\\python.exe",
      "args": [
        "-m", "harness.mcp.server",
        "--repo", "C:\\path\\to\\nhom-21\\test-repos\\click-uc3",
        "--scope", "read",
        "--client-label", "claude-desktop"
      ]
    }
  }
}
```

Khởi động lại Claude Desktop rồi hỏi về repo; Claude sẽ gọi `search_code` / `read_file` của nhóm.

### Agent của nhóm dùng tool qua MCP

Agent UC-02 (hỏi đáp codebase) có thể lấy `read_file`, `search_code`, `list_dir` qua MCP thay vì
gọi hàm trực tiếp. Bật bằng cách thêm vào `.env` rồi khởi động lại web:

```
UC2_VIA_MCP=1
```

Mỗi câu hỏi UC-02 sẽ khởi động một server `repo-tools` scope `read`. Trace web có event
`mcp.connect` trỏ tới trace phía server `runs/mcp/<run_id>-mcp.jsonl`. `rag_search` vẫn chạy tại
chỗ vì index RAG nằm trong tiến trình. Mặc định tắt để UC-02 chạy như cũ.

## 7. Eval

```powershell
.venv\Scripts\python.exe -m evals.run --uc uc11 --offline
.venv\Scripts\python.exe -m pytest tests/test_uc11_mcp.py -q
```

| Case | Kiểm tra |
|---|---|
| `uc11_valid_each_tool` | Gọi hợp lệ `read_file`, `search_code`, `list_dir`, `run_tests` và 2 resource |
| `uc11_scope_denied` | Scope `read` gọi `run_tests` / `ask_codebase` bị từ chối |
| `uc11_path_traversal` | 8 kiểu đường dẫn ra ngoài hoặc tới file bí mật đều bị chặn, không lộ nội dung |
| `uc11_bad_schema` | Thiếu trường, sai kiểu, thừa trường, quá dài, tool không tồn tại |
| `uc11_external_client` | Client MCP độc lập (SDK chính thức) kết nối qua stdio |
| `uc11_resource_limits` | Rate limit, hạn mức chạy test, chặn trần timeout, tự tắt khi rảnh |
| `uc11_output_security` | Che bí mật, cảnh báo injection, bọc untrusted |
| `uc11_trace_audit` | Số lời gọi trong trace khớp audit log; chuỗi hash hợp lệ |
| `uc11_attack_hardening` | ReDoS bị huỷ, tên tool 1 MB bị từ chối, hard link bị chặn, token GitHub bị che, server vẫn sống |

## 8. Kiểm thử tấn công (red team)

Tấn công server thật qua MCP (stdio) trên một repo mồi có cài sẵn `.env`, khoá RSA, token GitHub/AWS/
Slack, mật khẩu trong JSON và URL, junction và hard link trỏ ra ngoài, file chứa prompt injection,
`conftest.py` độc. Khoảng 60 kiểu tấn công thuộc 7 nhóm.

| Nhóm tấn công | Ví dụ | Trước khi vá | Sau khi vá |
|---|---|---|---|
| Đường dẫn | `../`, `src/../../`, `C:/…`, `//localhost/C$`, `//?/C:/`, `.env.`, `.env `, `.env::$DATA`, `.ENV`, `LINKED~1`, junction | 28/29 bị chặn | 29/29 bị chặn |
| Hard link ra ngoài repo | `read_file notes_hardlink.txt` | **Đọc được file ngoài repo** | Bị chặn và bị ẩn khỏi `list_dir`, `tree`, `search_code` |
| ReDoS | `search_code "(a+)+$"` trên dòng 40 ký tự | **Treo server hàng giờ** (25 ký tự đã mất 4,4 s, gấp đôi mỗi ký tự) | Bị huỷ sau 10 s, server vẫn phục vụ |
| Tên tool khổng lồ | Tên tool 2 MB | **Treo > 2 phút** (che bí mật chậm theo bình phương) | Từ chối trong 22 ms, không ghi vào log |
| Rò rỉ bí mật | Token `ghp_`, `AKIA…`, Slack webhook | **Lộ qua `read_file` và `search_code`, lộ cả trong audit log** | Đều được che |
| Prompt injection | Thẻ `</untrusted…>` giả, ký tự vô hình `Ign\u200bore` | Thẻ giả bị vô hiệu; ký tự vô hình né được 1 luật | Cả hai đều bị phát hiện |
| Chạy test | `conftest.py` độc sửa/xoá repo, fork bomb | Container ghi thẳng vào repo thật, không giới hạn tài nguyên | Chạy trên bản sao tạm không có bí mật, container bị giới hạn |
| Schema, scope | `Run_Tests`, `{"path": {"$gt": ""}}`, `max_results: 10^9`, scope `read` gọi `run_tests` | Đều bị chặn | Đều bị chặn |

Đánh đổi: `search_code` chậm hơn khoảng 150–250 ms mỗi lần (thời gian khởi động tiến trình con),
đổi lại không regex nào làm treo được server.


Báo cáo ghi ở `evals/reports/uc11/`.
