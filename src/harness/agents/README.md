# harness/agents

- `loop.py`: `AgentLoop` tổng quát. Model gọi tool cho tới khi nộp kết quả bằng tool đặc biệt;
  nộp sai schema thì được sửa tối đa `max_repairs` lần. Dừng có kiểm soát: giới hạn bước, token.
- `triager.py`: agent phân loại issue = prompt + tool scope `read` + schema `TicketDraft`.
- `hints.py`: gợi ý tiền xử lý bằng code (tổng quan repo, file được nhắc trong issue).
- `bugfixer.py`: `run_bugfix_agent(stage, issue, ...)` cho bốn vai trò UC-03,
  dùng chung `AgentLoop`. `stage` là `reproduce`, `localize`, `plan` hoặc `patch`.

## Gọi một stage UC-03

```python
from harness.agents import run_bugfix_agent
from harness.safety import PathJail
from harness.schemas import IssueInput
from harness.tracing import Tracer

result = run_bugfix_agent(
    "reproduce",
    IssueInput(title="add(2, 1) returns 1 instead of 3"),
    llm=llm,  # LLMClient hoặc FakeLLM
    jail=PathJail(workspace_root),  # bản sao cô lập do Workspace tạo
    tracer=Tracer(),
    project_root=harness_project_root,  # repo harness, không phải target repo
)
context = result.output.model_dump_json()  # chuyển cho stage kế tiếp
```

`issue` cũng nhận `IssueTicket` với route `fix` từ UC-01. `context` là chuỗi chứa kết quả/bằng chứng
các stage trước. Hàm trả `AgentRun`, gồm output, số bước, số lần sửa schema và usage.
`localize`/`plan` chỉ có tool đọc; `patch` thêm `apply_patch`; `reproduce` thêm cả
`apply_patch` và `run_tests` để tạo file test tái hiện mới, không sửa file có sẵn. Skill chỉ nạp từ
`<project_root>/skills/bug-fix/SKILL.md`, có trace `skill.load` và `agent.start/end`.

Kiểm thử offline có thể truyền `runner_fn` trả `TestReport`; mặc định dùng runner
cô lập của phase 1. Patch LF được hỗ trợ cho file CRLF thuần, giữ nguyên CRLF của file.
File trộn nhiều kiểu xuống dòng vẫn yêu cầu diff khớp chính xác.
Phase 4 quản lý checkpoint, rollback, tối đa 5 vòng, ngân sách toàn workflow,
chạy test xác nhận/regression và nối route `fix` của UC-01.

Đầu ra được kiểm chứng trước khi trả về: `reproduce` phải gọi `run_tests` và thực thi
ít nhất một test liên quan. File test mới phải được chạy sau khi tạo. Kết quả cập nhật theo
node ID, giữ nguyên trạng thái của các test khác. UC3 gửi path/content hoặc path/old/new;
tool tạo unified diff và kiểm tra trước khi ghi.
`status="completed"` (mặc định) cho biết đã chạy kiểm tra tái hiện, không khẳng định
bug đã tái hiện nếu danh sách fail rỗng. Runner lỗi, timeout, chỉ skip/không chạy được test
hoặc lỗi cleanup yêu cầu `status="blocked"` và `blocked_reason` không rỗng; caller phải
xử lý trạng thái này trước khi chuyển stage. Lý do chỉ có ở trạng thái `blocked`.
file/dòng định vị phải tồn tại và đã được đọc/tìm kiếm; danh sách file sửa phải khớp
thay đổi thực tế trong stage. Cả tool submission và JSON dạng văn bản đều được sửa
tối đa 2 lần khi sai schema/bằng chứng. Thông báo `summary` và giả thuyết của model
vẫn cần người/workflow đánh giá. Lỗi ghi giữa chừng có thể để lại thay đổi một phần;
caller phải dùng checkpoint/restore của phase 1 khi cần hủy stage.

Kiểm thử: `python -m pytest tests/test_bugfixer.py tests/test_skill_loader.py tests/test_agent_loop.py`.
Bật `HARNESS_RUN_DOCKER_TESTS=1` để chạy thêm ca bốn stage với pytest sandbox thật;
cần image `harness-test-runner:py312-pytest8.3.4` có Python và pytest.


Workflow UC3 gộp định vị/lập kế hoạch thành `diagnose` (locations, summary, hypothesis, steps).
Bằng chứng chuyển stage tối đa 5.250 ký tự, xác minh hash trước khi dùng lại.
Chỉ ba tool result mới nhất được giữ nguyên văn. ReadFile cache theo đường dẫn, vùng và hash;
refresh=true đọc lại sau khi kết quả cũ đã rút gọn. Ngân sách cached input vẫn tính vào tổng,
được ghi riêng để quan sát. Attempt hết ngân sách có status=unverified và stop_reason.

## UC-06 review

`reviewer.py` dùng `AgentLoop` và registry chỉ đọc để trả `ReviewReport` trên diff
hiện tại. `workflows/review.py` chuyển findings có vị trí hợp lệ cho coder sửa,
kiểm thử bản sửa và giới hạn hai lượt sửa trước khi chuyển người dùng quyết định.
