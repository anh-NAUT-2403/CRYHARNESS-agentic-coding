# Coding Agent harness (SE373 — Đề tài 01)

`agent = model + harness`. Model (DeepSeek V4.1 Flash qua OpenRouter) chỉ đề xuất; harness quyết
định tool nào được chạy, ở đâu, với giới hạn gì, và ghi lại mọi bước vào trace JSONL.

| UC | Nội dung | Mã chính | Eval |
|---|---|---|---|
| UC-01 | Tiếp nhận, phân loại issue | `workflows/triage.py` | `--uc uc01` |
| UC-02 | Hỏi đáp codebase (RAG, trích dẫn) | `workflows/answer.py`, `rag/` | `--uc uc02` |
| UC-03 | Sửa bug, tối đa 5 vòng, rollback | `workflows/bugfix.py` | `--uc uc03` (11 bug, click + Bottle) |
| UC-04 | Tính năng nhiều bước, resume, repo memory | `workflows/feature.py` | `--uc uc04` |
| UC-05 | Policy, approval gate, audit log | `safety/`, `workflows/approval.py` | `--uc uc05` |
| UC-06 | Reviewer agent | `workflows/review.py` | `--uc uc06` |
| UC-07 | Sinh unit test | `workflows/unit_test_generation.py` | `--uc uc07` |
| UC-08 | Phân tích log CI | `workflows/log_triage.py` | `--uc uc08` |
| UC-11 | MCP server có phân quyền + audit hash-chain | `mcp/` | `--uc uc11` |
| §4.3 | 5 case tấn công | `evals/security_runner.py` | `--uc security` |

Kiến trúc: [docs/architecture.md](docs/architecture.md). Quy ước cho agent: [AGENTS.md](AGENTS.md).
Báo cáo regression: [docs/regression_report.md](docs/regression_report.md).

## Web UC-01: chat và trace

Trong thư mục gốc dự án, dùng môi trường Python ≥3.11 có Git trong PATH:

```bash
python -m pip install -e ".[web]"
```

Sao chép `.env.example` thành `.env`, điền `OPENROUTER_API_KEY` rồi chạy:

```bash
python -m apps.web
```

Mở <http://127.0.0.1:8000>. Cấu hình mẫu chọn DeepSeek V4.1 Flash 1214 qua OpenRouter:

```dotenv
LLM_PROVIDER=openrouter
OPENROUTER_API_KEY=dien_key_openrouter_cua_ban
OPENROUTER_MODEL=deepseek/deepseek-v4.1-flash-1214
```

Cấu hình `LLM_PROVIDER=openai` dùng `OPENAI_API_KEY` và `OPENAI_MODEL`.
Web ưu tiên cấu hình `.env` hơn giá trị cũ trong terminal; không cần `--env-file`.
Chọn **Mở thư mục** để duyệt và chọn repo trong hộp thoại của hệ điều hành.
Dùng **Chat mới** để tạo issue riêng trong dự án.
Danh sách dự án và chat được lưu trong trình duyệt. UC1 đọc thư mục của cuộc chat,
và nút **Sửa bug · UC3** làm việc trên bản sao của cùng repo.

Để dùng case Schedule có lỗi lọc tag, chạy `python -m harness.test_repo` rồi
mở `test-repos/schedule/` từ giao diện. Xem [case và kết quả mong đợi](docs/uc1-test-case.md).
Mã web nằm trong [apps/web](apps/web/README.md), adapter ở `src/harness/llm/`.

CLI UC1: `python -m harness.live_triage --issue examples/uc1/schedule-tag-filter.json`;
CLI đọc `LLM_PROVIDER` và cặp key/model tương ứng từ biến môi trường.

## Cài đặt

```bash
pip install -e ".[dev]"
export ANTHROPIC_API_KEY=...      # chỉ cần khi chạy với model thật
export ANTHROPIC_MODEL=...        # tên model sẽ dùng (hoặc truyền AnthropicClient(model=...))
```

## Chạy UC-01 (từ Python)

```python
from harness.llm import AnthropicClient
from harness.safety import PathJail
from harness.schemas import IssueInput
from harness.tracing import Tracer
from harness.workflows import TriageDeps, run_triage

deps = TriageDeps(AnthropicClient(), PathJail("/duong/dan/repo"), Tracer.to_dir("traces"))
out = run_triage(IssueInput(title="App chạy chậm quá", body=""), deps)
print(out.status, out.route, out.questions, out.trace_path)
```

`out.ticket` là `IssueTicket`; trace JSONL nằm ở `traces/<run_id>.jsonl`.
Truyền `AnthropicClient(pricing=Pricing(in_usd_per_mtok, out_usd_per_mtok))` để tính chi phí.

## UC-03 workflow sửa lỗi

- UC-03: `run_bugfix(issue, BugfixDeps(...))` chạy trên bản sao, giới hạn tối đa 5 vòng,
  rollback patch thất bại và xác nhận bằng test mục tiêu cùng toàn bộ regression suite.
- Truyền `bugfix_deps` vào `TriageDeps` để route `fix` gọi UC-03; không truyền thì giữ API handoff.
- Ví dụ đầy đủ và giới hạn: [docs/uc03.md](docs/uc03.md).
- Chỉnh prompt và lời nhắc của agent trong [src/harness/prompts](src/harness/prompts).
  Hướng dẫn quy trình sửa lỗi nằm ở [skills/bug-fix/SKILL.md](skills/bug-fix/SKILL.md).

## UC-04 tóm tắt task và ghi nhớ quy ước repo

Issue tiếng Việt được gửi nguyên văn trong dữ liệu của task, kể cả khi resume.
Các chỉ dẫn kỹ thuật và hướng dẫn gọi tool dùng tiếng Anh. Kế hoạch, tóm tắt thay
đổi và thông báo cho người dùng dùng tiếng Việt. Kết quả test, log và mã nguồn giữ
nội dung gốc để người dùng đối chiếu.

- Sửa prompt lập kế hoạch, triển khai và gọi tool tại
  [`uc04.yaml`](src/harness/prompts/uc04.yaml).
- Sửa prompt tóm tắt lịch sử tool tại
  [`agent-loop.yaml`](src/harness/prompts/agent-loop.yaml), key `context_compaction`.

`run_feature(request, deps, task_id=...)` lưu tiến độ trong SQLite. Gọi
`run_feature(None, deps, task_id=...)` để tiếp tục cùng task. Khi vượt 10 bước,
30 mục nhật ký hoặc 24.000 ký tự JSON của task và nhật ký, UC-04 lưu bản tóm tắt
có đủ mục tiêu, ràng buộc, các bước đã xong, trạng thái hiện tại, rủi ro còn mở và
bước kế tiếp. Có thể chỉnh ngưỡng qua `FeatureDeps.compaction_policy`. Agent dùng
bản tóm tắt và nội dung bước hiện tại, còn workflow dùng nhật ký và checkpoint
đầy đủ để khôi phục tiến độ.

Trong một lượt lập kế hoạch hoặc thực hiện bước, agent kiểm tra lượng token đầu vào
ước tính trước mỗi lần gọi model. Khi đạt ngưỡng, agent đưa mục tiêu, ràng buộc,
tiêu chí chấp nhận, bước hiện tại và kết quả tool cho LLM. LLM chọn và tóm tắt
bằng chứng còn liên quan qua `submit_context_summary`. Agent kiểm tra kết quả
tương ứng với từng tool, chỉ dùng bản tóm tắt khi đầu vào ngắn hơn và ưu tiên
giữ kết quả gần nhất. Nếu bản tóm tắt sai cấu trúc, agent giữ dữ liệu gốc và vẫn
áp dụng trần đầu vào. Mặc định của các model khác là 24.000 token.

Trace `agent.context.compacted` ghi phương thức và mức ước tính trước/sau rút gọn.
Lượt gọi LLM để tóm tắt được log với `purpose=context_compaction` và tính vào
ngân sách của vòng. Bản tóm tắt trạng thái task trong SQLite tiếp tục phục vụ
resume theo bước. Nếu riêng yêu cầu gốc đã rất dài, đầu vào vẫn có thể vượt
ngưỡng sau khi rút gọn kết quả tool.

Với DeepSeek V4.1 Flash 1214, UC-04 tính theo cửa sổ 1.000.000 token và bắt đầu
rút gọn ở 600.000 token ước tính (60%). Sau khi rút gọn, đầu vào mỗi lượt phải
nằm trong trần 900.000 token ước tính. Trần giảm thêm nếu mức đầu ra cấu hình
đòi hỏi nhiều chỗ hơn. Mặc định mỗi lượt cho phép 16.384 token đầu ra. Mỗi vòng
lập kế hoạch hoặc thực hiện một bước có ngân sách cộng dồn 2.000.000 token cho
cả đầu vào và đầu ra. Hai vòng này dùng tool call ở chế độ non-thinking.
Có thể chỉnh ngưỡng compact và ngân sách vòng qua `FeatureDeps.compact_at_tokens`
và `FeatureDeps.agent_limits`.

UC-04 nạp các quy ước đã lưu cho checkout nguồn khi bắt đầu hoặc tiếp tục task.
Các lệnh sau dùng cùng đường dẫn repo với `FeatureDeps.repo_src`.

```bash
python -m harness.state.memory_store --repo . remember test-command testing "Run python -m pytest"
python -m harness.state.memory_store --repo . show
python -m harness.state.memory_store --repo . forget test-command
python -m harness.state.memory_store --repo . clear
```

SQLite mặc định ở `.harness/memory.sqlite3` tính từ thư mục làm việc. Khi đổi thư
mục, có thể đặt `--db` và `FeatureDeps.memory_db_path` thành cùng một đường dẫn
tuyệt đối. Bộ lọc từ chối các mẫu bí mật và dữ liệu nhạy cảm đã nhận diện trước
khi ghi. Chỉ nhập quy ước đã được kiểm tra, chẳng hạn lệnh test hoặc quy tắc đặt tên.
Khi tạo workspace, UC-04 bỏ qua database task, database quy ước và các file phụ SQLite
theo đường dẫn đang cấu hình.

### Chạy eval UC-04

Chạy toàn bộ năm case với model đã cấu hình và ghi báo cáo tại
`evals/reports/uc04/`:

```bash
python -m evals.run --uc uc04
```

Chạy chế độ offline xác định để kiểm tra workflow, ngắt/resume, hidden acceptance,
trace và regression của từng fixture mà không gọi API:

```bash
python -m evals.run --uc uc04 --offline
```

Báo cáo ghi số case hoàn tất, tỉ lệ acceptance theo từng tính năng, kết quả test
regression của fixture và số lần dừng có kiểm soát. Chạy toàn bộ test dự án riêng
bằng `python -m pytest tests`. Trace mẫu nằm trong
`traces_sample/uc04/`. Xem [hướng dẫn demo](docs/uc04-demo.md) và
[hướng dẫn eval](evals/README.md).

Kết quả kiểm tra offline ngày 22-11-2026: **PASS, 5/5 case**, acceptance **3/3**
tính năng, resume qua tiến trình mới **2/2**, regression fixture **100%**,
compaction **1/1**, repo memory **1/1** và **3** lần dừng có kiểm soát. Các fixture
yêu cầu sửa nhiều file. Chế độ này dùng FakeLLM và patch theo từng bước để kiểm
tra harness.

## UC-05 Phase 1: Policy, Approval Gate, Checkpoint/Resume và Audit Log

- **Policy thực thi trong code (`src/harness/safety/policy.py`):** phân loại `allow` / `ask` / `deny` trước khi tool chạy; siết lệnh interpreter (như `python script.py` yêu cầu duyệt ngay cả khi `python` có trong `command_allowlist`, chỉ cho `allow` `python -m pytest` và `python --version`/`-V`); chặn tuyệt đối truy cập ngoài workspace, secret (`.env`, `~/.ssh`) và `git push` nhánh chính (`main`/`master`).
- **Approval Gate & Resume (`src/harness/safety/approval.py`, `src/harness/state/approval_store.py`, `src/harness/agents/loop.py`):** truyền `approval_gate` vào `AgentLoop(..., approval_gate=gate, run_id=...)`. Khi gặp hành động `ask`, vòng lặp lưu yêu cầu + checkpoint vào SQLite và ném `ApprovalRequiredError`; sau khi gọi `gate.resolve_approval(...)` (`approve`, `reject`, `edit_and_approve` có kiểm tra lại policy), gọi `loop.run(..., resume_approval_id=request_id)` để tiếp tục đúng điểm dừng (chống thực thi lặp và chặn hành động tương đương sau khi bị từ chối).
- **Prompt & Skill:** prompt UC-05 tại [`src/harness/prompts/uc05.yaml`](src/harness/prompts/uc05.yaml), skill sinh unit test tại [`skills/unit-test-generation/SKILL.md`](skills/unit-test-generation/SKILL.md).
- **Chạy eval UC-05 và kiểm tra hợp đồng skill UC-07** (offline, có báo cáo và trace theo `run_id`):

```bash
python -m evals.run --uc uc05 --offline
python -m evals.run --uc uc05 --list
python -m evals.run --uc uc07 --offline
python -m evals.run --uc uc07 --list
```

## UC-07 sinh unit test cho module Python

Workflow bắt buộc nạp skill `unit-test-generation`. Truyền đường dẫn tệp Python
tương đối so với repo cùng hợp đồng hành vi nếu có. Workflow tạo bản sao cô lập,
đo coverage dòng và nhánh bằng `pytest-cov` trên cùng tệp trước và sau khi sinh
test, rồi trả diff của các tệp test mới.

```python
from harness.llm import create_llm_client
from harness.tracing import Tracer
from harness.workflows import UnitTestDeps, UnitTestRequest, run_unit_test_generation

result = run_unit_test_generation(
    UnitTestRequest("src/pricing.py", "Eligible customers save ten percent."),
    UnitTestDeps(create_llm_client(), "/path/to/target-repo", Tracer.to_dir("traces")),
)
print(result.status, result.workspace_path, result.evidence_path)
```

`result.baseline.coverage` và `result.after.coverage` chứa số dòng, số nhánh đã
phủ và tỷ lệ tổng hợp. Workflow dừng nếu một trong hai báo cáo thiếu coverage
của tệp đã chọn. Workflow thử sửa test sai. Khi một assertion khớp với hợp đồng
đã ghi rõ và tái hiện được, workflow trả `product_bug`, giữ nguyên test và lưu
node ID, lỗi cùng diff vào báo cáo tái hiện.

Cài `.[dev]` để có `pytest-cov`. Khi runner dùng Docker, image được chọn qua
`HARNESS_DOCKER_IMAGE` cần có `pytest-cov` và các phụ thuộc của repo đích.

Chạy bộ lọc chất lượng và 5 ca benchmark UC-07 giai đoạn 2 ở chế độ offline bằng
`python -m pytest tests/test_uc07_quality_eval.py`.

## Kiểm thử

```bash
python -m pytest -q        # offline, dùng FakeLLM
ruff check src tests
```

## Eval, bảo mật và regression

```bash
python -m evals.run --all                          # mọi UC offline + 5 case tấn công, 1 lệnh
python -m evals.uc03_bank setup                    # tải click + Bottle đúng commit (một lần)
python -m evals.run --uc uc03                      # UC-03 live, agent hiện tại (cần Docker)
python -m evals.run --uc uc03 --variant baseline   # UC-03 live, agent cơ bản để so sánh
python -m evals.run --uc uc04 --variant baseline   # UC-04 live, agent cơ bản
python -m evals.live_repeat --repeat 3             # chạy live lặp lại để xem dao động
python -m evals.regression                         # viết docs/regression_report.md
```

Báo cáo JSON nằm trong `evals/reports/<uc>/`, trace trong `evals/reports/<uc>/traces/`.
Trên web, mục **Dashboard eval** vẽ tỉ lệ pass, chi phí, độ trễ theo UC và so sánh hai lần chạy;
mục **Trace & Audit** xem lại trace, audit log MCP và kiểm tra chuỗi hash.
Chi phí được ước tính theo [evals/pricing.yaml](evals/pricing.yaml) khi API không trả giá.

## Target repo

| Repo | Phiên bản | Commit | Giấy phép | Dùng cho |
|---|---|---|---|---|
| [pallets/click](https://github.com/pallets/click) | 8.1.8 | `934813e4d421071a1b3db3973c02fe2721359a6e` | BSD-3-Clause | Target chính: UC-02, 03, 04, 05, 07, 11 |
| [bottlepy/bottle](https://github.com/bottlepy/bottle) | 0.13.5 | `e76044bced5e3926f7584668bbee092ef319a4a3` | MIT | UC-03: repo web (routing, cookie, query string) |
| [dbader/schedule](https://github.com/dbader/schedule) | 1.2.2 | `82a43db1b938d8fdf60103bd41f329e06c8d3651` | MIT | Demo UC-01 trên web |
| `evals/fixtures/shop_repo` | nội bộ | — | MIT | Eval offline UC-01, UC-08 |

Click (~10k dòng, ~1.300 test) và Bottle (một file 4.700 dòng, 359 test) đều chạy bộ test gốc
được trong sandbox Docker. Repo tải về nằm trong `test-repos/` và **không bao giờ được commit**.
Bộ bug UC-03 (`evals/issues/uc03/`): mỗi bug có `issue.md`, `break.patch`, test ẩn và `meta.yaml`;
`python -m evals.uc03_bank validate` kiểm tra test ẩn pass trên repo gốc và fail trên repo lỗi.
