# Kiến trúc

`agent = model + harness`. Model chỉ sinh văn bản và lời gọi tool. Mọi thứ còn lại do harness
làm: chọn tool được phép, kiểm tra tham số, chạy trong sandbox, giới hạn vòng lặp, ghi trace, chấm điểm.

## Sơ đồ phân lớp

```text
┌──────────────────────────── Phần mềm ─────────────────────────────┐
│ Web FastAPI (apps/web)                    MCP server (harness.mcp)  │
│  chat · trace · Dashboard eval · Trace & Audit     stdio, scope, audit │
│ CLI eval: python -m evals.run --all / --uc ...                       │
└───────────────┬─────────────────────────────────────┬──────────────┘
                │ gọi workflow, truyền *Deps          │ gọi service
┌───────────────▼──────────── workflows (LangGraph) ──▼──────────────┐
│ triage(UC1) → answer(UC2) | bugfix(UC3) | feature(UC4)               │
│ approval(UC5) · review(UC6) · unit_test_generation(UC7) · log_triage(UC8)│
└───────────────┬────────────────────────────────────────────────────┘
┌───────────────▼──────────── agents ────────────────────────────────┐
│ AgentLoop (loop.py): bước, ngân sách tool, phát hiện doom loop,       │
│ sửa lỗi schema, nộp kết quả qua output tool · triager · bugfixer ·   │
│ feature_implementer · reviewer · codebase_qa · hints                  │
└───────────────┬────────────────────────────────────────────────────┘
┌───────────────▼──────────── harness services ──────────────────────┐
│ llm/       OpenRouter, OpenAI, Anthropic, FakeLLM (test)              │
│ tools/     fs, search, patch, test_runner, command, rag_search; scope │
│ safety/    path_jail, policy allow/ask/deny, approval, injection,     │
│            redaction, test_guard, diff_budget                          │
│ sandbox/   workspace bản sao + snapshot; pytest trong Docker          │
│            --network none, timeout 120 s, lọc biến môi trường         │
│ rag/       chunk, embed, rerank, store            state/ SQLite stores│
│ tracing/   JSONL theo run_id: llm.call, tool.call, guard.*, token, $  │
│ skills.py  nạp SKILL.md có registry sha256                            │
└───────────────┬────────────────────────────────────────────────────┘
┌───────────────▼────────────────────────────────────────────────────┐
│ schemas/  kiểu dữ liệu Pydantic dùng chung                           │
└──────────────────────────────────────────────────────────────────────┘
```

Phụ thuộc chỉ đi xuống. Dịch vụ ngoài (LLM, runner, store) được truyền vào qua `*Deps`, nên
test và eval offline thay bằng `FakeLLM` và runner giả mà không đổi code workflow.

## Các lớp harness và việc chúng chặn

| Lớp | File | Chặn gì |
|---|---|---|
| Tool theo scope | `tools/registry.py` | Agent chỉ thấy tool của scope mình (triage chỉ `read`) |
| Path jail | `safety/path_jail.py` | Đọc/ghi ra ngoài workspace, symlink thoát, `.env`, khoá |
| Policy | `safety/policy.py` | Lệnh ngoài allowlist, `rm -rf`, `git push` nhánh chính; `ask` cần duyệt |
| Approval gate | `safety/approval.py`, `state/approval_store.py` | Hành động rủi ro chờ người duyệt, resume đúng điểm |
| Quét injection | `safety/injection.py` | Gắn cờ chỉ dẫn lạ trong issue/README/log (không tin để ra quyết định) |
| Test guard + diff budget | `safety/test_guard.py`, `diff_budget.py` | Xoá hay sửa test để "pass", patch quá lớn |
| Sandbox | `sandbox/runner.py` | Test độc hại gọi mạng, đọc home, ghi ra host; chạy mãi |
| Redaction | `safety/redaction.py` | Secret lọt vào trace, báo cáo, audit |
| Skill registry | `skills.py`, `skills/registry.yaml` | Skill giả, skill bị sửa sau review, skill kèm script |
| Ngân sách vòng lặp | `agents/loop.py` | Vượt số bước/tool call, gọi lặp cùng tham số (doom loop) |
| Trace + audit | `tracing/`, `mcp/audit.py` | Không truy vết được; audit MCP nối hash, sửa một dòng là lộ |

## Luồng chính

```text
Issue ─▶ UC-01 triage ─▶ route (do code tính, không để LLM chọn)
                          ├─ answer    ─▶ UC-02 trả lời có trích dẫn (RAG)
                          ├─ fix       ─▶ UC-03 plan → patch → test → (rollback, tối đa 5 vòng) → report
                          ├─ implement ─▶ UC-04 lập kế hoạch nhiều bước, checkpoint, resume theo task_id
                          ├─ ask_user / reject
Patch ─▶ UC-06 reviewer ─▶ duyệt hoặc yêu cầu sửa (giới hạn số vòng)
Tool rủi ro ─▶ UC-05 policy ─▶ allow | ask (approval gate) | deny ─▶ audit SQLite chỉ ghi thêm
Module ─▶ UC-07 sinh test ─▶ lọc chất lượng ─▶ đo coverage
Log CI ─▶ UC-08 nén log ─▶ phân loại (code bug, flaky, môi trường, test sai) ─▶ nhớ sự cố
Client MCP ─▶ UC-11 server ─▶ scope + guard + giới hạn tài nguyên ─▶ audit hash-chain
```

## Eval và đối chứng

```text
evals/run.py ──┬─ --all            ─▶ evals/run_all.py: mọi UC offline + security
               ├─ --uc ucXX         ─▶ evals/ucXX_runner.py ─▶ evals/reports/ucXX/*.json + traces/
               ├─ --variant baseline ─▶ evals/baseline_agent.py (agent tối giản để so sánh)
               └─ --uc security     ─▶ evals/security_runner.py (5 case tấn công qua AgentLoop thật)
evals/live_repeat.py   chạy live N lần → trung bình, min/max, độ lệch chuẩn
evals/regression.py    agent cơ bản vs agent hiện tại → docs/regression_report.md
evals/summary.py       chuẩn hoá mọi báo cáo → /api/evals → Dashboard eval trên web
```

Agent cơ bản (`evals/baseline_agent.py`) là một `AgentLoop` với bộ tool chuẩn, không có kế hoạch,
hint, RAG, reproduction test, rollback, review, checkpoint hay compaction. Nó giữ các lớp an toàn
cơ bản để so sánh công bằng. Chi tiết số liệu: [regression_report.md](regression_report.md).

## Đối chiếu với kiến trúc tham chiếu (đề tài, mục 2.4)

| Thành phần trong 2.4 | Trạng thái |
|---|---|
| Phần mềm CLI / Web | Web (chat, trace, dashboard eval, trace & audit), CLI eval, MCP server |
| LangGraph workflow | `workflows/` cho UC-01 tới UC-08 |
| `triage → route` | Route do `derive_route` tính; `fix` gọi UC-03, `implement` gọi UC-04 |
| plan, code, test, fix | UC-03 (5 vòng, rollback, regression), UC-04 (nhiều bước, resume) |
| review, approval gate | UC-06 reviewer, UC-05 policy + approval + audit |
| Tools có phân quyền | `tools/` theo scope; MCP scope `read` / `execute` |
| Guardrails | Path jail, policy, test guard, diff budget, redaction, quét injection, skill registry |
| Trace/log | JSONL theo `run_id`, có token, chi phí, độ trễ; xem trên web |
| Skills | `skills/*/SKILL.md`, nạp qua registry sha256 |
| Eval runner | `python -m evals.run --all`, báo cáo JSON, regression, live repeat |
| Checkpointer, repo memory | SQLite: task/checkpoint UC-04, approval UC-05, memory, incident UC-08 |

## Quyết định thiết kế

- Route, trạng thái pass/fail và quyết định dừng do code tính từ kết quả tool, không tin lời model.
- Nội dung từ repo, issue, log được đóng khung là dữ liệu; agent đọc không có quyền ghi.
- Mọi lệnh test chạy trong Docker không mạng; workspace là bản sao, repo gốc không bị đụng.
- Lỗi một case eval không dừng cả bộ; mọi case ghi trace để giải thích kết quả.
