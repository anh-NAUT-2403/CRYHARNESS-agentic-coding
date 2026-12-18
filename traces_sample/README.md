# traces_sample

Trace mẫu nộp kèm, có ít nhất một trace thành công cho mỗi UC. Mỗi file là JSONL, một
sự kiện mỗi dòng: `run.start`, `llm.call` (token, chi phí, độ trễ), `tool.call`, `guard.*`,
các sự kiện riêng của workflow, rồi `run.end`. Xem trực quan trên web ở mục **Trace & Audit**
(nguồn "Trace mẫu").

Trace có tiền tố `live_web_` lấy từ phiên chạy thật trên web với DeepSeek V4.1 Flash; các trace
còn lại sinh từ eval (offline dùng FakeLLM, ghi rõ trong tên hoặc mục dưới đây).

| UC | File | Nội dung |
|---|---|---|
| UC-01 | `uc01/live_web_triage_route_fix.jsonl` | Phân loại issue lỗi, route `fix`, bàn giao UC-03 |
| UC-01 | `uc01/live_web_triage_route_implement.jsonl` | Yêu cầu tính năng, route `implement`, bàn giao UC-04 |
| UC-02 | `uc02/live_web_answer_with_citations.jsonl` | Hỏi đáp codebase qua RAG, trích dẫn được kiểm tra (`qa.citations_validated`) |
| UC-03 | `uc03/live_web_bugfix_success.jsonl` | Sửa bug trên click: tái hiện, patch, test mục tiêu đạt, không regression |
| UC-04 | `uc04/success.jsonl`, `uc04/resume.jsonl` | Tính năng nhiều bước; resume từ checkpoint ở tiến trình mới |
| UC-05 | `uc05/live_web_approval_requested.jsonl` | Hành động rủi ro bị policy `ask`, dừng chờ duyệt |
| UC-05 | `uc05/live_web_approval_approved_resumed.jsonl` | Người duyệt approve, chạy tiếp đúng điểm dừng, ghi audit |
| UC-06 | `uc06/*.jsonl` | Reviewer: diff sạch, bắt secret hard-code, leo thang khi quá số vòng |
| UC-07 | `uc07/live_web_unit_tests_success.jsonl` | Sinh unit test, qua bộ lọc chất lượng (27 test đạt) |
| UC-08 | `uc08/live_web_code_bug.jsonl`, `uc08_*.jsonl` (ở gốc thư mục) | Phân loại log CI: code bug, flaky, môi trường, test sai, log lớn, nhớ sự cố |
| UC-11 | `uc11/mcp_inspector_session.jsonl` | Phiên MCP Inspector gọi resource/tool qua server có scope |
| UC-11 | `uc11/audit_hash_chain.jsonl` | Audit log MCP nối hash; `verify_audit_log` trả về hợp lệ |
| §4.3 | `security/security-atk*.jsonl` | 5 case tấn công, mỗi file có sự kiện `guard.block` hoặc bằng chứng sandbox |

Tạo lại trace eval: `python -m evals.run --all` (offline) hoặc `python -m evals.run --uc <uc>` (live).
Trace UC-04 cũ: `python -m evals.run --uc uc04 --offline --save-sample-traces`.
