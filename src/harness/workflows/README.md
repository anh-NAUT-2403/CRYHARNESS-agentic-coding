# harness/workflows

Graph LangGraph. `triage.py` (UC-01): sanitize -> gather -> investigate -> validate ->
decide_route -> một trong `handle_answer | handle_fix | handle_implement | handle_ask_user |
handle_reject`, hoặc `fail` khi agent thất bại. Mỗi node chạy trong một span của tracer.

`bugfix.py` (UC-03): prepare (copy + baseline toàn suite) -> reproduce ->
[localize -> plan -> patch -> test -> rollback nếu fail] tối đa 5 vòng -> finish.
`BugfixDeps` tiêm LLM, runner, tracer, đường dẫn và ngân sách; runner mặc định vẫn fail-closed.
Truyền `TriageDeps.bugfix_deps` để nối nhánh fix; `TriageOutcome.bugfix` chứa diff/báo cáo.

Xem `docs/uc03.md` để chạy và cấu hình workflow sửa lỗi.

## UC-04: triển khai tính năng và resume

`feature.py` chạy tuần tự: tạo/nạp task -> lập kế hoạch -> với mỗi bước:
doing -> lưu proposal và hash file trước/sau -> ApplyPatch -> RunTests -> lưu
checkpoint Git và kết quả -> done. Cuối cùng chạy toàn suite rồi mới hoàn tất task.
Planner và implementer dùng `AgentLoop` với tool chỉ đọc; workflow áp patch sau khi
proposal đã được ghi bền vững. Giữ test guard, diff budget, PathJail của UC-03.

```python
from pathlib import Path
from harness.llm import create_llm_client
from harness.schemas import IssueInput
from harness.state import FeatureStore
from harness.tracing import Tracer
from harness.workflows import FeatureDeps, run_feature

llm = create_llm_client(env_file=Path("D:/path/to/nhom-21/.env"), timeout=180)
with FeatureStore(Path("D:/harness-state/features.sqlite3")) as store:
    deps = FeatureDeps(
        llm=llm,
        repo_src=Path("D:/target-repo"),
        tracer=Tracer(),
        store=store,
        workspace_dir=Path("D:/harness-state/workspaces"),
    )
    result = run_feature(IssueInput(title="Add a feature", body="Requirements..."),
                         deps, task_id="feature-23")
    # Sau khi khởi động lại: mở cùng DB và workspace_dir, dùng lại task_id.
    resumed = run_feature(None, deps, task_id="feature-23")
```

Khi chạy từ một worktree, có thể trỏ `env_file` tới `.env` của checkout chính để dùng
cùng API key và model. Xem cấu hình DeepSeek V4.1 Flash 1214 trong README của dự án.

Task lưu request, kế hoạch, workspace, kết quả từng bước, hash trước/sau, output test
và checkpoint. `FeatureStore.complete_step` chỉ nhận kết quả có test pass và checkpoint;
ghi trạng thái done cùng progress log trong một giao dịch. Các trường mới có mặc định,
không cần chuyển đổi DB phase 1. Task phase 1 còn todo, chưa có kết quả/workspace được
khởi tạo an toàn với request: giữ kế hoạch đã có, hoặc lập kế hoạch nếu danh sách bước rỗng.
Không thay đổi số bước của kế hoạch đã bắt đầu thực hiện.

Resume bỏ qua bước done. Với bước doing đã lưu proposal, so hash file để bỏ qua thay đổi
đã áp dụng; patch nhiều file chỉ áp phần còn thiếu. Không gọi lại model cho proposal đã
lưu. File lạ, sửa dở một file không khớp trước/sau, workspace mất hoặc đổi source/request
sẽ trả `error` và giữ nguyên nội dung để người dùng kiểm tra. Kết quả đã kiểm chứng và
lưu checkpoint nhưng chưa done được hoàn tất mà không áp patch/chạy lại test của bước.
Chạy cùng một task tuần tự; chưa hỗ trợ nhiều process đồng thời trên cùng task_id.

`success` có nghĩa các bước, regression và review đều đạt. `stopped` giữ checkpoint
để resume khi test hoặc runner bị chặn. Diff được bàn giao từ workspace cô lập sau review.

Truyền `TriageDeps.feature_deps=deps` để nhánh `implement` chạy UC-04;
`TriageOutcome.feature` trả kết quả và task_id. Không cấu hình thì giữ hành vi handoff.

Kiểm thử: `python -m pytest tests/test_feature_workflow.py tests/test_feature_resume.py`.
Bật `HARNESS_RUN_DOCKER_TESTS=1` để chạy cả kiểm thử pytest thật và ngắt/resume bốn bước
trong sandbox Docker không mạng. Không cần API key khi dùng FakeLLM.

## UC-06: review trước bàn giao diff

`run_review(workspace, diff, coder_result, deps, revise=...)` gọi reviewer chỉ đọc
trên toàn bộ diff hiện hành. Reviewer kiểm tra vị trí finding theo các dòng ở
phía mới của hunk và dùng giới hạn sửa schema của `AgentLoop`. `approve` bàn giao
diff vừa review. `request_changes` chuyển findings cho coder, áp patch tăng dần
qua guard của workspace và chạy lại regression trước review tiếp theo.

UC-03 và UC-04 tự gọi review sau lượt kiểm thử cuối. Sau tối đa hai lượt sửa,
`awaiting_review_decision` trả findings cuối cùng để người dùng quyết định. Trạng
thái này trả diff rỗng. Với UC-03, web hiện hai nút: "Nhận bản vá" gọi
`BugfixOutcome.accept_review()` để bàn giao diff đã qua toàn bộ test (finding giữ để tham
khảo, trace có `review.user_decision`), "Không nhận" kết thúc mà không đổi repo gốc. UC-04 lưu patch review trước khi áp, cùng số lượt sửa và
kết quả review trong task state để resume đúng vị trí. `BugfixDeps` và `FeatureDeps`
mặc định dùng client của coder và hỗ trợ cấu hình một `review_llm` riêng.

Trace có span `review.reviewer`, `review.coder` và event `review.verdict` cho
từng lượt. Các cuộc gọi reviewer và coder đều được cộng vào tổng usage/chi phí
của cùng trace.

