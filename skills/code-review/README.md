# skills/code-review

Skill `code-review` phục vụ **UC-06 (Code Review Agent)**: hướng dẫn agent review diff và ngữ cảnh repository ở chế độ chỉ đọc (`read-only`) và nộp kết quả chuẩn hóa theo `ReviewReport`.

## Liên kết tài liệu skill
- Hợp đồng và chỉ dẫn đầy đủ: [SKILL.md](SKILL.md)

## Thành phần liên quan trong codebase
- Schema: [`src/harness/schemas/review.py`](../../src/harness/schemas/review.py) (`ReviewFinding`, `ReviewReport`, `ReviewSeverity`, `ReviewRule`, `ReviewVerdict`)
- Prompt agent: [`src/harness/prompts/uc06.yaml`](../../src/harness/prompts/uc06.yaml)
- Reviewer agent: [`src/harness/agents/reviewer.py`](../../src/harness/agents/reviewer.py) (`build_reviewer`, `run_reviewer`, `reviewer_registry`)

## Cách sử dụng nhanh

```python
from harness.agents import run_reviewer
from harness.safety import PathJail
from harness.tracing import Tracer

run = run_reviewer(
    diff_text,
    llm=llm,
    jail=PathJail(repo_root),
    tracer=Tracer(),
    repo_context="Ngữ cảnh PR / issue liên quan",
)
report = run.output  # ReviewReport hợp lệ
```

## Kiểm thử Phase 1
```bash
pytest tests/test_review_schema.py tests/test_reviewer.py
```
