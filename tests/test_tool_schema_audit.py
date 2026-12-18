"""Kiểm toán schema: không tờ đơn tool nào được phép nộp trắng `{}`.

Một số nhà cung cấp dựng grammar tool-call chỉ từ `required`: ô tuỳ chọn hay bị lược bỏ,
nên schema không có trường bắt buộc nào sẽ cho model nộp `{}` (lỗi đã gặp với
`apply_patch` và `submit_ticket`). Test này chặn lỗi đó từ gốc cho mọi tool hiện có và mới.
"""

from __future__ import annotations

import importlib
import inspect
import pkgutil

import pytest
from pydantic import BaseModel

import harness
from harness.agents import bugfixer
from harness.agents.feature_implementer import FeaturePlan
from harness.agents.loop import ToolHistorySummary
from harness.agents.triager import ChatTurnDraft
from harness.schemas import TicketDraft
from harness.schemas.feature import FeatureStepResult
from harness.schemas.log_triage import LogTriageReport
from harness.schemas.qa import CodebaseAnswer
from harness.schemas.review import ReviewReport
from harness.schemas.tooling import json_schema_for
from harness.workflows.unit_test_generation import _Proposal

# Tool chỉ đọc có mặc định hợp lý khi không truyền gì (list_dir ".", chạy toàn bộ test).
NO_ARGUMENT_TOOLS = {"ListDirArgs", "RunTestsArgs"}

OUTPUT_MODELS: list[type[BaseModel]] = [
    *bugfixer._STAGES.values(),
    bugfixer._BaselineReview,
    ChatTurnDraft,
    TicketDraft,
    CodebaseAnswer,
    ReviewReport,
    FeaturePlan,
    FeatureStepResult,
    LogTriageReport,
    ToolHistorySummary,
    _Proposal,
]


def _tool_input_models() -> dict[str, type[BaseModel]]:
    found: dict[str, type[BaseModel]] = {}
    for info in pkgutil.walk_packages(harness.__path__, "harness."):
        module = importlib.import_module(info.name)
        for obj in vars(module).values():
            model = getattr(obj, "input_model", None) if inspect.isclass(obj) else None
            if inspect.isclass(model) and issubclass(model, BaseModel):
                found[f"{obj.__module__}.{obj.__name__}"] = model
    return found


@pytest.mark.parametrize("model", OUTPUT_MODELS, ids=lambda m: m.__name__)
def test_output_tools_cannot_be_submitted_empty(model: type[BaseModel]) -> None:
    assert json_schema_for(model).get("required"), (
        f"{model.__name__}: schema nộp kết quả phải có ít nhất một trường bắt buộc"
    )


def test_tool_inputs_cannot_be_called_empty() -> None:
    models = _tool_input_models()
    assert len(models) >= 5  # phát hiện được các tool thật, không phải quét rỗng
    offenders = [
        name
        for name, model in models.items()
        if model.__name__ not in NO_ARGUMENT_TOOLS and not json_schema_for(model).get("required")
    ]
    assert not offenders, f"Tool có thể gọi với tham số rỗng: {offenders}"


def test_chat_turn_requires_action_and_accepts_content_without_it() -> None:
    from pydantic import ValidationError

    schema = json_schema_for(ChatTurnDraft)
    assert schema["required"] == ["action"]
    assert ChatTurnDraft.model_validate({"reply": "Chào bạn"}).action == "reply"

    with pytest.raises(ValidationError, match="thiếu trường ticket"):
        ChatTurnDraft.model_validate({"action": "ticket"})
    with pytest.raises(ValidationError, match="thiếu trường reply"):
        ChatTurnDraft.model_validate({"action": "reply"})
    with pytest.raises(ValidationError, match='"action": "ticket"'):
        ChatTurnDraft.model_validate({})
