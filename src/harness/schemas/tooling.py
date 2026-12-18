"""Kiểu dữ liệu dùng chung giữa `llm` và `tools` (tầng thấp nhất, để hai bên không import nhau)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel


@dataclass(frozen=True)
class ToolSpec:
    """Mô tả tool gửi cho LLM (độc lập với nhà cung cấp)."""

    name: str
    description: str
    input_schema: dict[str, Any]


def json_schema_for(model: type[BaseModel]) -> dict[str, Any]:
    """JSON Schema của model Pydantic, đã inline `$ref`/`$defs` và bỏ `title`.

    Dạng phẳng này tương thích rộng hơn giữa các nhà cung cấp LLM so với schema có `$defs`.
    """
    schema = model.model_json_schema()
    defs = schema.pop("$defs", {})

    def resolve(node: Any) -> Any:
        if isinstance(node, dict):
            if "$ref" in node:
                target = defs[node["$ref"].rsplit("/", 1)[-1]]
                extra = {k: v for k, v in node.items() if k != "$ref"}
                return resolve({**target, **extra})
            return {k: resolve(v) for k, v in node.items() if k != "title"}
        if isinstance(node, list):
            return [resolve(v) for v in node]
        return node

    return resolve(schema)


def validation_message(error: dict[str, Any]) -> str:
    """Diễn giải lỗi schema bằng tiếng Việt, không chép lại giá trị đầu vào."""
    messages = {
        "missing": "Thiếu trường bắt buộc.",
        "extra_forbidden": "Không được thêm trường ngoài schema.",
        "enum": "Giá trị phải thuộc danh sách enum trong schema.",
        "int_type": "Cần một số nguyên.",
        "int_parsing": "Không chuyển được giá trị thành số nguyên.",
        "string_type": "Cần một chuỗi văn bản.",
        "string_too_short": "Chuỗi ngắn hơn giới hạn tối thiểu trong schema.",
        "list_type": "Cần một danh sách.",
        "dict_type": "Cần một JSON object.",
        "greater_than_equal": "Giá trị nhỏ hơn giới hạn tối thiểu trong schema.",
        "less_than_equal": "Giá trị lớn hơn giới hạn tối đa trong schema.",
    }
    kind = error["type"]
    if kind == "value_error":
        return error["msg"].removeprefix("Value error, ")
    return messages.get(kind, f"Dữ liệu không hợp lệ (mã lỗi: {kind}).")

