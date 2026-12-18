"""Đọc prompt của harness từ các tệp đi kèm package."""

from pathlib import Path

import yaml


def read_prompt(name: str) -> str:
    text = (Path(__file__).parent / name).read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"Prompt {name} đang trống")
    return text


def load_messages(name: str) -> dict[str, str]:
    try:
        messages = yaml.safe_load(read_prompt(name))
    except yaml.YAMLError as exc:
        raise ValueError(f"Prompt {name} có YAML không hợp lệ") from exc
    if not isinstance(messages, dict) or not all(
        isinstance(key, str) and isinstance(value, str) and value.strip()
        for key, value in messages.items()
    ):
        raise ValueError(f"Prompt {name} cần chứa các mục văn bản")
    return messages
