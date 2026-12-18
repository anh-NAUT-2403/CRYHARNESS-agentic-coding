"""Describe the messages and input token sources for one model request."""

import json
from dataclasses import asdict, dataclass

from harness.llm.base import Message
from harness.schemas.tooling import ToolSpec

FILE_TOOLS = {"read_file", "search_code", "list_dir", "rag_search"}


@dataclass(frozen=True)
class ContextSources:
    """Character counts for known parts of the initial system and user messages."""

    chat: int = 0
    files: int = 0
    skill: int = 0


def _serialized_size(messages, tools) -> int:
    return len(json.dumps([asdict(m) for m in messages], ensure_ascii=False)) + len(
        json.dumps([asdict(t) for t in tools or []], ensure_ascii=False)
    )


def estimate_tokens(messages, tools) -> int:
    return int(_serialized_size(messages, tools) / 3.5) + 1


def context_contents(messages: list[Message], tools: list[ToolSpec] | None) -> dict:
    calls = {call.id: call for message in messages for call in message.tool_calls}
    items = []
    for message in messages:
        item = {"role": message.role, "chars": len(message.content)}
        if message.tool_calls:
            item["calls"] = [call.name for call in message.tool_calls]
        call = calls.get(message.tool_call_id)
        if call is not None:
            item["tool"] = call.name
            path = call.arguments.get("path")
            if call.name in FILE_TOOLS | {"list_dir"} and isinstance(path, str):
                item["path"] = path
        items.append(item)
    return {"messages": items, "tools": [tool.name for tool in tools or []]}


def context_breakdown(
    messages: list[Message],
    tools: list[ToolSpec] | None,
    input_tokens: int,
    sources: ContextSources,
) -> dict[str, int]:
    system_size = sum(len(message.content) for message in messages if message.role == "system")
    skill_size = min(sources.skill, system_size)
    task_size = len(next((message.content for message in messages if message.role == "user"), ""))
    chat_size = min(sources.chat, task_size)
    file_call_ids = {
        call.id for message in messages for call in message.tool_calls if call.name in FILE_TOOLS
    }
    file_size = min(sources.files, task_size - chat_size) + sum(
        len(message.content)
        for message in messages
        if message.role == "tool" and message.tool_call_id in file_call_ids
    )
    size = _serialized_size(messages, tools)
    total = input_tokens or (int(size / 3.5) + 1)
    weights = {
        "files": file_size,
        "chat": chat_size,
        "system_prompt": system_size - skill_size,
        "skill": skill_size,
    }
    # Use reported input usage for the total and character shares for attribution.
    tokens = {name: total * count // size for name, count in weights.items()}
    tokens["other"] = total - sum(tokens.values())
    return tokens
