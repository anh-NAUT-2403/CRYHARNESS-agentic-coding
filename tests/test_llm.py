import anthropic
import httpx
import pytest
from anthropic.types import Message as AMessage
from anthropic.types import TextBlock, ToolUseBlock
from anthropic.types import Usage as AUsage

from harness.llm import (
    AnthropicClient,
    FakeLLM,
    FakeLLMExhausted,
    LLMConfigError,
    LLMError,
    Message,
    Pricing,
    ToolCall,
    Usage,
    reply,
    reply_tools,
    tool_call,
)
from harness.llm.anthropic import (
    from_anthropic_response,
    to_anthropic_messages,
    to_anthropic_tools,
)
from harness.schemas import ToolSpec

# --- FakeLLM -------------------------------------------------------------------------------


def test_fake_follows_script_and_records_calls():
    llm = FakeLLM([reply("one"), reply_tools(tool_call("read_file", path="a.py"))])
    first = llm.complete([Message("user", "hi")])
    second = llm.complete([Message("user", "again")], tools=[ToolSpec("t", "d", {})])
    assert first.message.content == "one"
    assert second.message.tool_calls[0].name == "read_file"
    assert second.message.tool_calls[0].arguments == {"path": "a.py"}
    assert len(llm.calls) == 2 and llm.calls[1].tools[0].name == "t"
    assert llm.remaining == 0


def test_fake_exhausted_raises():
    llm = FakeLLM([reply("only")])
    llm.complete([])
    with pytest.raises(FakeLLMExhausted):
        llm.complete([])


def test_fake_callable_script_item_sees_messages():
    llm = FakeLLM([lambda msgs: reply(f"saw {len(msgs)}")])
    assert llm.complete([Message("user", "a"), Message("user", "b")]).message.content == "saw 2"


def test_fake_cost_from_pricing():
    llm = FakeLLM([reply("x", Usage(1_000_000, 500_000))], pricing=Pricing(3.0, 15.0))
    assert llm.complete([]).cost_usd == pytest.approx(3.0 + 7.5)


def test_tool_call_ids_unique():
    assert tool_call("a").id != tool_call("a").id
    assert tool_call("a", "fixed").id == "fixed"


def test_usage_arithmetic():
    assert (Usage(1, 2) + Usage(3, 4)) == Usage(4, 6) and Usage(4, 6).total == 10


# --- chuyển đổi sang định dạng Anthropic ---------------------------------------------------


def test_to_anthropic_messages_roundtrip_shape():
    msgs = [
        Message("system", "be careful"),
        Message("user", "triage this"),
        Message(
            "assistant",
            "looking",
            [ToolCall("t1", "read_file", {"path": "a.py"}), ToolCall("t2", "list_dir", {})],
        ),
        Message("tool", "file body", tool_call_id="t1"),
        Message("tool", "dir body", tool_call_id="t2"),
        Message("assistant", "done"),
        Message("user", "nudge"),
    ]
    system, out = to_anthropic_messages(msgs)
    assert system == "be careful"
    assert [m["role"] for m in out] == ["user", "assistant", "user", "assistant", "user"]
    assert out[1]["content"][0] == {"type": "text", "text": "looking"}
    assert [b["type"] for b in out[1]["content"]] == ["text", "tool_use", "tool_use"]
    # hai tool result liên tiếp gộp vào một message user, đúng thứ tự
    assert [b["tool_use_id"] for b in out[2]["content"]] == ["t1", "t2"]
    assert all(b["type"] == "tool_result" for b in out[2]["content"])


def test_user_text_after_tool_results_is_not_merged_into_results():
    _, out = to_anthropic_messages(
        [
            Message("assistant", "", [ToolCall("t1", "x", {})]),
            Message("tool", "r", tool_call_id="t1"),
            Message("user", "next"),
        ]
    )
    assert [b["type"] for b in out[1]["content"]] == ["tool_result", "text"]


def test_empty_assistant_message_gets_placeholder():
    _, out = to_anthropic_messages([Message("user", "q"), Message("assistant", "")])
    assert out[1]["content"] == [{"type": "text", "text": "(empty)"}]


def test_to_anthropic_tools():
    spec = ToolSpec("read_file", "Read", {"type": "object", "properties": {}})
    assert to_anthropic_tools([spec]) == [
        {"name": "read_file", "description": "Read", "input_schema": spec.input_schema}
    ]
    assert to_anthropic_tools(None) == []


def _sdk_message(content, stop="tool_use"):
    return AMessage(
        id="msg_1",
        type="message",
        role="assistant",
        model="m",
        content=content,
        stop_reason=stop,
        stop_sequence=None,
        usage=AUsage(input_tokens=10, output_tokens=5),
    )


def test_from_anthropic_response_parses_real_sdk_types():
    sdk = _sdk_message(
        [
            TextBlock(type="text", text="I will read it. "),
            ToolUseBlock(type="tool_use", id="tu_1", name="read_file", input={"path": "a.py"}),
        ]
    )
    resp = from_anthropic_response(sdk, Pricing(1_000_000, 1_000_000))
    assert resp.message.content == "I will read it. "
    assert resp.message.tool_calls == [ToolCall("tu_1", "read_file", {"path": "a.py"})]
    assert resp.usage == Usage(10, 5) and resp.stop_reason == "tool_use"
    assert resp.cost_usd == pytest.approx(15.0)


# --- AnthropicClient với client giả ---------------------------------------------------------


class _StubMessages:
    def __init__(self, result):
        self.result, self.kwargs = result, None

    def create(self, **kwargs):
        self.kwargs = kwargs
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


class _StubClient:
    def __init__(self, result):
        self.messages = _StubMessages(result)

    def with_options(self, **kwargs):
        self.options = kwargs
        return self


def test_client_sends_expected_request():
    stub = _StubClient(_sdk_message([TextBlock(type="text", text="ok")], "end_turn"))
    llm = AnthropicClient(model="m1", max_tokens=100, client=stub)
    spec = ToolSpec("t", "d", {"type": "object"})
    resp = llm.complete([Message("system", "sys"), Message("user", "hi")], [spec])
    kw = stub.messages.kwargs
    assert (
        kw["model"] == "m1"
        and kw["max_tokens"] == 100
        and kw["system"]
        == [{"type": "text", "text": "sys", "cache_control": {"type": "ephemeral"}}]
    )
    assert kw["messages"] == [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]
    assert kw["tools"][0]["name"] == "t"
    assert resp.message.content == "ok" and resp.cost_usd is None


def test_client_omits_empty_system_and_tools():
    stub = _StubClient(_sdk_message([TextBlock(type="text", text="ok")], "end_turn"))
    AnthropicClient(model="m", client=stub).complete([Message("user", "hi")])
    assert "system" not in stub.messages.kwargs and "tools" not in stub.messages.kwargs


def test_client_wraps_api_errors():
    req = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    err = anthropic.APIConnectionError(request=req)
    llm = AnthropicClient(model="m", client=_StubClient(err))
    with pytest.raises(LLMError, match="APIConnectionError"):
        llm.complete([Message("user", "hi")])


def test_client_uses_per_call_timeout_without_sdk_retries():
    stub = _StubClient(_sdk_message([TextBlock(type="text", text="ok")], "end_turn"))
    llm = AnthropicClient(model="m", client=stub)
    assert (
        llm.complete_with_timeout([Message("user", "hi")], timeout_seconds=0.25).message.content
        == "ok"
    )
    assert stub.options == {"timeout": 0.25, "max_retries": 0}


@pytest.mark.parametrize("timeout", [0, -1, float("nan"), float("inf")])
def test_client_rejects_invalid_per_call_timeout(timeout):
    stub = _StubClient(None)
    with pytest.raises(ValueError, match="timeout_seconds"):
        AnthropicClient(model="m", client=stub).complete_with_timeout([], timeout_seconds=timeout)
    assert stub.messages.kwargs is None


def test_missing_api_key_is_clear_error(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(LLMConfigError, match="ANTHROPIC_API_KEY"):
        AnthropicClient(model="m")


def test_model_must_be_chosen_explicitly(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_MODEL", raising=False)
    stub = _StubClient(_sdk_message([TextBlock(type="text", text="ok")], "end_turn"))
    with pytest.raises(LLMConfigError, match="ANTHROPIC_MODEL"):
        AnthropicClient(client=stub)
    monkeypatch.setenv("ANTHROPIC_MODEL", "from-env")
    assert AnthropicClient(client=stub).model == "from-env"


def test_anthropic_cached_input_remains_in_usage_total():
    sdk = _sdk_message([TextBlock(type="text", text="done")])
    sdk.usage = AUsage(
        input_tokens=10, output_tokens=5, cache_read_input_tokens=80, cache_creation_input_tokens=20
    )
    response = from_anthropic_response(sdk)
    assert response.usage == Usage(110, 5, 80)
    assert response.usage.total == 115
