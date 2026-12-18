"""OpenAI wire-format contract and UC1 integration without external API calls."""

import json
from types import SimpleNamespace

import httpx
import openai
import pytest
from openai.types.chat import ChatCompletion

from harness.llm import LLMConfigError, LLMError, Message, OpenAIClient, Pricing, ToolCall
from harness.llm.base import ToolArgumentsError
from harness.llm.openai import from_openai_response, to_openai_messages, to_openai_tools
from harness.llm.settings import create_llm_client, llm_configuration
from harness.schemas import ToolSpec


@pytest.fixture(autouse=True)
def clean_provider_env(monkeypatch, tmp_path):
    # Do not load a developer's real .env while exercising the web's default config.
    monkeypatch.chdir(tmp_path)
    for name in (
        "LLM_PROVIDER",
        "OPENAI_API_KEY",
        "OPENAI_MODEL",
        "OPENAI_REASONING_EFFORT",
        "OPENAI_EMBEDDING_MODEL",
        "OPENAI_DECISIONS_MODEL",
        "OPENAI_BASE_URL",
        "OPENAI_ORG_ID",
        "OPENAI_PROJECT_ID",
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_MODEL",
        "OPENROUTER_API_KEY",
        "OPENROUTER_MODEL",
    ):
        monkeypatch.delenv(name, raising=False)


def completion(*, calls=None, text="", reason="stop", refusal=None):
    return ChatCompletion.model_validate(
        {
            "id": "chatcmpl-test",
            "object": "chat.completion",
            "created": 1,
            "model": "gpt-4.1-mini",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": reason,
                    "message": {
                        "role": "assistant",
                        "content": text,
                        "refusal": refusal,
                        "tool_calls": calls or [],
                    },
                }
            ],
            "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
        }
    )


def function_call(name, arguments, call_id="call-1"):
    return {
        "id": call_id,
        "type": "function",
        "function": {
            "name": name,
            "arguments": json.dumps(arguments) if not isinstance(arguments, str) else arguments,
        },
    }


class StubSDK:
    def __init__(self, *responses):
        self.responses = iter(responses)
        self.requests = []
        self.chat = SimpleNamespace(completions=self)

    def create(self, **kwargs):
        self.requests.append(kwargs)
        response = next(self.responses)
        if isinstance(response, Exception):
            raise response
        return response


def test_messages_keep_tool_call_ids_and_unicode():
    messages = to_openai_messages(
        [
            Message("system", "Chỉ đọc repo"),
            Message("user", "Phân loại"),
            Message("assistant", "", [ToolCall("read-1", "read_file", {"path": "mã.py"})]),
            Message("tool", "Nội dung", tool_call_id="read-1"),
        ]
    )
    assert messages[0] == {"role": "system", "content": "Chỉ đọc repo"}
    assert messages[2]["content"] is None
    assert json.loads(messages[2]["tool_calls"][0]["function"]["arguments"]) == {"path": "mã.py"}
    assert messages[3] == {"role": "tool", "content": "Nội dung", "tool_call_id": "read-1"}
    with pytest.raises(LLMError, match="tool_call_id"):
        to_openai_messages([Message("tool", "result")])


def test_tools_keep_optional_harness_schema():
    schema = {"type": "object", "properties": {"path": {"type": "string"}}}
    tool = to_openai_tools([ToolSpec("read_file", "Read", schema)])[0]
    assert tool["type"] == "function"
    assert tool["function"]["parameters"] is schema
    assert tool["function"]["strict"] is False
    assert to_openai_tools(None) == []


def test_response_uses_real_sdk_types_and_usage():
    response = from_openai_response(
        completion(calls=[function_call("read_file", {"path": "a.py"})], reason="tool_calls"),
        pricing=Pricing(1_000_000, 1_000_000),
    )
    assert response.message.tool_calls == [ToolCall("call-1", "read_file", {"path": "a.py"})]
    assert response.usage.input_tokens == 100 and response.usage.output_tokens == 20
    assert response.cost_usd == 120


@pytest.mark.parametrize("raw", ["{partial", "[]", "null"])
def test_malformed_tool_arguments_fail_clearly(raw):
    with pytest.raises(LLMError):
        from_openai_response(completion(calls=[function_call("read_file", raw)]))


def test_length_with_tool_call_discards_even_valid_arguments():
    with pytest.raises(ToolArgumentsError) as exc:
        from_openai_response(
            completion(reason="length", calls=[function_call("submit_diagnose", {})])
        )
    assert exc.value.tool_name == "submit_diagnose"
    assert exc.value.usage.total == 120


@pytest.mark.parametrize(
    "reason,refusal", [("length", None), ("content_filter", None), ("stop", "refused")]
)
def test_incomplete_or_refused_response_is_not_a_ticket(reason, refusal):
    with pytest.raises(LLMError):
        from_openai_response(completion(reason=reason, refusal=refusal))


def test_empty_choices_and_missing_usage_fail_clearly():
    response = completion()
    response.choices = []
    with pytest.raises(LLMError, match="lựa chọn"):
        from_openai_response(response)
    response = completion()
    response.usage = None
    with pytest.raises(LLMError, match="token"):
        from_openai_response(response)


def test_client_sends_supported_chat_parameters():
    sdk = StubSDK(completion(text="ok"), completion(text="ok"), completion(text="ok"))
    client = OpenAIClient(model="gpt-4.1-mini", client=sdk, max_tokens=1024)
    read_spec = ToolSpec("read_file", "Read", {"type": "object"})
    submit_spec = ToolSpec("submit_ticket", "Submit", {"type": "object"})
    client.complete([Message("user", "hi")], [read_spec])
    first = sdk.requests[0]
    assert first["model"] == "gpt-4.1-mini"
    assert first["max_completion_tokens"] == 1024 and first["store"] is False
    assert first["parallel_tool_calls"] is False
    assert first["tool_choice"] == "required"
    assert "temperature" not in first and "max_tokens" not in first
    assert "reasoning_effort" not in first
    client.complete([Message("user", "hi")], [read_spec, submit_spec])
    assert "tool_choice" not in sdk.requests[1]
    client.complete([Message("user", "hi")])
    assert "tools" not in sdk.requests[2] and "parallel_tool_calls" not in sdk.requests[2]
    assert "tool_choice" not in sdk.requests[2]


def test_openai_never_sends_openrouter_reasoning_details():
    msg = Message("assistant", "ok", reasoning_details=[{"type": "reasoning.text", "text": "x"}])
    payload = to_openai_messages([msg])
    assert "reasoning_details" not in payload[0]
    openrouter_payload = to_openai_messages([msg], include_reasoning_details=True)
    assert openrouter_payload[0]["reasoning_details"] == [{"type": "reasoning.text", "text": "x"}]


def test_malformed_json_reports_safe_parse_location():
    with pytest.raises(ToolArgumentsError) as exc:
        from_openai_response(
            completion(calls=[function_call("apply_patch", '{"content": "sk-secret-unclosed')])
        )
    assert "dòng 1" in str(exc.value)
    assert "sk-secret-unclosed" not in str(exc.value)


def test_configuration_requires_key_and_explicit_model(monkeypatch):
    with pytest.raises(LLMConfigError, match="OPENAI_API_KEY"):
        OpenAIClient(model="gpt-4.1-mini")
    with pytest.raises(LLMConfigError, match="OPENAI_MODEL"):
        OpenAIClient(client=StubSDK())
    monkeypatch.setenv("OPENAI_MODEL", "gpt-4.1-mini")
    assert OpenAIClient(client=StubSDK()).model == "gpt-4.1-mini"


@pytest.mark.parametrize("model", ["gpt-6-luna", "gpt-6-sol", "gpt-6-luna-2026-09-22"])
def test_gpt6_chat_tools_disable_reasoning_only_when_tools_are_present(model):
    sdk = StubSDK(completion(text="ok"), completion(text="ok"))
    client = OpenAIClient(model=model, client=sdk)
    client.complete([Message("user", "hi")], [ToolSpec("read_file", "Read", {"type": "object"})])
    assert sdk.requests[0]["reasoning_effort"] == "none"
    client.complete([Message("user", "hi")])
    assert "reasoning_effort" not in sdk.requests[1]


@pytest.mark.parametrize("model", ["gpt-6.1-sol", "gpt-6-astra", "gpt-6-luna-custom"])
def test_reasoning_compatibility_is_not_guessed_for_other_models(model):
    sdk = StubSDK(completion(text="ok"))
    client = OpenAIClient(model=model, client=sdk)
    client.complete([Message("user", "hi")], [ToolSpec("read_file", "Read", {"type": "object"})])
    assert "reasoning_effort" not in sdk.requests[0]


@pytest.mark.parametrize(
    "code,param,hint",
    [
        ("unsupported_value", "reasoning_effort", "reasoning_effort"),
        ("unsupported_value", "model", "OPENAI_MODEL"),
        ("invalid_function_parameters", "tools[0].function.parameters", "schema tools"),
        ("context_length_exceeded", "messages", "giới hạn ngữ cảnh"),
        ("unknown", "private-provider-secret", "Request không hợp lệ"),
    ],
)
def test_bad_request_reports_safe_actionable_hints(code, param, hint):
    response = httpx.Response(400, request=httpx.Request("POST", "https://api.openai.com/v1"))
    error = openai.BadRequestError(
        "private-provider-secret",
        response=response,
        body={"code": code, "param": param, "message": "private-provider-secret"},
    )
    client = OpenAIClient(model="gpt-6-luna", client=StubSDK(error))
    with pytest.raises(LLMError, match="HTTP 400") as raised:
        client.complete([Message("user", "issue")])
    assert hint in str(raised.value)
    assert "private-provider-secret" not in str(raised.value)


def test_configuration_defaults_to_openai(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "private-openai-value")
    monkeypatch.setenv("OPENAI_MODEL", "gpt-4.1-mini")
    assert llm_configuration() == {"provider": "openai", "model": "gpt-4.1-mini", "ready": True}
    assert "private-openai-value" not in json.dumps(llm_configuration())
    monkeypatch.delenv("OPENAI_API_KEY")
    assert llm_configuration()["ready"] is False


def test_factory_uses_openai(monkeypatch):
    sentinel = object()
    monkeypatch.setattr("harness.llm.settings.OpenAIClient", lambda **kwargs: sentinel)
    assert create_llm_client(timeout=12) is sentinel


def test_api_errors_do_not_echo_provider_credentials():
    request = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
    response = httpx.Response(401, request=request)
    error = openai.AuthenticationError("secret-credential-value", response=response, body={})
    client = OpenAIClient(model="gpt-4.1-mini", client=StubSDK(error))
    with pytest.raises(LLMError, match="OPENAI_API_KEY") as raised:
        client.complete([Message("user", "issue")])
    assert "secret-credential-value" not in str(raised.value)


def test_dotenv_overrides_stale_shell_without_mutating_environment(monkeypatch, tmp_path):
    pytest.importorskip("dotenv")
    monkeypatch.setenv("OPENAI_API_KEY", "stale-shell-key")
    monkeypatch.setenv("OPENAI_MODEL", "stale-shell-model")
    env_file = tmp_path / ".env"
    # Windows editors can write BOM and CRLF; literal credentials must not interpolate.
    env_file.write_bytes(
        'OPENAI_API_KEY="file-key-${UNCHANGED}"\r\nOPENAI_MODEL=file-model\r\n'.encode("utf-8-sig")
    )
    monkeypatch.setenv("UNCHANGED", "must-not-expand")
    captured = {}

    def factory(**kwargs):
        captured.update(kwargs)
        return object()

    monkeypatch.setattr("harness.llm.settings.OpenAIClient", factory)
    create_llm_client(env_file=env_file, timeout=12)
    assert captured == {
        "api_key": "file-key-${UNCHANGED}",
        "model": "file-model",
        "timeout": 12,
    }
    assert llm_configuration(env_file=env_file) == {
        "provider": "openai",
        "model": "file-model",
        "ready": True,
    }
    import os

    assert os.environ["OPENAI_API_KEY"] == "stale-shell-key"
    assert os.environ["OPENAI_MODEL"] == "stale-shell-model"


@pytest.mark.parametrize("blank", ["OPENAI_API_KEY", "OPENAI_MODEL"])
def test_blank_dotenv_value_does_not_reuse_stale_shell(monkeypatch, tmp_path, blank):
    pytest.importorskip("dotenv")
    monkeypatch.setenv("OPENAI_API_KEY", "stale-shell-key")
    monkeypatch.setenv("OPENAI_MODEL", "stale-shell-model")
    env_file = tmp_path / ".env"
    env_file.write_text(f"{blank}=\n")
    assert llm_configuration(env_file=env_file)["ready"] is False
    with pytest.raises(LLMConfigError, match=blank):
        create_llm_client(env_file=env_file)


def test_missing_dotenv_keeps_shell_configuration(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "shell-key")
    monkeypatch.setenv("OPENAI_MODEL", "shell-model")
    env_file = tmp_path / "absent.env"
    assert llm_configuration(env_file=env_file) == {
        "provider": "openai",
        "model": "shell-model",
        "ready": True,
    }


@pytest.mark.parametrize(
    "exception,status", [(openai.PermissionDeniedError, 403), (openai.NotFoundError, 404)]
)
def test_model_permission_errors_are_distinct_and_safe(exception, status):
    response = httpx.Response(status, request=httpx.Request("POST", "https://api.openai.com/v1"))
    error = exception("private-provider-error", response=response, body={})
    client = OpenAIClient(model="test-model", client=StubSDK(error))
    with pytest.raises(LLMError, match=f"HTTP {status}") as raised:
        client.complete([Message("user", "issue")])
    assert "private-provider-error" not in str(raised.value)


@pytest.mark.parametrize("stale", ["key", "endpoint", "org", "project", "all"])
@pytest.mark.parametrize("model", ["file-test-model", "gpt-6-luna"])
def test_real_sdk_web_uses_dotenv_and_official_endpoint_despite_stale_shell(
    monkeypatch, tmp_path, uc1_repo, stale, model
):
    pytest.importorskip("fastapi")
    pytest.importorskip("dotenv")
    from apps.web.app import create_app
    from fastapi.testclient import TestClient

    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text(f"OPENAI_API_KEY=file-only-test-key\nOPENAI_MODEL={model}\n")
    monkeypatch.setenv("OPENAI_API_KEY", "file-only-test-key")
    monkeypatch.setenv("OPENAI_MODEL", "stale-shell-model")
    for name, (scenario, value) in {
        "OPENAI_API_KEY": ("key", "stale-shell-key"),
        "OPENAI_BASE_URL": ("endpoint", "https://wrong-endpoint.invalid/v1"),
        "OPENAI_ORG_ID": ("org", "wrong-org"),
        "OPENAI_PROJECT_ID": ("project", "wrong-project"),
    }.items():
        if stale in (scenario, "all"):
            monkeypatch.setenv(name, value)
    requests = []
    replies = iter(
        [
            completion(
                calls=[function_call("read_file", {"path": "shop/cart.py"})], reason="tool_calls"
            ),
            completion(
                calls=[
                    function_call(
                        "submit_ticket",
                        {"ticket": {
                            "type": "bug",
                            "priority": "P2",
                            "priority_reason": "Empty cart crashes",
                            "affected_files": ["shop/cart.py"],
                            "acceptance_criteria": ["Empty cart returns zero"],
                            "reproduction_steps": ["Call total([])"],
                        }},
                    )
                ],
                reason="tool_calls",
            ),
        ]
    )

    def respond(request):
        requests.append(request)
        valid = (
            request.url.host == "api.openai.com"
            and request.headers.get("authorization") == "Bearer file-only-test-key"
            and not request.headers.get("openai-organization")
            and not request.headers.get("openai-project")
        )
        if not valid:
            return httpx.Response(
                401, json={"error": {"message": "fixture rejected configuration"}}
            )
        payload = json.loads(request.content)
        if model == "gpt-6-luna" and payload.get("reasoning_effort") != "none":
            return httpx.Response(
                400,
                json={
                    "error": {
                        "message": "Tools require reasoning_effort none in Chat Completions",
                        "param": "reasoning_effort",
                        "code": "unsupported_value",
                    }
                },
            )
        return httpx.Response(200, json=next(replies).model_dump(mode="json"))

    # Real SDK serialization and HTTP transport, intercepted before any network access.
    real_sdk = openai.OpenAI
    real_async_sdk = openai.AsyncOpenAI
    clients = []

    def sdk_factory(**kwargs):
        client = real_sdk(
            http_client=httpx.Client(transport=httpx.MockTransport(respond)), **kwargs
        )
        clients.append(client)
        return client

    def async_sdk_factory(**kwargs):
        return real_async_sdk(
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond)), **kwargs
        )

    monkeypatch.setattr(openai, "OpenAI", sdk_factory)
    monkeypatch.setattr(openai, "AsyncOpenAI", async_sdk_factory)
    try:
        with TestClient(create_app(repository=uc1_repo, traces_dir=tmp_path / "traces")) as browser:
            config = browser.get("/api/config").json()
            response = browser.post("/api/chat", json={"message": "total([]) crashes"})
        result = json.loads(response.text.split("event: result\ndata: ")[-1].strip())
        assert result["status"] == "handoff" and result["route"] == "fix"
        assert config["model"] == model and config["ready"] is True
        assert len(requests) == 2
        for request in requests:
            assert request.url.path == "/v1/chat/completions"
            assert json.loads(request.content)["model"] == model
        public = response.text + json.dumps(config)
        public += "".join(path.read_text() for path in (tmp_path / "traces").glob("*.jsonl"))
        assert "file-only-test-key" not in public and "stale-shell-key" not in public
    finally:
        for client in clients:
            client.close()


@pytest.mark.parametrize("repair", [False, True])
def test_web_live_openai_runs_read_file_then_validated_ticket(
    monkeypatch, tmp_path, uc1_repo, repair
):
    pytest.importorskip("fastapi")
    from apps.web.app import create_app
    from fastapi.testclient import TestClient

    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "not-a-real-api-key")
    monkeypatch.setenv("OPENAI_MODEL", "gpt-4.1-mini")
    ticket = {
        "type": "bug",
        "priority": "P1",
        "priority_reason": "Empty cart crashes",
        "summary": "total([]) divides by zero; sk-proj-not-a-real-openai-token-123456789",
        "affected_files": ["shop/cart.py"],
        "reproduction_steps": ["Call total([])"],
        "acceptance_criteria": ["total([]) returns 0"],
    }
    responses = [
        completion(
            calls=[function_call("read_file", {"path": "shop/cart.py"}, "read-1")],
            reason="tool_calls",
        ),
    ]
    if repair:
        responses.append(
            completion(
                calls=[function_call("submit_ticket", {"type": "wrong"}, "bad-submit")],
                reason="tool_calls",
            )
        )
    responses.append(
        completion(
            calls=[function_call("submit_ticket", {"ticket": ticket}, "submit-1")],
            reason="tool_calls",
        )
    )
    sdk = StubSDK(*responses)
    monkeypatch.setattr(
        "harness.llm.settings.OpenAIClient",
        lambda **kw: OpenAIClient(model="gpt-4.1-mini", client=sdk),
    )
    with TestClient(create_app(repository=uc1_repo, traces_dir=tmp_path / "traces")) as browser:
        config = browser.get("/api/config").json()
        assert config["model"] == "gpt-4.1-mini" and config["ready"] is True
        assert "not-a-real-api-key" not in json.dumps(config)
        response = browser.post(
            "/api/chat",
            json={
                "message": (
                    "total([]) crashes in shop/cart.py\n"
                    "OPENAI_API_KEY=sk-proj-not-a-real-openai-token-123456789"
                ),
            },
        )
    assert response.status_code == 200
    frame = response.text.split("event: result\ndata: ")[-1].strip()
    result = json.loads(frame)
    assert result["route"] == "fix" and result["status"] == "handoff"
    assert result["ticket"]["affected_files"] == ["shop/cart.py"]
    assert "not-a-real-openai-token" not in response.text
    assert "not-a-real-openai-token" not in json.dumps(sdk.requests[0])
    second_messages = sdk.requests[1]["messages"]
    assert any(message.get("tool_call_id") == "read-1" for message in second_messages)
    assert result["totals"]["llm_calls"] == (3 if repair else 2)
    if repair:
        assert any(
            message.get("tool_call_id") == "bad-submit"
            and "submit_ticket" in message["content"]
            for message in sdk.requests[-1]["messages"]
        )


def test_live_cli_keeps_repo_read_only_and_reports_trace(monkeypatch, tmp_path, capsys):
    from harness import live_triage
    from harness.llm import FakeLLM, reply_tools, tool_call

    repository = tmp_path / "repo"
    repository.mkdir()
    source = "def total(prices):\n    return sum(prices) / len(prices)\n"
    (repository / "cart.py").write_text(source)
    llm = FakeLLM(
        [
            reply_tools(tool_call("read_file", path="cart.py")),
            reply_tools(
                tool_call(
                    "submit_ticket",
                    type="bug",
                    priority="P1",
                    priority_reason="Empty cart crashes",
                    affected_files=["cart.py"],
                    acceptance_criteria=["total([]) returns 0"],
                    reproduction_steps=["Call total([])"],
                )
            ),
        ]
    )
    monkeypatch.setattr(live_triage, "create_llm_client", lambda: llm)
    issue_path = tmp_path / "issue.json"
    secret = "sk-proj-fake-cli-credential-1234567890"
    issue_path.write_text(json.dumps({"title": f"total([]) crashes in cart.py {secret}"}))
    code = live_triage.main(
        [
            "--repo",
            str(repository),
            "--issue",
            str(issue_path),
            "--traces",
            str(tmp_path / "traces"),
        ]
    )
    report = json.loads(capsys.readouterr().out)
    assert code == 0 and report["route"] == "fix"
    assert report["ticket"]["affected_files"] == ["cart.py"]
    assert report["trace_path"].endswith(".jsonl")
    assert (repository / "cart.py").read_text() == source
    from pathlib import Path

    assert secret not in Path(report["trace_path"]).read_text()


def test_openai_cached_input_is_reported_separately():
    from openai.types.completion_usage import PromptTokensDetails

    sdk = completion(text="done")
    sdk.usage.prompt_tokens_details = PromptTokensDetails(cached_tokens=80)
    response = from_openai_response(sdk)
    assert response.usage.cached_input_tokens == 80
    assert response.usage.input_tokens == 100
    assert response.usage.total == 120


def test_gpt6_luna_with_reasoning_uses_responses_api_and_parses_tools():
    from harness.llm.base import OutputLimitError

    captured: list[dict] = []
    replies = iter(
        [
            SimpleNamespace(
                status="completed",
                output=[
                    SimpleNamespace(
                        type="function_call",
                        call_id="call_1",
                        name="read_file",
                        arguments='{"path": "shop/cart.py"}',
                    )
                ],
                usage=SimpleNamespace(
                    input_tokens=150,
                    output_tokens=30,
                    input_tokens_details=SimpleNamespace(cached_tokens=50),
                ),
            ),
            SimpleNamespace(
                status="incomplete",
                incomplete_details=SimpleNamespace(reason="max_output_tokens"),
                output=[],
                usage=SimpleNamespace(
                    input_tokens=200,
                    output_tokens=4096,
                    input_tokens_details=SimpleNamespace(cached_tokens=0),
                ),
            ),
        ]
    )

    class StubResponsesSDK:
        def __init__(self):
            self.responses = SimpleNamespace(create=self._create)

        def _create(self, **kwargs):
            captured.append(kwargs)
            return next(replies)

    client = OpenAIClient(
        model="gpt-6-luna", reasoning_effort="low", client=StubResponsesSDK()
    )
    out = client.complete(
        [
            Message("system", "Chỉ đọc repo"),
            Message("user", "Xem cart.py"),
        ],
        [ToolSpec("read_file", "Read file", {"type": "object"})],
    )
    assert captured[0]["model"] == "gpt-6-luna"
    assert captured[0]["reasoning"] == {"effort": "low"}
    assert captured[0]["instructions"] == "Chỉ đọc repo"
    assert captured[0]["tool_choice"] == "required"
    assert out.message.tool_calls == [ToolCall("call_1", "read_file", {"path": "shop/cart.py"})]
    assert out.usage.cached_input_tokens == 50

    with pytest.raises(OutputLimitError):
        client.complete([Message("user", "too long")])


def test_gpt6_luna_700k_context_window_and_dotenv_reasoning_effort(monkeypatch, tmp_path):
    pytest.importorskip("dotenv")
    from harness.llm.budgets import (
        model_compact_limit,
        model_context_window,
        model_input_limit,
        model_loop_budget,
    )
    from harness.workflows.bugfix import BugfixLimits

    assert model_context_window("gpt-6-luna") == 1_000_000
    assert model_compact_limit("gpt-6-luna") == 600_000
    assert model_input_limit("gpt-6-luna", 32_000) == 958_000
    limits = BugfixLimits.for_model("gpt-6-luna")
    assert limits.context_window_tokens == 1_000_000
    assert limits.max_tokens == model_loop_budget("gpt-6-luna") == 2_000_000

    env_file = tmp_path / ".env"
    env_file.write_text(
        "LLM_PROVIDER=openai\nOPENAI_API_KEY=test-key\nOPENAI_MODEL=gpt-6-luna\n"
        "OPENAI_REASONING_EFFORT=low\n",
        encoding="utf-8",
    )
    client = create_llm_client(env_file=env_file)
    assert client.model == "gpt-6-luna"
    assert client.reasoning_effort == "low"
    assert client._uses_responses_api is True
