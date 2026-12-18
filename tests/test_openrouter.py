"""OpenRouter configuration, credential isolation and UC1 through the real SDK offline."""

import json
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import httpx
import openai
import pytest

from harness.llm import LLMConfigError, LLMError, Message, OpenAIClient, OpenRouterClient
from harness.llm.base import LLMTimeoutError
from harness.llm.settings import create_llm_client, llm_configuration
from harness.schemas import ToolSpec


@pytest.fixture(autouse=True)
def isolated_configuration(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    for name in (
        "LLM_PROVIDER",
        "OPENAI_API_KEY",
        "OPENAI_MODEL",
        "OPENROUTER_API_KEY",
        "OPENROUTER_MODEL",
        "OPENAI_BASE_URL",
        "OPENAI_ORG_ID",
        "OPENAI_PROJECT_ID",
    ):
        monkeypatch.delenv(name, raising=False)


def reply(tool=None, arguments=None):
    message = {"role": "assistant", "content": "ok"}
    if tool:
        message.update(
            content=None,
            tool_calls=[
                {
                    "id": "call-" + tool,
                    "type": "function",
                    "function": {"name": tool, "arguments": json.dumps(arguments)},
                }
            ],
        )
    return {
        "id": "generation-fixture",
        "object": "chat.completion",
        "created": 1,
        "model": "openai/gpt-6-luna",
        "choices": [
            {"index": 0, "finish_reason": "tool_calls" if tool else "stop", "message": message}
        ],
        "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30},
    }


@pytest.fixture(autouse=True)
def instant_endpoint_retries(monkeypatch):
    monkeypatch.setattr("harness.llm.openrouter.ENDPOINT_RETRY_DELAYS", (0.0, 0.0))
    monkeypatch.setattr("harness.llm.openrouter.RATE_LIMIT_RETRY_DELAYS", (0.0, 0.0, 0.0))


@pytest.fixture
def gateway(monkeypatch):
    requests, clients, responses = [], [], deque()
    real_sdk = openai.OpenAI
    real_async_sdk = openai.AsyncOpenAI

    def respond(request):
        requests.append(request)
        response = responses.popleft()
        if isinstance(response, httpx.TransportError):
            raise response
        status, payload = response
        return httpx.Response(status, json=payload)

    def factory(**kwargs):
        client = real_sdk(
            http_client=httpx.Client(transport=httpx.MockTransport(respond)), **kwargs
        )
        clients.append(client)
        return client

    def async_factory(**kwargs):
        return real_async_sdk(
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond)), **kwargs
        )

    monkeypatch.setattr(openai, "OpenAI", factory)
    monkeypatch.setattr(openai, "AsyncOpenAI", async_factory)
    yield SimpleNamespace(requests=requests, responses=responses)
    for client in clients:
        client.close()


def test_workflow_deadline_overrides_sdk_timeout_per_call(gateway):
    gateway.responses.extend([(200, reply()), (200, reply()), httpx.ReadTimeout("slow gateway")])
    client = OpenRouterClient(api_key="router-fixture-key", model="openai/gpt-6-luna", timeout=30)
    messages = [Message("user", "Prepare an edit")]

    client.complete_with_timeout(messages, timeout_seconds=180)
    client.complete(messages)
    with pytest.raises(LLMTimeoutError, match="OpenRouter"):
        client.complete_with_timeout(messages, timeout_seconds=60)

    assert [request.extensions["timeout"]["read"] for request in gateway.requests] == [180, 30, 60]


@pytest.mark.parametrize("provider", ["openai", "openrouter"])
def test_provider_selects_its_own_credentials_and_fixed_endpoint(monkeypatch, gateway, provider):
    monkeypatch.setenv("LLM_PROVIDER", provider)
    monkeypatch.setenv("OPENAI_API_KEY", "openai-fixture-key")
    monkeypatch.setenv("OPENAI_MODEL", "gpt-4.1-mini")
    monkeypatch.setenv("OPENROUTER_API_KEY", "router-fixture-key")
    monkeypatch.setenv("OPENROUTER_MODEL", "openai/gpt-6-luna")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://wrong.invalid/v1")
    monkeypatch.setenv("OPENAI_ORG_ID", "stale-org")
    monkeypatch.setenv("OPENAI_PROJECT_ID", "stale-project")
    gateway.responses.append((200, reply()))
    client = create_llm_client()
    assert type(client) is (OpenAIClient if provider == "openai" else OpenRouterClient)
    client.complete([Message("user", "hi")])
    request = gateway.requests[0]
    expected_url = (
        "https://api.openai.com/v1/chat/completions"
        if provider == "openai"
        else "https://openrouter.ai/api/v1/chat/completions"
    )
    assert str(request.url) == expected_url
    expected_key = "openai-fixture-key" if provider == "openai" else "router-fixture-key"
    assert request.headers["authorization"] == "Bearer " + expected_key
    assert not request.headers.get("openai-organization")
    assert not request.headers.get("openai-project")
    payload = json.loads(request.content)
    assert payload["model"] == ("gpt-4.1-mini" if provider == "openai" else "openai/gpt-6-luna")
    assert llm_configuration()["provider"] == provider


def test_example_config_selects_deepseek_for_feature_requests(tmp_path, gateway):
    pytest.importorskip("dotenv")
    template = Path(__file__).resolve().parents[1] / ".env.example"
    env_file = tmp_path / ".env"
    env_file.write_text(
        template.read_text(encoding="utf-8").replace(
            "OPENROUTER_API_KEY=", "OPENROUTER_API_KEY=router-fixture-key"
        ),
        encoding="utf-8",
    )
    gateway.responses.append((200, reply()))
    client = create_llm_client(env_file=env_file)
    assert isinstance(client, OpenRouterClient) and client.is_deepseek_flash_1214
    assert client.provider_only == ["fireworks", "together", "deepinfra"]
    assert client.reasoning_effort == "low"
    client.complete(
        [Message("user", "Plan the feature")],
        [ToolSpec("submit_feature_plan", "Submit plan", {"type": "object"})],
    )
    payload = json.loads(gateway.requests[0].content)
    assert payload["model"] == "deepseek/deepseek-v4.1-flash-1214"
    assert payload["max_tokens"] == 16_384
    assert payload["provider"]["only"] == ["fireworks", "together", "deepinfra"]
    assert payload["provider"]["allow_fallbacks"] is False


def test_openrouter_never_falls_back_to_an_openai_key(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "openrouter")
    monkeypatch.setenv("OPENAI_API_KEY", "wrong-provider-key")
    monkeypatch.setenv("OPENAI_MODEL", "gpt-4.1-mini")
    monkeypatch.setenv("OPENROUTER_MODEL", "openai/gpt-6-luna")
    assert llm_configuration()["ready"] is False
    with pytest.raises(LLMConfigError, match="OPENROUTER_API_KEY"):
        create_llm_client()


@pytest.mark.parametrize("provider", ["", "other-provider"])
def test_invalid_provider_is_not_silently_replaced(monkeypatch, provider):
    monkeypatch.setenv("LLM_PROVIDER", provider)
    assert llm_configuration() == {"provider": "invalid", "model": None, "ready": False}
    with pytest.raises(LLMConfigError, match="LLM_PROVIDER"):
        create_llm_client()


def test_file_provider_and_credentials_override_stale_shell(monkeypatch, tmp_path, gateway):
    pytest.importorskip("dotenv")
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("OPENROUTER_API_KEY", "stale-router-key")
    monkeypatch.setenv("OPENROUTER_MODEL", "stale-router-model")
    env_file = tmp_path / ".env"
    env_file.write_bytes(
        (
            "LLM_PROVIDER=openrouter\r\nOPENROUTER_API_KEY=file-router-key\r\n"
            "OPENROUTER_MODEL=openai/gpt-6-luna\r\n"
        ).encode("utf-8-sig")
    )
    gateway.responses.append((200, reply()))
    create_llm_client(env_file=env_file).complete([Message("user", "hi")])
    assert gateway.requests[0].headers["authorization"] == "Bearer file-router-key"
    assert llm_configuration(env_file=env_file) == {
        "provider": "openrouter",
        "model": "openai/gpt-6-luna",
        "ready": True,
    }
    env_file.write_text("LLM_PROVIDER=openrouter\nOPENROUTER_API_KEY=\n")
    with pytest.raises(LLMConfigError, match="OPENROUTER_API_KEY"):
        create_llm_client(env_file=env_file)


@pytest.mark.parametrize("model", ["openai/gpt-6-luna", "openai/gpt-4.1-mini"])
def test_openrouter_wire_format_and_tool_routing(gateway, model):
    gateway.responses.append((200, reply()))
    client = OpenRouterClient(api_key="router-key", model=model, max_tokens=512)
    client.complete([Message("user", "hi")], [ToolSpec("read_file", "Read", {"type": "object"})])
    payload = json.loads(gateway.requests[0].content)
    assert payload["max_tokens"] == 512
    assert "max_completion_tokens" not in payload and "store" not in payload
    assert payload["tools"][0]["function"]["name"] == "read_file"
    assert "parallel_tool_calls" not in payload
    assert payload["provider"] == {"require_parameters": True}
    assert "reasoning_effort" not in payload
    if model == "openai/gpt-6-luna":
        assert payload["reasoning"] == {"effort": "none"}
    else:
        assert "reasoning" not in payload


def test_deepseek_keeps_bugfix_reasoning_until_final_diagnosis(gateway):
    client = OpenRouterClient(api_key="router-key", model="deepseek/deepseek-v4.1-flash-1214")
    diagnosis = ToolSpec("submit_diagnose", "Nộp chẩn đoán", {"type": "object"})
    reproduce = ToolSpec("submit_reproduce", "Nộp tái hiện", {"type": "object"})
    patch = ToolSpec("submit_patch", "Nộp bản vá", {"type": "object"})
    baseline = ToolSpec("review_baseline", "Đối chiếu lỗi", {"type": "object"})
    triage = ToolSpec("submit_ticket", "Nộp phiếu", {"type": "object"})
    read_code = ToolSpec("read_file", "Đọc tệp", {"type": "object"})
    gateway.responses.extend([(200, reply())] * 6)
    client.complete([Message("user", "Tìm nguyên nhân")], [read_code, diagnosis])
    client.complete([Message("user", "Nộp nguyên nhân")], [diagnosis])
    client.complete([Message("user", "Nộp tái hiện")], [reproduce])
    client.complete([Message("user", "Nộp bản vá")], [patch])
    client.complete([Message("user", "Đối chiếu test fail")], [baseline])
    client.complete([Message("user", "Phân loại issue")], [read_code, triage])

    investigate, submit_diag, submit_repro, submit_patch, baseline_payload, triage_payload = [
        json.loads(request.content) for request in gateway.requests
    ]
    assert investigate["reasoning"] == {"effort": "low"}
    assert "tool_choice" not in investigate
    assert submit_diag["reasoning"] == {"effort": "low"}
    assert submit_diag["tool_choice"] == "required"
    assert submit_repro["reasoning"] == {"effort": "low"}
    assert submit_repro["tool_choice"] == "required"
    assert submit_patch["reasoning"] == {"effort": "low"}
    assert submit_patch["tool_choice"] == "required"
    assert baseline_payload["reasoning"] == {"effort": "low"}
    assert baseline_payload["tool_choice"] == "required"
    assert triage_payload["reasoning"] == {"effort": "low"}
    assert submit_diag["provider"] == {"require_parameters": True}


def test_openrouter_preserves_and_replays_reasoning_details(gateway):
    first_reply = reply("read_file", {"path": "calc.py"})
    details = [{"type": "reasoning.text", "text": "Check calc.py first"}]
    first_reply["choices"][0]["message"]["reasoning_details"] = details
    gateway.responses.extend([(200, first_reply), (200, reply())])

    client = OpenRouterClient(api_key="router-key", model="deepseek/deepseek-v4.1-flash-1214")
    tools = [
        ToolSpec("read_file", "Read", {"type": "object"}),
        ToolSpec("submit_diagnose", "Submit", {"type": "object"}),
    ]
    res1 = client.complete([Message("user", "Find the bug")], tools)
    assert res1.message.reasoning_details == details

    history = [
        Message("user", "Find the bug"),
        res1.message,
        Message("tool", "def add(a, b): return a - b", tool_call_id="call-read_file"),
    ]
    client.complete(history, [tools[1]])
    second_payload = json.loads(gateway.requests[1].content)
    assistant_msg = second_payload["messages"][1]
    assert assistant_msg["reasoning_details"] == details
    assert second_payload["tool_choice"] == "required"


@pytest.mark.parametrize(
    ("output_tool", "configured_output", "expected_output"),
    [
        ("submit_feature_plan", 4_096, 16_384),
        ("submit_feature_step", 4_096, 16_384),
        ("submit_context_summary", 4_096, 16_384),
        ("submit_feature_step", 2048, 2048),
    ],
)
def test_deepseek_feature_requests_use_non_thinking_tool_calls(
    gateway, output_tool, configured_output, expected_output
):
    gateway.responses.append((200, reply()))
    client = OpenRouterClient(
        api_key="router-key",
        model="deepseek/deepseek-v4.1-flash-1214",
        max_tokens=configured_output,
    )
    client.complete(
        [Message("user", "Implement a feature")],
        [ToolSpec("read_file", "Read", {}), ToolSpec(output_tool, "Submit", {})],
    )
    payload = json.loads(gateway.requests[0].content)
    assert payload["reasoning"] == {"effort": "low"}
    assert payload["max_tokens"] == expected_output
    assert client.max_tokens == configured_output


def test_glm_flash_uses_low_reasoning_effort(gateway):
    gateway.responses.extend([(200, reply()), (200, reply())])
    client = OpenRouterClient(api_key="router-key", model="z-ai/glm-5.3-flash")
    client.complete(
        [Message("user", "Implement a feature")],
        [ToolSpec("read_file", "Read", {}), ToolSpec("submit_feature_step", "Submit", {})],
    )
    client.complete([Message("user", "Plain check")])
    with_tools, plain = [json.loads(req.content) for req in gateway.requests]
    assert with_tools["reasoning"] == {"effort": "low"}
    assert with_tools["provider"] == {"require_parameters": True}
    assert plain["reasoning"] == {"effort": "low"}


@pytest.mark.parametrize(
    "status,hint",
    [
        (400, "OPENROUTER_MODEL"),
        (401, "OPENROUTER_API_KEY"),
        (402, "số dư"),
        (403, "HTTP 403"),
        (404, "OPENROUTER_MODEL"),
        (429, "hạn mức"),
    ],
)
def test_openrouter_errors_identify_provider_without_echoing_body(gateway, status, hint):
    gateway.responses.append(
        (
            status,
            {
                "error": {
                    "message": "private-provider-body sk-or-v1-private-credential-value",
                    "code": "unsupported_value",
                    "param": "model",
                }
            },
        )
    )
    # SDK may retry 429; 404 and 429 are also retried by the client itself. Reuse the response.
    gateway.responses.extend([gateway.responses[0]] * 9)
    client = OpenRouterClient(api_key="router-key", model="openai/gpt-6-luna")
    with pytest.raises(LLMError) as raised:
        client.complete([Message("user", "hi")])
    message = str(raised.value)
    assert "OpenRouter" in message and hint in message
    assert "private-provider-body" not in message and "private-credential-value" not in message


@pytest.mark.parametrize("code", [402, 503, "unknown"])
def test_http_200_error_envelopes_are_not_successes(gateway, code):
    envelope = (200, {"error": {"code": code, "message": "private-provider-body"}})
    # 503 means "no endpoint right now" and is retried before failing.
    gateway.responses.extend([envelope] * 3)
    client = OpenRouterClient(api_key="router-key", model="openai/gpt-6-luna")
    with pytest.raises(LLMError, match="OpenRouter") as raised:
        client.complete([Message("user", "hi")])
    assert "private-provider-body" not in str(raised.value)


def test_web_openrouter_reads_repo_and_hands_off_ticket(monkeypatch, tmp_path, uc1_repo, gateway):
    pytest.importorskip("fastapi")
    pytest.importorskip("dotenv")
    from apps.web.app import create_app
    from fastapi.testclient import TestClient

    key = "sk-or-v1-not-a-real-fixture-key-1234567890"
    (tmp_path / ".env").write_text(
        f"LLM_PROVIDER=openrouter\nOPENROUTER_API_KEY={key}\nOPENROUTER_MODEL=openai/gpt-6-luna\n"
    )
    gateway.responses.extend(
        [
            (200, reply("read_file", {"path": "shop/cart.py"})),
            (
                200,
                reply(
                    "submit_ticket",
                    {"ticket": {
                        "type": "bug",
                        "priority": "P2",
                        "priority_reason": "Empty cart crashes",
                        "summary": "Empty cart crashes " + key,
                        "affected_files": ["shop/cart.py"],
                        "reproduction_steps": ["Call total([])"],
                        "acceptance_criteria": ["Empty cart returns zero"],
                    }},
                ),
            ),
        ]
    )
    before = (uc1_repo / "shop/cart.py").read_bytes()
    with TestClient(create_app(repository=uc1_repo, traces_dir=tmp_path / "traces")) as browser:
        config = browser.get("/api/config").json()
        assert config["provider"] == "openrouter" and config["ready"] is True
        response = browser.post("/api/chat", json={"message": "total([]) fails\n" + key})
    result = json.loads(response.text.split("event: result\ndata: ")[-1].strip())
    assert result["status"] == "handoff" and result["route"] == "fix"
    assert result["ticket"]["affected_files"] == ["shop/cart.py"]
    assert result["totals"]["llm_calls"] == 2
    assert result["totals"]["input_tokens"] == 40
    assert [json.loads(request.content)["max_tokens"] for request in gateway.requests] == [8_192, 8_192]
    second_messages = json.loads(gateway.requests[1].content)["messages"]
    assert any(message.get("tool_call_id") == "call-read_file" for message in second_messages)
    public = response.text + json.dumps(config)
    public += "".join(path.read_text() for path in (tmp_path / "traces").glob("*.jsonl"))
    assert key not in public
    assert key not in gateway.requests[0].content.decode()
    assert (uc1_repo / "shop/cart.py").read_bytes() == before


@pytest.mark.parametrize("provider,prefix", [("openrouter", "OPENROUTER"), ("openai", "OPENAI")])
def test_web_missing_key_uses_selected_provider(monkeypatch, uc1_repo, provider, prefix):
    pytest.importorskip("fastapi")
    from apps.web.app import create_app
    from fastapi.testclient import TestClient

    monkeypatch.setenv("LLM_PROVIDER", provider)
    with TestClient(create_app(repository=uc1_repo)) as browser:
        assert browser.get("/api/config").json()["ready"] is False
        response = browser.post("/api/chat", json={"message": "issue"})
    assert response.status_code == 503 and prefix + "_API_KEY" in response.text


def test_cli_uc1_uses_openrouter_factory(monkeypatch, tmp_path, uc1_repo, gateway, capsys):
    from harness.live_triage import main

    monkeypatch.setenv("LLM_PROVIDER", "openrouter")
    monkeypatch.setenv("OPENROUTER_API_KEY", "cli-router-key")
    monkeypatch.setenv("OPENROUTER_MODEL", "openai/gpt-4.1-mini")
    issue = tmp_path / "issue.json"
    issue.write_text(json.dumps({"title": "total([]) crashes in shop/cart.py"}))
    gateway.responses.extend(
        [
            (200, reply("read_file", {"path": "shop/cart.py"})),
            (
                200,
                reply(
                    "submit_ticket",
                    {
                        "type": "bug",
                        "priority": "P2",
                        "priority_reason": "Empty cart crashes",
                        "affected_files": ["shop/cart.py"],
                        "reproduction_steps": ["Call total([])"],
                        "acceptance_criteria": ["Empty cart returns zero"],
                    },
                ),
            ),
        ]
    )
    assert (
        main(["--repo", str(uc1_repo), "--issue", str(issue), "--traces", str(tmp_path / "traces")])
        == 0
    )
    report = json.loads(capsys.readouterr().out)
    assert report["provider"] == "openrouter" and report["route"] == "fix"
    assert "cli-router-key" not in json.dumps(report)
    assert all(request.url.host == "openrouter.ai" for request in gateway.requests)


def _no_endpoint():
    return (404, {"error": {"message": "No endpoints found that support tool use.", "code": 404}})


def test_transient_no_endpoint_404_is_retried(monkeypatch, gateway):
    gateway.responses.extend([_no_endpoint(), _no_endpoint(), (200, reply())])
    client = OpenRouterClient(api_key="router-fixture-key", model="openai/gpt-6-luna")

    client.complete_with_timeout([Message("user", "hi")], timeout_seconds=30)

    assert len(gateway.requests) == 3


def _rate_limited():
    return (429, {"error": {"message": "Rate limit exceeded", "code": 429}})


def test_rate_limit_429_is_retried_then_succeeds(gateway):
    gateway.responses.extend([_rate_limited(), _rate_limited(), (200, reply())])
    client = OpenRouterClient(api_key="router-fixture-key", model="openai/gpt-6-luna")

    client.complete_with_timeout([Message("user", "hi")], timeout_seconds=30)

    assert len(gateway.requests) == 3


def test_persistent_rate_limit_429_fails_after_bounded_retries(gateway):
    from harness.llm.base import LLMRateLimitError

    gateway.responses.extend([_rate_limited()] * 4)
    client = OpenRouterClient(api_key="router-fixture-key", model="openai/gpt-6-luna")

    with pytest.raises(LLMRateLimitError, match="vượt hạn mức"):
        client.complete_with_timeout([Message("user", "hi")], timeout_seconds=30)

    assert len(gateway.requests) == 4  # 1 lần gọi + 3 lần thử lại, không lặp vô hạn


def test_rate_limit_inside_http_200_body_is_retried(gateway):
    gateway.responses.extend([(200, {"error": {"message": "slow down", "code": 429}}),
                              (200, reply())])
    client = OpenRouterClient(api_key="router-fixture-key", model="openai/gpt-6-luna")

    client.complete([Message("user", "hi")])

    assert len(gateway.requests) == 2


def test_stop_during_rate_limit_wait_cancels_retry(monkeypatch, gateway):
    from threading import Event

    from harness.cancellation import OperationStopped

    monkeypatch.setattr("harness.llm.openrouter.RATE_LIMIT_RETRY_DELAYS", (5.0,))
    gateway.responses.extend([_rate_limited(), (200, reply())])
    client = OpenRouterClient(api_key="router-fixture-key", model="openai/gpt-6-luna")
    stop = Event()
    stop.set()  # người dùng bấm Dừng trong lúc chờ: không gọi lại nữa

    with pytest.raises(OperationStopped):
        client.complete_cancellable([Message("user", "hi")], None, stop=stop, timeout_seconds=30)

    assert len(gateway.requests) <= 1


def test_persistent_no_endpoint_404_fails_after_retries(monkeypatch, gateway):
    from harness.llm.base import LLMEndpointUnavailableError

    gateway.responses.extend([_no_endpoint(), _no_endpoint(), _no_endpoint()])
    client = OpenRouterClient(api_key="router-fixture-key", model="openai/gpt-6-luna")

    with pytest.raises(LLMEndpointUnavailableError, match="404"):
        client.complete_with_timeout([Message("user", "hi")], timeout_seconds=30)

    assert len(gateway.requests) == 3
