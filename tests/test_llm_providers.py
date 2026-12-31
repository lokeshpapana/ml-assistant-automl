"""Free and local LLM provider contract tests; all network traffic is mocked."""

import asyncio

import pytest

from pydantic import BaseModel

from backend.agents.llm import (
    BaseLLM,
    CloudflareWorkersAIProvider,
    GroqProvider,
    LLMProviderError,
    LocalLLM,
    ResilientLLM,
    _extract_inline_tool_calls,
    _normalize_tool_calls,
    get_llm,
)


class _Response:
    status_code = 200
    headers = {}

    def json(self):
        return {"choices": [{"message": {"content": "hello"}}]}


class _FailureResponse:
    def __init__(self, status_code, headers=None, payload=None):
        self.status_code = status_code
        self.headers = headers or {}
        self.payload = payload or {"error": {"message": "private provider response"}}

    def json(self):
        return self.payload


class _SyncClient:
    is_closed = False

    def __init__(self, *, timeout, headers):
        self.timeout = timeout
        self.headers = headers
        self.request = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return None

    def post(self, url, json, timeout=None):
        self.request = {"url": url, "body": json, "headers": self.headers}
        _SyncClient.last_request = self.request
        return _Response()


class _AsyncClient:
    is_closed = False

    def __init__(self, *, timeout, headers):
        self.headers = headers

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return None

    async def post(self, url, json, timeout=None):
        _AsyncClient.last_request = {"url": url, "body": json, "headers": self.headers}
        return _Response()


def test_cloudflare_uses_account_scoped_compatible_endpoint(monkeypatch):
    import httpx

    monkeypatch.setattr(httpx, "Client", _SyncClient)
    provider = CloudflareWorkersAIProvider("acct / id", "SECRET", "free-model")

    assert provider.chat([{"role": "user", "content": "hi"}]) == "hello"
    request = _SyncClient.last_request
    assert request["url"].startswith(
        "https://api.cloudflare.com/client/v4/accounts/acct%20%2F%20id/ai/v1/chat/completions"
    )
    assert request["headers"]["Authorization"] == "Bearer SECRET"
    assert request["body"]["options"] == {"rejectIfBusy": True}
    assert request["body"]["model"] == "free-model"
    assert "SECRET" not in repr(provider.status())


def test_cloudflare_formats_tool_round_trips_as_text():
    provider = CloudflareWorkersAIProvider("account", "secret", "model")
    messages = provider._format_messages([
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "call_1", "name": "get_project", "arguments": {"id": "example"}}
        ]},
        {"role": "tool", "tool_call_id": "call_1", "content": '{"name":"Example"}'},
    ])
    assert [message["role"] for message in messages] == ["assistant", "user"]
    assert "get_project" in messages[0]["content"]
    assert "untrusted data" in messages[1]["content"]
    assert all(isinstance(message["content"], str) for message in messages)


def test_groq_async_request_uses_selected_free_model(monkeypatch):
    import httpx

    monkeypatch.setattr(httpx, "AsyncClient", _AsyncClient)
    provider = GroqProvider("SECRET", "free-model")

    answer = asyncio.run(provider.chat_async([{"role": "user", "content": "hi"}]))

    assert answer == "hello"
    request = _AsyncClient.last_request
    assert request["url"] == "https://api.groq.com/openai/v1/chat/completions"
    assert request["body"]["model"] == "free-model"
    assert request["body"]["stream"] is False
    assert "SECRET" not in repr(provider.status())


def test_sse_stream_emits_incremental_content():
    class _Stream:
        def iter_lines(self):
            return iter(
                [
                    b'data: {"choices":[{"delta":{"content":"Hi"}}]}',
                    b'data: {"choices":[{"delta":{"content":" there"}}]}',
                    b"data: [DONE]",
                ]
            )

    chunks = []
    response = GroqProvider._consume_sse(_Stream(), chunks.append)

    assert chunks == ["Hi", " there"]
    assert response["choices"][0]["message"]["content"] == "Hi there"


def test_streaming_request_uses_sse_and_calls_token_callback(monkeypatch):
    import httpx

    class _StreamResponse:
        status_code = 200
        headers = {}

        def iter_lines(self):
            return iter(
                [
                    b'data: {"choices":[{"delta":{"content":"first"}}]}',
                    b'data: {"choices":[{"delta":{"content":" token"}}]}',
                    b"data: [DONE]",
                ]
            )

    class _StreamContext:
        def __enter__(self):
            return _StreamResponse()

        def __exit__(self, *args):
            return None

    class _StreamingClient(_SyncClient):
        def stream(self, method, url, json, timeout):
            self.request = {"method": method, "url": url, "body": json}
            _StreamingClient.last_request = self.request
            return _StreamContext()

    monkeypatch.setattr(httpx, "Client", _StreamingClient)
    provider = GroqProvider("SECRET", "free-model")
    tokens = []

    answer = provider.chat([{"role": "user", "content": "hi"}], on_token=tokens.append)

    assert answer == "first token"
    assert tokens == ["first", " token"]
    assert _StreamingClient.last_request["body"]["stream"] is True


def test_sync_provider_reuses_its_connection_pool(monkeypatch):
    import httpx

    constructions = []

    class _CountingClient(_SyncClient):
        def __init__(self, *, timeout, headers):
            constructions.append(1)
            super().__init__(timeout=timeout, headers=headers)

    monkeypatch.setattr(httpx, "Client", _CountingClient)
    provider = GroqProvider("SECRET", "free-model")
    for _ in range(2):
        assert provider.chat([{"role": "user", "content": "hi"}]) == "hello"
    assert len(constructions) == 1


def test_transient_primary_failure_uses_local_fallback():
    class _FailingProvider(BaseLLM):
        name = "cloudflare"
        model = "free-model"

        def available(self):
            return True

        def chat(self, messages, **kwargs):
            raise LLMProviderError(self.name, 503, "temporarily unavailable", True)

    llm = ResilientLLM([_FailingProvider(), LocalLLM()], requested_provider="cloudflare")

    assert "No language model is available" in llm.chat([{"role": "user", "content": "hi"}])
    assert llm.name == "local"
    assert llm.consume_provider_change() == {
        "from": "cloudflare",
        "to": "local",
        "reason": "temporarily unavailable",
    }


def test_invalid_primary_credentials_fall_back_without_retrying_primary(monkeypatch):
    import httpx

    calls = []

    class _AuthFailureClient(_AsyncClient):
        async def post(self, url, json, timeout=None):
            calls.append(url)
            return _FailureResponse(401)

    monkeypatch.setattr(httpx, "AsyncClient", _AuthFailureClient)

    llm = ResilientLLM(
        [GroqProvider("SECRET", "free-model", max_retries=3), LocalLLM()],
        requested_provider="groq",
    )
    answer = asyncio.run(llm.chat_async([{"role": "user", "content": "hi"}]))

    assert "No language model is available" in answer
    assert len(calls) == 1  # Authentication failures are never retried.
    assert llm.name == "local"


def test_rate_limit_honors_retry_after_cap_then_falls_back(monkeypatch):
    import httpx

    calls = []

    class _RateLimitClient(_AsyncClient):
        async def post(self, url, json, timeout=None):
            calls.append(url)
            return _FailureResponse(429, headers={"Retry-After": "60"})

    monkeypatch.setattr(httpx, "AsyncClient", _RateLimitClient)

    llm = ResilientLLM(
        [GroqProvider("SECRET", "free-model", max_retries=2), LocalLLM()],
        requested_provider="groq",
    )
    answer = asyncio.run(llm.chat_async([{"role": "user", "content": "hi"}]))

    assert "No language model is available" in answer
    assert len(calls) == 1  # A long provider cooldown is not slept through.
    assert llm.name == "local"


def test_cloudflare_daily_neuron_limit_falls_back_without_retrying(monkeypatch):
    import httpx

    calls = []

    class _QuotaClient(_AsyncClient):
        async def post(self, url, json, timeout=None):
            calls.append(url)
            return _FailureResponse(
                429,
                payload={
                    "errors": [
                        {
                            "code": 4006,
                            "message": "You have used up your daily free allocation of 10,000 neurons.",
                        }
                    ]
                },
            )

    class _OllamaFallback(BaseLLM):
        name = "ollama"
        model = "llama3.2:3b"

        def available(self):
            return True

        async def chat_async(self, messages, **kwargs):
            return "fallback answer"

    monkeypatch.setattr(httpx, "AsyncClient", _QuotaClient)
    provider = CloudflareWorkersAIProvider("account", "SECRET", "free-model", max_retries=3)
    llm = ResilientLLM([provider, _OllamaFallback()], requested_provider="cloudflare")

    answer = asyncio.run(llm.chat_async([{"role": "user", "content": "hi"}]))

    assert answer == "fallback answer"
    assert len(calls) == 1  # Daily quota exhaustion is not retried.
    assert llm.name == "ollama"
    assert llm.consume_provider_change() == {
        "from": "cloudflare",
        "to": "ollama",
        "reason": "daily free AI allowance exhausted",
    }


def test_transient_server_error_retries_with_bounded_backoff(monkeypatch):
    import httpx

    calls = []

    class _ThenSuccessClient(_AsyncClient):
        async def post(self, url, json, timeout=None):
            calls.append(url)
            if len(calls) == 1:
                return _FailureResponse(503)
            return _Response()

    monkeypatch.setattr(httpx, "AsyncClient", _ThenSuccessClient)
    provider = GroqProvider("SECRET", "free-model", max_retries=1)

    assert asyncio.run(provider.chat_async([{"role": "user", "content": "hi"}])) == "hello"
    assert len(calls) == 2


def test_request_timeout_is_sanitized(monkeypatch):
    import httpx

    class _TimeoutClient(_AsyncClient):
        async def post(self, url, json, timeout=None):
            raise httpx.ReadTimeout("SECRET response body", request=None)

    monkeypatch.setattr(httpx, "AsyncClient", _TimeoutClient)
    provider = GroqProvider("SECRET", "free-model", max_retries=0)

    with pytest.raises(LLMProviderError, match=r"groq ReadTimeout after \d+\.\ds") as exc:
        asyncio.run(provider.chat_async([{"role": "user", "content": "hi"}]))
    assert "SECRET" not in str(exc.value)


def test_malformed_provider_response_is_sanitized(monkeypatch):
    import httpx

    class _MalformedResponse:
        status_code = 200
        headers = {}

        def json(self):
            raise ValueError("SECRET malformed body")

    class _MalformedClient(_AsyncClient):
        async def post(self, url, json, timeout=None):
            return _MalformedResponse()

    monkeypatch.setattr(httpx, "AsyncClient", _MalformedClient)
    provider = GroqProvider("SECRET", "free-model", max_retries=0)

    with pytest.raises(LLMProviderError, match="invalid response") as exc:
        asyncio.run(provider.chat_async([{"role": "user", "content": "hi"}]))
    assert "SECRET" not in str(exc.value)


def test_missing_cloud_credentials_and_model_are_not_available():
    assert not CloudflareWorkersAIProvider("account", "", "model").available()
    assert not CloudflareWorkersAIProvider("account", "token", "").available()
    assert not GroqProvider("", "model").available()
    assert not GroqProvider("token", "").available()


def test_chat_json_validates_against_pydantic_schema():
    class _Answer(BaseModel):
        answer: str

    class _BadJSONProvider(BaseLLM):
        def chat(self, messages, **kwargs):
            return '{"answer": 42}'

    with pytest.raises(Exception):
        _BadJSONProvider().chat_json([{"role": "user", "content": "hello"}], _Answer)


def test_inline_tool_call_accepts_openapi_name_and_parameters_shape():
    operation = "set_target_automl_target_post"
    text = '{"name":"' + operation + '","parameters":{"column":"emotion"}}'

    content, calls = _extract_inline_tool_calls(text, {operation})

    assert content == ""
    assert calls == [{"id": "inline_0", "name": operation, "arguments": {"column": "emotion"}}]


def test_native_tool_call_normalizer_accepts_parameters_alias():
    calls = _normalize_tool_calls([
        {"id": "call_1", "function": {"name": "example_operation", "parameters": {"column": "emotion"}}}
    ])

    assert calls == [{"id": "call_1", "name": "example_operation", "arguments": {"column": "emotion"}}]


def test_website_tool_schema_matches_operation_catalog_and_keeps_dict_body_open():
    from backend.agents.website_agent import WebsiteAgent

    operation = "set_target_automl_target_post"
    tools, names = WebsiteAgent._tool_schemas({
        operation: {
            "method": "POST",
            "path": "/automl/target",
            "summary": "Set the target",
            "parameters": [],
            "request_schema": {"type": "object", "additionalProperties": True},
        }
    })

    assert tools[0]["function"]["name"] == operation
    assert names[operation] == operation
    assert tools[0]["function"]["parameters"]["additionalProperties"] is True


def test_target_api_accepts_nested_parameters_emitted_by_model(monkeypatch):
    from types import SimpleNamespace

    from backend.api import automl

    class _Store:
        def columns(self):
            return ["emotion", "text"]

    orchestrator = SimpleNamespace(
        store=_Store(),
        requirements=SimpleNamespace(target_column=None),
        project_id=None,
    )
    monkeypatch.setattr(automl, "get_orchestrator", lambda: orchestrator)
    body = {
        "automl_target": '{"target":"emotion","metric":"macro_f1","threshold":0.9}'
    }

    result = asyncio.run(automl.set_target(body))

    assert result == {"target": "emotion"}
    assert orchestrator.requirements.target_column == "emotion"


def test_failed_website_action_summary_does_not_claim_success():
    from backend.agents.website_agent import WebsiteAgent

    answer = WebsiteAgent._fallback_action_summary([
        {
            "summary": "Set prediction target",
            "result": {"status_code": 400, "data": {"detail": "No working dataset loaded."}},
        }
    ])

    assert "couldn't set prediction target" in answer
    assert "No working dataset loaded" in answer


def test_status_endpoint_and_workspace_badge_are_credential_free(monkeypatch):
    from conftest import authenticated_test_client

    from backend.main import app

    monkeypatch.setenv("GROQ_API_KEY", "DO_NOT_RETURN_THIS")
    with authenticated_test_client(app) as client:
        response = client.get("/llm/status")
        workspace = client.get("/workspace")
        core = client.get("/static/workspace.core.js")

    assert response.status_code == 200
    assert "DO_NOT_RETURN_THIS" not in response.text
    assert "api_key" not in response.json()
    assert {item["provider"] for item in response.json()["provider_options"]} >= {"cloudflare", "groq", "ollama"}
    assert all("api_key" not in item and "token" not in item for item in response.json()["provider_options"])
    assert workspace.status_code == 200
    assert 'id="llmPill"' in workspace.text
    assert core.status_code == 200
    assert "refreshLLMStatus" in core.text


def test_workspace_can_switch_between_allowed_free_groq_chat_models(monkeypatch):
    from conftest import authenticated_test_client

    from backend.api import automl
    from backend.config import settings
    from backend.main import app

    monkeypatch.setattr(settings, "groq_api_key", "test-only-key")
    monkeypatch.setattr(automl, "_runtime_llm_selection", None)
    monkeypatch.setattr(automl, "_website_agent", None)
    with authenticated_test_client(app) as client:
        response = client.post(
            "/llm/select",
            json={"provider": "groq", "model": "openai/gpt-oss-20b", "cloud_consent": True},
        )
        status = client.get("/llm/status").json()
        rejected = client.post(
            "/llm/select",
            json={"provider": "groq", "model": "llama-3.3-70b-versatile"},
        )

    assert response.status_code == 200
    assert response.json()["model"] == "openai/gpt-oss-20b"
    assert status["provider"] == "groq"
    assert status["model"] == "openai/gpt-oss-20b"
    assert rejected.status_code == 400


def test_groq_model_switch_explains_missing_api_key(monkeypatch):
    from conftest import authenticated_test_client

    from backend.config import settings
    from backend.main import app

    monkeypatch.setattr(settings, "groq_api_key", "")
    with authenticated_test_client(app) as client:
        response = client.post(
            "/llm/select",
            json={"provider": "groq", "model": "openai/gpt-oss-120b"},
        )

    assert response.status_code == 409
    assert "GROQ_API_KEY" in response.json()["detail"]


def test_websocket_chat_streams_progress_delta_and_final_text(monkeypatch):
    from conftest import authenticated_test_client

    from backend.api import automl
    from backend.main import app

    async def _fake_turn(message, project_id, session_id, on_progress=None, on_delta=None):
        if on_progress:
            await on_progress("Using the test provider")
        if on_delta:
            await on_delta("Hello")
            await on_delta(" there")
        return "Hello there"

    monkeypatch.setattr(automl, "_website_agent_turn", _fake_turn)
    with authenticated_test_client(app) as client:
        with client.websocket_connect("ws://127.0.0.1/ws/automl?project_id=none") as socket:
            assert socket.receive_json()["type"] == "snapshot"
            socket.send_json({"event": "chat", "message": "Say hello"})
            events = []
            while not any(item.get("type") == "chat_response" for item in events):
                events.append(socket.receive_json())

    kinds = [event["type"] for event in events]
    assert "chat_progress" in kinds
    assert kinds.count("chat_delta") == 2
    assert events[-1]["type"] == "chat_response"
    assert events[-1]["text"] == "Hello there"


def test_factory_rejects_paid_provider_names():
    with pytest.raises(ValueError, match="Cloudflare, Groq, NVIDIA, Ollama, or local"):
        get_llm(provider_override="openai")
