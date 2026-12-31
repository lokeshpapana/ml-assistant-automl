"""Provider selection is explicit, authenticated, and never probes cloud APIs."""
import asyncio
import json

import httpx
import pytest

from backend.agents.llm import NVIDIA_FREE_CHAT_MODELS, NVIDIAProvider, LLMProviderError
from backend.api import automl
from backend.config import settings
from backend.main import app
from conftest import authenticated_test_client


@pytest.fixture
def configured(monkeypatch):
    values = {
        "nvidia_api_key": "dummy-nvidia-only",
        "nvidia_model": NVIDIA_FREE_CHAT_MODELS[0],
        "cloudflare_account_id": "dummy-account",
        "cloudflare_api_token": "dummy-cloudflare-only",
        "cloudflare_model": "@cf/dummy/configured",
        "groq_api_key": "dummy-groq-only",
        "llm_provider": "cloudflare",
        "llm_fallback_provider": "groq",
    }
    for name, value in values.items():
        monkeypatch.setattr(settings, name, value)
    monkeypatch.setattr(automl, "_runtime_llm_selection", None)
    monkeypatch.setattr(automl, "_website_agent", None)
    return values


def test_owner_selection_and_local_return(configured, monkeypatch):
    def no_probe(*args, **kwargs):
        pytest.fail("status/selection must not call cloud providers")
    monkeypatch.setattr(httpx.Client, "get", no_probe)
    with authenticated_test_client(app) as client:
        def status():
            response = client.get("/llm/status?check_health=true")
            assert response.status_code == 200
            for secret in ("dummy-nvidia-only", "dummy-cloudflare-only", "dummy-groq-only", "dummy-account"):
                assert secret not in response.text
            return response.json()
        assert status()["provider"] == "local"
        def select(provider, model="", consent=False):
            return client.post("/llm/select", json={"provider": provider, "model": model, "cloud_consent": consent})
        assert select("nvidia", configured["nvidia_model"]).status_code == 400
        assert select("nvidia", "unlisted", True).status_code == 400
        assert select("nvidia", configured["nvidia_model"], True).status_code == 200
        assert status()["provider"] == "nvidia"
        assert status()["reachable"] is None
        assert len(automl._get_runtime_llm().providers) == 1
        assert select("cloudflare", "unconfigured", True).status_code == 400
        assert select("cloudflare", configured["cloudflare_model"], True).status_code == 200
        assert status()["provider"] == "cloudflare"
        assert len(automl._get_runtime_llm().providers) == 1
        assert select("groq", "openai/gpt-oss-20b", True).status_code == 200
        assert status()["provider"] == "groq"
        assert select("local").status_code == 200
        assert status()["provider"] == "local"


def test_missing_nvidia_configuration(configured, monkeypatch):
    monkeypatch.setattr(settings, "nvidia_api_key", "")
    with authenticated_test_client(app) as client:
        option = next(x for x in client.get("/llm/status").json()["provider_options"] if x["provider"] == "nvidia")
        assert not option["configured"] and "NVIDIA_API_KEY" in option["missing"]
        body = {"provider": "nvidia", "model": configured["nvidia_model"], "cloud_consent": True}
        assert client.post("/llm/select", json=body).status_code == 409
        monkeypatch.setattr(settings, "nvidia_api_key", "dummy-only")
        monkeypatch.setattr(settings, "nvidia_model", "")
        assert client.post("/llm/select", json=body).status_code == 409


@pytest.mark.parametrize("model", NVIDIA_FREE_CHAT_MODELS)
def test_nvidia_mock_sync_async(model):
    provider = NVIDIAProvider("dummy-only", model)
    requests = []
    def handler(request):
        requests.append(request)
        assert str(request.url) == "https://integrate.api.nvidia.com/v1/chat/completions"
        assert request.headers["authorization"] == "Bearer dummy-only"
        data = json.loads(request.content)
        assert data["model"] == model
        assert data["max_tokens"] <= settings.llm_max_output_tokens
        assert data["temperature"] == 1
        return httpx.Response(200, json={"choices": [{"message": {"content": "Mock research answer."}}]})
    transport = httpx.MockTransport(handler)
    provider._sync_client = httpx.Client(transport=transport, headers=provider._headers())
    provider._async_client = httpx.AsyncClient(transport=transport, headers=provider._headers())
    messages = [{"role": "user", "content": "Research model validation."}]
    kwargs = {"model": "untrusted-override", "max_tokens": 99999, "temperature": 2}
    assert provider.chat(messages, **kwargs) == "Mock research answer."
    assert asyncio.run(provider.chat_async(messages, **kwargs)) == "Mock research answer."
    assert len(requests) == 2
    asyncio.run(provider.aclose())


def test_nvidia_no_retry_or_overlimit(configured):
    provider = automl._get_runtime_llm()
    assert provider.name == "local"
    provider = NVIDIAProvider("dummy-only", configured["nvidia_model"])
    calls = []
    def handler(request):
        calls.append(request)
        return httpx.Response(429, json={"error": "private provider detail"})
    provider._sync_client = httpx.Client(transport=httpx.MockTransport(handler), headers=provider._headers())
    with pytest.raises(LLMProviderError, match="free allowance unavailable") as exc:
        provider.chat([{"role": "user", "content": "research"}])
    assert not exc.value.retryable and "private provider detail" not in str(exc.value)
    with pytest.raises(LLMProviderError, match="input limit"):
        provider.chat([{"role": "user", "content": "x" * 51_000}])
    assert len(calls) == 1
    asyncio.run(provider.aclose())


def test_mock_research_through_authenticated_chat_and_local_demo(configured, monkeypatch):
    requests = []
    def handler(request):
        requests.append(request)
        assert str(request.url) == "https://integrate.api.nvidia.com/v1/chat/completions"
        data = json.loads(request.content)
        assert data["model"] == configured["nvidia_model"]
        assert any("research" in str(m.get("content", "")).lower() for m in data["messages"])
        return httpx.Response(200, json={"choices": [{"message": {"content": "Mock research answer."}}]})
    transport = httpx.MockTransport(handler)
    def mock_async(self):
        if self._async_client is None:
            self._async_client = httpx.AsyncClient(transport=transport, headers=self._headers())
        return self._async_client
    monkeypatch.setattr(NVIDIAProvider, "_get_async_client", mock_async)
    with authenticated_test_client(app) as client:
        selection = client.post("/llm/select", json={"provider": "nvidia", "model": configured["nvidia_model"], "cloud_consent": True})
        assert selection.status_code == 200
        assert not requests
        pid = client.post("/projects", json={"name": "Synthetic provider QA"}).json()["id"]
        sid = client.post("/sessions", params={"project_id": pid}, json={"name": "QA"}).json()["id"]
        def chat(message):
            response = client.post("/api/chat", json={"message": message, "project_id": pid, "session_id": sid})
            assert response.status_code == 200, response.text
            return response.json()["text"]
        assert "Experiment completed" in chat("Run the synthetic classification demo")
        assert not requests, "deterministic demo must not use NVIDIA even after opt-in"
        assert "Mock research answer." in chat("Explain research considerations for validating a classifier.")
        assert requests
        assert client.post("/llm/select", json={"provider": "local"}).status_code == 200
        count = len(requests)
        assert "offline" in chat("Tell me about neural architecture design.").lower()
        assert len(requests) == count


def test_cloud_selection_not_exposed_as_model_tool(configured):
    from backend.agents.website_agent import WebsiteAgent
    assert not any(op["path"] == "/llm/select" for op in WebsiteAgent()._operations().values())
