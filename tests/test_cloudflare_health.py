from types import SimpleNamespace

import pytest

from backend.agents.llm import CloudflareWorkersAIProvider


@pytest.mark.parametrize(
    ("status", "payload", "expected"),
    [(200, {"success": True, "result": [{"name": "@cf/meta/example"}]}, True),
     (200, {"success": True, "result": [{"name": "@cf/meta/other"}]}, False),
     (401, {"success": False}, False),
     (404, {"success": False}, False), (200, {"success": False}, False)],
)
def test_cloudflare_health_checks_account_model_endpoint(monkeypatch, status, payload, expected):
    provider = CloudflareWorkersAIProvider("account", "secret", "@cf/meta/example")
    requests = []

    def get(url, **kwargs):
        requests.append((url, kwargs["params"]))
        return SimpleNamespace(status_code=status, json=lambda: payload)

    monkeypatch.setattr(provider, "_get_sync_client", lambda: SimpleNamespace(get=get))

    assert provider.health_check() is expected
    assert provider.health_check() is expected
    assert requests == [
        ("https://api.cloudflare.com/client/v4/accounts/account/ai/models/search",
         {"search": "@cf/meta/example"})
    ]
