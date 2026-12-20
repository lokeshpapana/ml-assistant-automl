from types import SimpleNamespace

import run_server


def test_cloud_primary_starts_ollama_fallback_without_warming(monkeypatch, tmp_path):
    events = []
    settings = SimpleNamespace(
        llm_provider="cloudflare",
        llm_fallback_provider="ollama",
        ollama_base_url="http://127.0.0.1:11436",
        ollama_model="llama3.2:3b",
    )
    monkeypatch.setattr(run_server, "_start_ollama", lambda url, root: (events.append("start") or None, {"models": []}))
    monkeypatch.setattr(run_server, "_model_is_installed", lambda tags, model: True)
    monkeypatch.setattr(run_server, "_warm_model", lambda: events.append("warm"))

    run_server._prepare_local_provider(settings, tmp_path)

    assert events == ["start"]


def test_ollama_primary_keeps_existing_warmup(monkeypatch, tmp_path):
    events = []
    settings = SimpleNamespace(
        llm_provider="ollama",
        llm_fallback_provider="none",
        ollama_base_url="http://127.0.0.1:11436",
        ollama_model="llama3.2:3b",
    )
    monkeypatch.setattr(run_server, "_start_ollama", lambda url, root: (None, {"models": []}))
    monkeypatch.setattr(run_server, "_model_is_installed", lambda tags, model: True)
    monkeypatch.setattr(run_server, "_warm_model", lambda: events.append("warm"))

    run_server._prepare_local_provider(settings, tmp_path)

    assert events == ["warm"]


def test_cloud_primary_without_local_fallback_does_not_start_ollama(monkeypatch, tmp_path):
    settings = SimpleNamespace(
        llm_provider="cloudflare",
        llm_fallback_provider="none",
        ollama_base_url="http://127.0.0.1:11436",
        ollama_model="llama3.2:3b",
    )
    monkeypatch.setattr(run_server, "_start_ollama", lambda *_: (_ for _ in ()).throw(AssertionError("unexpected Ollama start")))

    run_server._prepare_local_provider(settings, tmp_path)
