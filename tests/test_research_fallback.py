import pytest

from backend.agents.llm import LLMProviderError, OpenAICompatibleProvider
from backend.research import arxiv_client


def test_crossref_fallback_preserves_doi_and_source(monkeypatch):
    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return {"message": {"items": [{"title": ["Emotion classification"],
                                           "DOI": "10.1234/example",
                                           "URL": "https://doi.org/10.1234/example"}]}}

    monkeypatch.setattr(arxiv_client, "_search_arxiv", lambda *args: [])
    monkeypatch.setattr(arxiv_client, "search_semantic_scholar", lambda *args: [])
    monkeypatch.setattr(arxiv_client.httpx, "get", lambda *args, **kwargs: Response())
    papers = arxiv_client.search_papers("emotion classification")
    assert papers == [{"paper_id": "10.1234/example", "title": "Emotion classification",
                       "abstract": "", "source": "crossref", "url": "https://doi.org/10.1234/example"}]


def test_no_crossref_request_when_primary_search_succeeds(monkeypatch):
    paper = {"paper_id": "fixture", "title": "A match"}
    monkeypatch.setattr(arxiv_client, "_search_arxiv", lambda *args: [paper])
    monkeypatch.setattr(arxiv_client, "search_semantic_scholar", lambda *args: [])
    monkeypatch.setattr(arxiv_client, "search_crossref", lambda *args: pytest.fail("unexpected retry"))
    assert arxiv_client.search_papers("emotion") == [paper]


def test_truncated_completion_is_not_treated_as_complete():
    with pytest.raises(LLMProviderError, match="output limit"):
        OpenAICompatibleProvider._parse_result(
            {"choices": [{"finish_reason": "length", "message": {"content": "Incomplete"}}]}, None)


def test_ollama_read_timeout_reports_provider_without_request_data(monkeypatch):
    import httpx
    from backend.agents.llm import OllamaProvider

    def timeout(*args, **kwargs):
        raise httpx.ReadTimeout("private input")

    monkeypatch.setattr(httpx, "post", timeout)
    with pytest.raises(LLMProviderError, match="ollama ReadTimeout after") as exc:
        OllamaProvider().chat([{"role": "user", "content": "private input"}])
    assert "private" not in str(exc.value)
