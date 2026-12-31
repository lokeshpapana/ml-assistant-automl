import asyncio
import json

import httpx
import pytest

from backend.research import evidence


def candidate(title="A Research Study", doi="10.1234/example"):
    return {"title": title, "source": "crossref", "paper_id": doi, "url": f"https://doi.org/{doi}"}


def test_exact_doi_and_no_arbitrary_url_or_duplicate():
    calls = []
    def handler(request):
        calls.append(str(request.url))
        assert request.url.host == "api.crossref.org"
        return httpx.Response(200, json={"message": {
            "DOI": "10.1234/example", "title": ["A Research Study"],
            "abstract": "<jats:p>Public abstract.</jats:p>", "published": {"date-parts": [[2024]]},
            "type": "journal-article"}})
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        result = evidence.verify_candidates([
            candidate(), candidate(),
            {"title": "Unknown", "url": "http://169.254.169.254/internal", "source": "external"},
            {"title": "Bad URL", "url": "https://[bad", "source": "external"},
            candidate("Fabricated match", "10.1234/other")], client=client)
    assert len(calls) == 2
    assert result[0]["status"] == "identity_verified"
    assert result[0]["evidence_level"] == "abstract"
    assert len(result[0]["metadata_sha256"]) == 64
    assert result[1]["status"] == result[2]["status"] == "unverified"
    assert result[3]["status"] == "mismatch"
    assert "source_url" not in result[3]


def test_arxiv_exact_version_and_title():
    xml = """<feed xmlns="http://www.w3.org/2005/Atom"><entry><title>Test Paper</title>
    <summary>Test abstract</summary><link rel="alternate" href="https://arxiv.org/abs/2401.12345v2"/>
    </entry></feed>"""
    def handler(request):
        assert request.url.host == "export.arxiv.org"
        return httpx.Response(200, text=xml)
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        r = evidence.verify_candidates([
            {"title": "Test Paper", "source": "arxiv", "url": "https://arxiv.org/abs/2401.12345v1"},
            {"title": "Test Paper", "source": "arxiv", "url": "https://arxiv.org/abs/2401.12345v2"}], client=client)
    assert r[0]["status"] == "mismatch"
    assert r[1]["status"] == "identity_verified"


def test_empty_and_credential_like_queries(monkeypatch):
    monkeypatch.setattr(evidence.arxiv_client, "search_papers", lambda *args: [])
    monkeypatch.setattr(evidence.arxiv_client, "search_crossref", lambda *args: [])
    monkeypatch.setattr(evidence, "search_europe_pmc", lambda *args: [])
    report = asyncio.run(evidence.collect_evidence("public ML validation"))
    assert report["sources"] == []
    assert report["discovery_status"]["europe_pmc"] == "no_records_returned"
    assert "not proof" in evidence.render_report(report)
    with pytest.raises(ValueError, match="personal contact"):
        asyncio.run(evidence.collect_evidence("private contact me@example.invalid"))
    assert asyncio.run(evidence.synthesize(report, object()))["synthesis"]["status"] == "no_verified_sources"
    with pytest.raises(ValueError, match="credential"):
        asyncio.run(evidence.collect_evidence("api_key: token-like"))


def report():
    return {"schema_version": 1, "report_id": "3c98472a-4c08-4304-bb2a-2866cdab8899",
            "query": "public concrete strength regression", "checked_at": "2026-12-30T02:00:00Z",
            "sources": [{"evidence_id": "E1", "title": "Study", "status": "identity_verified",
                         "abstract": "Public benchmark metadata.", "evidence_level": "abstract",
                         "source_url": "https://doi.org/10.1234/example", "authority": "Crossref exact DOI",
                         "metadata_sha256": "a"*64}],
            "limitations": "Identity is not experimental validation."}


@pytest.mark.parametrize("ref, expected", [("E1", "hypotheses_only"), ("E999", "unavailable_or_invalid")])
def test_nvidia_citations_guard(ref, expected):
    class Model:
        name = "nvidia"
        model = "test"
        def chat_json(self, messages, schema, **kwargs):
            assert "public concrete" in messages[1]["content"]
            return schema(proposals=[dict(evidence_ids=[ref], hypothesis="Test a hypothesis",
                                           test="Compare with held-out baseline", acceptance="Lower MAE")])
    result = asyncio.run(evidence.synthesize(report(), Model()))
    assert result["synthesis"]["status"] == expected
    assert bool(result["synthesis"]["proposals"]) == (ref == "E1")


def test_authenticated_research_receipt_and_no_training(monkeypatch):
    from backend.agents.llm import NVIDIA_FREE_CHAT_MODELS, NVIDIAProvider
    from backend.api import automl
    from backend.config import settings
    from backend.main import app
    from backend.research import receipts
    from conftest import authenticated_test_client
    requests = []
    monkeypatch.setattr(settings, "nvidia_api_key", "dummy-research-key")
    monkeypatch.setattr(settings, "nvidia_model", NVIDIA_FREE_CHAT_MODELS[0])
    monkeypatch.setattr(automl, "_runtime_llm_selection", None)
    monkeypatch.setattr(automl, "_website_agent", None)
    async def collect(query):
        assert query == "public concrete strength regression"
        r = report()
        from uuid import uuid4
        r["report_id"] = str(uuid4())
        return r
    monkeypatch.setattr(receipts, "collect_evidence", collect)
    def handler(request):
        requests.append(request)
        assert str(request.url) == "https://integrate.api.nvidia.com/v1/chat/completions"
        assert request.headers["authorization"] == "Bearer dummy-research-key"
        body = json.loads(request.content)
        assert body["model"] == NVIDIA_FREE_CHAT_MODELS[0]
        assert "SECRET PROJECT DESCRIPTION" not in str(body)
        assert "PRIVATE CHAT" not in str(body)
        assert "public concrete strength regression" in str(body)
        data = {"proposals": [{"evidence_ids": ["E1"], "hypothesis": "Compare tree models",
                               "test": "Compare held-out MAE against median baseline", "acceptance": "Lower MAE"}]}
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(data)}}]})
    transport = httpx.MockTransport(handler)
    def mock_sync(self):
        if self._sync_client is None:
            self._sync_client = httpx.Client(transport=transport, headers=self._headers())
        return self._sync_client
    monkeypatch.setattr(NVIDIAProvider, "_get_sync_client", mock_sync)
    with authenticated_test_client(app) as c:
        pid = c.post("/projects", json={"name": "Evidence QA", "description": "SECRET PROJECT DESCRIPTION"}).json()["id"]
        sid = c.post("/sessions", params={"project_id": pid}, json={"name": "Evidence"}).json()["id"]
        other = c.post("/projects", json={"name": "Other"}).json()["id"]
        sid2 = c.post("/sessions", params={"project_id": other}, json={"name": "Other"}).json()["id"]
        def chat(message, p=pid, s=sid):
            r = c.post("/api/chat", json={"message": message, "project_id": p, "session_id": s})
            assert r.status_code == 200, r.text
            return r.json()["text"]
        assert "NVIDIA" in chat("Research evidence: public concrete strength regression")
        assert not requests
        assert c.post("/llm/select", json={"provider": "nvidia", "model": settings.nvidia_model,
                                          "cloud_consent": True}).status_code == 200
        assert not requests
        answer = chat("Research evidence: public concrete strength regression")
        assert "NVIDIA proposed experiments" in answer and "No training" in answer
        assert len(requests) == 1
        import re
        rid = re.search(r"Report ID: `([0-9a-f-]+)`", answer)[1]
        record = c.get(f"/sessions/{sid}/research-evidence/{rid}", params={"project_id": pid})
        assert record.status_code == 200
        assert record.json()["synthesis"]["status"] == "hypotheses_only"
        assert c.get(f"/sessions/{sid}/research-evidence/{rid}", params={"project_id": other}).status_code == 404
        assert "No research evidence" in chat("Show research evidence", other, sid2)
        assert "NVIDIA proposed" in chat("Show research evidence")
        assert len(requests) == 1
        assert c.get("/runs", params={"project_id": pid}).json().get("runs", []) == []
        assert c.post("/llm/select", json={"provider": "local"}).status_code == 200


def test_reproducible_partitions_and_independent_baseline(tmp_path):
    import pandas as pd
    from backend.agents.ml_workflow import _train, _fingerprint
    path = tmp_path / "fixture.csv"
    pd.DataFrame({"x": list(range(150)), "y": [i*2 + 0.25 for i in range(150)]}).to_csv(path, index=False)
    spec = {"features": ["x"], "split": "random", "label_mode": "single"}
    first = _train(str(path), "y", "regression", "ridge", spec=spec)
    second = _train(str(path), "y", "regression", "random_forest", spec=spec)
    artifact = tmp_path / "model.joblib"
    final = _train(str(path), "y", "regression", "ridge", str(artifact), spec)
    a, b, c = [r["evaluation_receipt"] for r in (first, second, final)]
    assert a["partition_sha256"] == b["partition_sha256"] == c["partition_sha256"]
    assert a["dataset_sha256"] == c["dataset_sha256"] == _fingerprint(str(path))
    assert c["model_sha256"] == _fingerprint(str(artifact))
    manifest = tmp_path / "evaluation_partitions.json"
    assert c["partition_manifest_sha256"] == _fingerprint(str(manifest))
    rows = json.loads(manifest.read_text())["row_ordinals"]
    assert set(rows["train"]).isdisjoint(rows["validation"])
    assert set(rows["test"]).isdisjoint(rows["train"] + rows["validation"])
    assert sum(map(len, rows.values())) == 150
    assert final["baseline_metrics"]["mae"] > final["metrics"]["mae"]
