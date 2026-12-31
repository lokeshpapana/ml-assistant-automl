import asyncio
import hashlib
import json
import re
from pathlib import Path

import httpx
import pytest

from backend.research import dataset_catalog as catalog
from backend.research import dataset_sample as sample
from backend.research import evidence


HF = {"id": "test-org/iris", "private": False, "gated": False, "sha": "a" * 40,
      "cardData": {"license": "cc-by-4.0"}, "description": "Fictional fixture."}


def catalog_reply(request):
    assert "authorization" not in request.headers
    assert "cookie" not in request.headers
    host, path = request.url.host, request.url.path
    if host == "www.openml.org" and "/list/" in path:
        return httpx.Response(200, json={"data": {"dataset": [
            {"did": "5", "name": "iris", "version": "1", "status": "active", "quality": [
                {"name": "NumberOfInstances", "value": "150"},
                {"name": "NumberOfFeatures", "value": "5"},
                {"name": "NumberOfMissingValues", "value": "0"}]},
            {"did": "6", "name": "wrong", "status": "active"}]}})
    if host == "www.openml.org" and path.endswith("/5"):
        return httpx.Response(200, json={"data_set_description": {"id": "5", "name": "iris", "status": "active",
                                                                        "version": "1", "licence": "CC0", "format": "ARFF",
                                                                        "default_target_attribute": "class", "url": "https://malicious.invalid/a"}})
    if host == "www.openml.org" and path.endswith("/6"):
        return httpx.Response(200, json={"data_set_description": {"id": "999", "name": "wrong"}})
    if host == "huggingface.co" and path == "/api/datasets":
        return httpx.Response(200, json=[HF, {**HF, "id": "test-org/private", "private": True},
                                            {**HF, "id": "test-org/gated", "gated": "auto"},
                                            {**HF, "id": ".."}, {**HF, "id": "test-org/no-license",
                                                                    "cardData": {}}])
    if host == "huggingface.co" and path.endswith("/iris"):
        return httpx.Response(200, json=HF)
    if host == "huggingface.co" and path.endswith("/no-license"):
        return httpx.Response(200, json={**HF, "id": "test-org/no-license", "cardData": {}})
    if host == "api.datacite.org":
        assert request.url.params["query"] == 'types.resourceTypeGeneral:Dataset AND "iris"'
        dto = {"id": "10.1234/iris", "attributes": {"doi": "10.1234/iris", "types": {"resourceTypeGeneral": "Dataset"},
                                                 "titles": [{"title": "Synthetic Iris Metadata"}], "publicationYear": 2024,
                                                 "rightsList": [{"rightsIdentifier": "cc0-1.0"}], "formats": ["CSV"],
                                                 "url": "http://169.254.169.254/latest"}}
        return httpx.Response(200, json={"data": [dto, {**dto, "id": "10.1234/not-iris"}]})
    raise AssertionError(f"Unexpected request {host}{path}")


async def mock_report(query="iris"):
    async with httpx.AsyncClient(transport=httpx.MockTransport(catalog_reply)) as client:
        return await catalog.collect_dataset_evidence(query, client=client)


def test_catalog_sources_identity_and_not_content_claim():
    receipt = asyncio.run(mock_report())
    records = receipt["datasets"]
    assert [(r["source"], r["identifier"]) for r in records] == [
        ("openml", "5"), ("huggingface", HF["id"]), ("huggingface", "test-org/no-license"), ("datacite", "10.1234/iris")]
    assert all(not r["inspected_data"] and len(r["metadata_sha256"]) == 64 for r in records)
    assert records[0]["rows_reported"] == 150 and records[0]["columns_reported"] == 5
    assert records[0]["target_suggestion"] == "class"
    assert records[1]["status"] == "identity_verified" and sample.can_gather(records[1])
    assert records[2]["license_status"] == "unknown" and not sample.can_gather(records[2])
    assert records[3]["source_url"] == "https://doi.org/10.1234/iris"
    rendered = catalog.render_dataset_report(receipt)
    assert "No files were downloaded" in rendered and "not declared" in rendered
    for r in records:
        expected = hashlib.sha256(json.dumps({k: v for k,v in r.items() if k not in {"metadata_sha256","evidence_id"}},
                sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()
        assert r["metadata_sha256"] == expected


def test_catalog_timeout_redirect_size_and_query_guard():
    hosts = []
    def bad(request):
        hosts.append(request.url.host)
        if request.url.host == "api.datacite.org":
            return httpx.Response(302, headers={"Location": "http://169.254.169.254/"})
        if request.url.host == "huggingface.co":
            return httpx.Response(200, content=b"x" * (catalog.MAX_RESPONSE_BYTES + 1))
        raise httpx.ReadTimeout("fixture")
    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(bad)) as client:
            result = await catalog.collect_dataset_evidence("iris", client=client)
            assert result["datasets"] == [] and all(s["status"] == "unavailable" for s in result["catalogs"].values())
            assert set(hosts) == {"api.datacite.org", "huggingface.co", "www.openml.org"}
            for term in ["api_key: test", "private@contact.invalid", "https://host.invalid/private", "C:/private.csv"]:
                with pytest.raises(ValueError):
                    await catalog.collect_dataset_evidence(term, client=client)
    asyncio.run(run())


PAYLOAD = {"features": [{"name": "x"}, {"name": "label"}], "rows": [
    {"row_idx": 0, "row": {"x": 1, "label": "yes"}, "truncated_cells": []},
    {"row_idx": 1, "row": {"x": 2, "label": None}, "truncated_cells": []},
    {"row_idx": 2, "row": {"x": 1, "label": "yes"}, "truncated_cells": []}]}


def sample_reply(request):
    assert "authorization" not in request.headers and "cookie" not in request.headers
    if request.url.host == "huggingface.co":
        assert request.url.path == "/api/datasets/test-org/iris"
        return httpx.Response(200, json=HF)
    assert request.url.host == "datasets-server.huggingface.co"
    assert request.url.params["dataset"] == HF["id"]
    if request.url.path == "/splits":
        return httpx.Response(200, json={"splits": [{"dataset": HF["id"], "config": "default", "split": "train"}]})
    assert request.url.path == "/rows"
    assert request.url.params["config"] == "default"
    assert request.url.params["length"] == "100"
    assert request.url.params["offset"] == "0"
    assert request.url.params["split"] == "train"
    return httpx.Response(200, json=PAYLOAD)


async def mock_sample(candidate):
    async with httpx.AsyncClient(transport=httpx.MockTransport(sample_reply)) as client:
        return await sample.gather_sample(candidate, client=client)


def test_bounded_sample_validation_and_changed_identity():
    report = asyncio.run(mock_report())
    candidate = report["datasets"][1]
    data, audit = asyncio.run(mock_sample(candidate))
    assert audit["sha256"] == hashlib.sha256(data).hexdigest()
    assert audit["rows"] == 3 and audit["columns"] == 2 and audit["null_cells"] == 1 and audit["exact_duplicate_rows"] == 1
    assert "not independently verified" in audit["source_revision_verification"]
    assert json.loads(data) == [x["row"] for x in PAYLOAD["rows"]]
    async def changed():
        def handler(request):
            assert request.url.host == "huggingface.co"
            return httpx.Response(200, json={**HF,"sha":"b"*40})
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            with pytest.raises(ValueError, match="changed"):
                await sample.gather_sample(candidate, client=client)
            with pytest.raises(ValueError, match="eligible"):
                await sample.gather_sample({**candidate, "license_declared": ["other"]}, client=client)
    asyncio.run(changed())


@pytest.mark.parametrize("badrow", [
    {"row_idx": 1, "row": {"x": 1, "label":"x"}},
    {"row_idx": 0, "row": {"x": 1, "label": ["nested"]}},
    {"row_idx": 0, "row": {"x": 1}},
    {"row_idx": 0, "row": {"x": 1, "label":"x"}, "truncated_cells": ["label"]},
])
def test_invalid_sample_never_normalized_silently(badrow):
    with pytest.raises(ValueError):
        sample._validate_rows({**PAYLOAD, "rows": [badrow]})


def test_exact_europe_pmc_identity_no_unknown_ids():
    def handler(request):
        assert request.url.host == "www.ebi.ac.uk"
        assert request.url.params["query"] == "SRC:MED AND EXT_ID:12345"
        return httpx.Response(200, json={"resultList": {"result": [{"source":"MED","id":"12345",
                "title":"Fixture title", "abstractText":"<p>Fixture abstract</p>", "pubYear":"2024","pubType":"Journal Article"}]}})
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        results = evidence.verify_candidates([{"source":"europe_pmc","pmid":"12345","title":"Fixture title"},
                                               {"source":"europe_pmc","pmid":"invalid","title":"Unknown"}], client=client)
    assert results[0]["status"] == "identity_verified"
    assert results[0]["source_url"] == "https://europepmc.org/article/MED/12345"
    assert results[0]["abstract"] == "Fixture abstract"
    assert results[1]["status"] == "unverified"


def test_actual_chat_route_scoping_and_selected_sample(monkeypatch):
    from conftest import authenticated_test_client
    from backend.main import app
    from backend.api import automl
    from backend.research import dataset_receipts as receipts
    from backend.config import settings
    from backend import llm_usage
    # Isolate the process-wide limiter without changing actual runtime limits.
    monkeypatch.setattr(llm_usage, "llm_usage_guard", llm_usage.LLMUsageGuard())
    calls = []
    async def discover(topic):
        calls.append(("catalog", topic))
        return await mock_report(topic)
    async def gather(candidate):
        calls.append(("sample", candidate["identifier"]))
        return await mock_sample(candidate)
    monkeypatch.setattr(receipts, "collect_dataset_evidence", discover)
    monkeypatch.setattr(receipts, "gather_sample", gather)
    monkeypatch.setattr(automl, "_website_agent", None)
    monkeypatch.setattr(automl, "_runtime_llm_selection", None)
    with authenticated_test_client(app) as c:
        pid = c.post("/projects", json={"name":"Private fixture", "description":"PRIVATE PROJECT TERMS"}).json()["id"]
        sid = c.post("/sessions", params={"project_id":pid}, json={"name":"test"}).json()["id"]
        other = c.post("/projects", json={"name":"Other project"}).json()["id"]
        sid2 = c.post("/sessions", params={"project_id":other}, json={"name":"other"}).json()["id"]
        def chat(message, p=pid, s=sid):
            r = c.post("/api/chat", json={"message":message, "project_id":p,"session_id":s})
            assert r.status_code==200, r.text
            return r.json()["text"]
        assert "No current matching" in chat("Confirm gather sample D2")
        assert calls == []
        result = chat("Find datasets for: iris")
        assert "Dataset discovery receipt" in result and "No files were downloaded" in result
        assert "Gather sample D2" in result and "Gather sample D3" not in result
        assert calls == [("catalog", "iris")]
        rid = re.search(r"Report ID: `([0-9a-f-]+)`",result)[1]
        assert c.get(f"/sessions/{sid}/dataset-evidence/{rid}", params={"project_id":pid}).status_code == 200
        assert c.get(f"/sessions/{sid}/dataset-evidence/{rid}", params={"project_id":other}).status_code == 404
        assert "No dataset discovery" in chat("Show latest dataset search",other,sid2)
        assert "cannot be gathered safely" in chat("Gather sample D3")
        assert "To gather this sample, reply: Confirm gather sample D2" in chat("Gather sample D2")
        assert calls == [("catalog","iris")]
        assert "No current matching" in chat("Confirm gather sample D2", other, sid2)
        assert "No current matching" in chat("Confirm gather sample D1")
        assert c.get("/datasets",params={"project_id":pid}).json()["total"] == 0
        saved = chat("Confirm gather sample D2")
        assert "Public sample saved and verified locally" in saved
        assert calls == [("catalog","iris"),("sample",HF["id"])]
        data = c.get("/datasets", params={"project_id":pid}).json()
        assert data["total"] == 1
        row = data["items"][0]
        assert row["name"].startswith("PUBLIC SAMPLE ONLY") and row["rows"] == 3 and row["columns"] == 2
        audit = row["profile"]["acquisition"]
        path = Path(row["file_path"])
        assert path.parent == Path(settings.upload_dir) / pid
        assert audit["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
        assert audit["sample_only"] and not audit["training_eligible"] and audit["parser_values_matched"]
        assert c.post(f"/datasets/{row['id']}/stage", params={"project_id":pid}).status_code == 400
        assert c.post("/experiments", params={"project_id":pid}, json={"name":"sample not training",
                                                                      "dataset_id":row["id"]}).status_code == 400
        assert c.post("/ml/dataset-acquisition/acquire", json={"source_dataset_id":row["id"]}).status_code == 400
        assert c.post("/ml/experiments", params={"project_id":pid}, json={"name":"sample not training",
                                                                        "dataset_id":row["id"]}).status_code == 400
        profile = c.post(f"/ml/datasets/{row['id']}/profile", json={}).json()["profile"]
        assert profile["acquisition"]["sample_only"] is True
        assert c.get(f"/datasets/{row['id']}").json()["profile"]["acquisition"]["sample_only"] is True
        assert c.post(f"/datasets/{row['id']}/stage", params={"project_id":pid}).status_code == 400
        assert c.get("/runs",params={"project_id":pid}).json().get("runs",[]) == []
        assert "No current matching" in chat("Confirm gather sample D2")
        assert "already gathered" in chat("Gather sample D2")
        assert len(calls) == 2


def test_readback_value_coercion_blocked():
    import pandas as pd
    from backend.research.dataset_receipts import _validate_readback_values
    with pytest.raises(ValueError, match="change"):
        _validate_readback_values(pd.DataFrame({"code":[1]}), [{"code":"001"}])
    assert _validate_readback_values(pd.DataFrame({"x":[1.0, None]}), [{"x":1},{"x":None}]) == 1
