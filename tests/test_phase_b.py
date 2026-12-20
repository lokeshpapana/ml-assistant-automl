"""Phase B tests: project_id propagation, entry validation, run isolation.

Covers: workspace shell route, /ui regression, context extraction shapes,
invalid-project rejection (no orphaned runs), session/project mismatch,
event tagging, busy-guard isolation between two projects, WS helper path.
"""

import asyncio
import io
import uuid
import zipfile

import pandas as pd
import pytest
import pytest_asyncio
from conftest import approve_project_brief_for_test
from httpx import ASGITransport, AsyncClient

from backend.main import app
from backend.orchestrator import get_orchestrator
from backend.project_context import extract_run_context
from backend.ws_bus import get_event_bus


@pytest_asyncio.fixture
async def client():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac


@pytest.fixture(autouse=True)
def _store_has_table():
    """snapshot() needs the central table to exist; ensure it cheaply."""
    from backend.central_store import get_central_store

    store = get_central_store()
    try:
        store.shape()
    except Exception:
        store.load_dataframe(pd.DataFrame({"a": [1, 2], "target": [0, 1]}))


@pytest.mark.asyncio
async def test_workspace_route_and_ui_regression(client):
    r = await client.get("/workspace")
    assert r.status_code == 200
    assert "text/html" in r.headers["content-type"]
    assert "AutoML Workspace" in r.text
    # Phase B shipped honest placeholders; Phase E replaced them with real pages.
    # Either way the shell must not claim persistence it does not have.
    assert "resumable" not in r.text.lower()  # never claim "resumable" (not a durability claim we make)
    # Resume is now implemented from persisted checkpoints, so the shell exposes
    # the action and never implies the app itself was restarted into a run.
    assert "Resume" in r.text
    assert "your application restarted" not in r.text.lower()
    # every project page route is present as a real view.
    # The UI redesign consolidated the shell into these canonical views; each
    # legacy Phase-E view maps to one of them without losing its capability:
    #   overview -> home, analysis/evaluation -> report (+ compare),
    #   research/features -> model-lab pipeline & research drawers,
    #   chat, data, experiments, report -> unchanged.
    for page in ("home", "chat", "data", "lab", "experiments",
                 "monitor", "reports", "report", "compare", "code",
                 "settings", "projects", "dataset", "run"):
        assert f'id="v-{page}"' in r.text, f"missing view for {page}"

    r = await client.get("/ui")  # classic UI untouched
    assert r.status_code == 200
    assert "Interactive AutoML" in r.text


def test_extract_run_context_shapes():
    assert extract_run_context(None) == {"project_id": None, "session_id": None, "config": {}}
    flat = extract_run_context({"goal": "g", "project_id": "p"})
    assert flat["project_id"] == "p" and flat["config"] == {"goal": "g"}
    nested = extract_run_context({"project_id": "top", "config": {"goal": "g", "project_id": "n"}})
    assert nested["project_id"] == "top"  # top-level wins


def test_emit_tags_run_context():
    orch = get_orchestrator()
    orch.project_id, orch.session_id, orch.run_id = "pa", "sa", "ra"
    try:
        orch._emit({"type": "probe-phase-b"})
        ev = [e for e in get_event_bus().replay("t", all_projects=True) if e.get("type") == "probe-phase-b"][-1]
        assert (ev["project_id"], ev["session_id"], ev["run_id"]) == ("pa", "sa", "ra")
    finally:
        orch.project_id, orch.session_id, orch.run_id = None, None, None


@pytest.mark.asyncio
async def test_start_rejects_unknown_project(client):
    before = get_orchestrator().snapshot()["run_context"]
    r = await client.post("/automl/start", json={"project_id": str(uuid.uuid4()), "goal": "x"})
    assert r.status_code == 404
    after = get_orchestrator().snapshot()["run_context"]
    assert after == before  # no orphaned run started


@pytest.mark.asyncio
async def test_start_rejects_malformed_project(client):
    r = await client.post("/automl/start", json={"project_id": "not-a-uuid"})
    assert r.status_code == 400


@pytest.mark.asyncio
async def test_project_start_requires_a_ready_approved_brief(client):
    project = (
        await client.post("/projects", json={"name": f"Discovery-{uuid.uuid4().hex[:6]}"})
    ).json()
    before = get_orchestrator().snapshot()["run_context"]

    brief = await client.get(f"/projects/{project['id']}/brief")
    assert brief.status_code == 200
    assert brief.json()["can_start"] is False
    assert "project goal" in brief.json()["missing"]

    response = await client.post(
        "/automl/start",
        json={"project_id": project["id"], "goal": "Predict customer churn"},
    )
    assert response.status_code == 409
    assert "success metric (or approval to choose automatically)" in response.json()["detail"]["missing"]
    assert get_orchestrator().snapshot()["run_context"] == before

    from backend.api.automl import _validate_ws_start

    sent = []

    class FakeWS:
        async def send_json(self, payload):
            sent.append(payload)

    message = await _validate_ws_start(
        {"event": "start", "project_id": project["id"], "config": {"goal": "x"}},
        FakeWS(),
    )
    assert message is None
    assert sent[0]["status"] == "needs_project_discussion"
    assert sent[0]["code"] == 409

    approved_config = {
        "goal": "Predict customer churn",
        "dataset_source": "synthetic",
        "max_rows": 1000,
        "target_column": "churn",
        "metric": "accuracy >= 0.85",
    }
    approve_project_brief_for_test(project["id"], approved_config)
    approved = await client.get(f"/projects/{project['id']}/brief")
    assert approved.json()["can_start"] is True
    changed = await client.post(
        "/automl/start",
        json={
            "project_id": project["id"],
            "config": {**approved_config, "goal": "Different unreviewed goal"},
        },
    )
    assert changed.status_code == 409
    assert "review changed run setting: goal" in changed.json()["detail"]["missing"]


@pytest.mark.asyncio
async def test_project_evaluator_report_is_persisted(client):
    project = (
        await client.post("/projects", json={"name": f"Evaluate-{uuid.uuid4().hex[:6]}"})
    ).json()

    before = await client.get(f"/projects/{project['id']}/evaluation")
    assert before.status_code == 200
    assert before.json()["status"] == "not_evaluated"

    response = await client.post(f"/projects/{project['id']}/evaluate")
    assert response.status_code == 200
    assert response.json()["status"] == "needs_input"
    assert response.json()["questions"]

    after = await client.get(f"/projects/{project['id']}/evaluation")
    assert after.json() == response.json()


@pytest.mark.asyncio
async def test_chat_evaluation_request_uses_project_evaluator(client, monkeypatch):
    project = (
        await client.post("/projects", json={"name": f"Chat-evaluate-{uuid.uuid4().hex[:6]}"})
    ).json()
    session = (
        await client.post(
            f"/sessions?project_id={project['id']}",
            json={"name": "Evaluator test"},
        )
    ).json()
    replies = []
    orchestrator = get_orchestrator()
    monkeypatch.setattr(
        orchestrator,
        "_agent_reply",
        lambda text, pid, sid, **kwargs: replies.append((text, pid, sid, kwargs)),
    )

    result = orchestrator.handle_message(
        {
            "event": "chat",
            "message": "Evaluate my project",
            "project_id": project["id"],
            "session_id": session["id"],
        }
    )

    assert result["status"] == "ok"
    assert replies[0][3]["agent"] == "project_evaluator"
    assert "Project evaluation" in replies[0][0]
    saved = await client.get(f"/projects/{project['id']}/evaluation")
    assert saved.json()["status"] == "needs_input"


@pytest.mark.asyncio
async def test_project_export_zip_includes_registered_dataset(client):
    project = (
        await client.post("/projects", json={"name": f"Export-{uuid.uuid4().hex[:6]}"})
    ).json()
    uploaded = await client.post(
        f"/datasets?project_id={project['id']}",
        files={"file": ("customers.csv", b"age,churn\n31,0\n", "text/csv")},
    )
    assert uploaded.status_code == 201

    response = await client.get(f"/projects/{project['id']}/export.zip")
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/zip"
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        names = set(archive.namelist())
        assert "project.json" in names
        assert "datasets.json" in names
        assert "datasets/" + uploaded.json()["id"] + "/customers.csv" in names
        assert archive.read("datasets/" + uploaded.json()["id"] + "/customers.csv") == (
            b"age,churn\n31,0\n"
        )
        assert "manifest.json" in names


@pytest.mark.asyncio
async def test_registered_dataset_preview_returns_uploaded_rows(client):
    project = (
        await client.post("/projects", json={"name": f"Preview-{uuid.uuid4().hex[:6]}"})
    ).json()
    uploaded = await client.post(
        f"/datasets?project_id={project['id']}",
        files={"file": ("customers.csv", b"age,churn\n31,0\n42,1\n", "text/csv")},
    )
    assert uploaded.status_code == 201

    response = await client.get(f"/datasets/{uploaded.json()['id']}/preview?limit=1")

    assert response.status_code == 200
    assert response.json() == {
        "rows": 2,
        "columns": ["age", "churn"],
        "dtypes": {"age": "int64", "churn": "int64"},
        "preview": [{"age": 31, "churn": 0}],
        "limit": 1,
    }


@pytest.mark.asyncio
async def test_ws_start_helper_rejects_invalid():
    from backend.api.automl import _validate_ws_start

    sent = []

    class FakeWS:
        async def send_json(self, payload):
            sent.append(payload)

    before = get_orchestrator().snapshot()["run_context"]
    msg = await _validate_ws_start(
        {"event": "start", "project_id": str(uuid.uuid4()), "config": {"goal": "x"}},
        FakeWS(),
    )
    assert msg is None  # run NOT started
    assert sent and sent[0]["status"] == "error" and sent[0]["code"] == 404
    assert get_orchestrator().snapshot()["run_context"] == before


@pytest.mark.asyncio
async def test_session_project_mismatch_rejected(client):
    # NOTE: POST /sessions has a pre-existing response-serialization bug
    # (returns MetaData instead of dict; untouched per minimal-change rule),
    # so the session row is created directly.
    from uuid import UUID

    from backend.database import async_session_maker
    from backend.database.models import Session as SessionRow

    suffix = uuid.uuid4().hex[:6]
    pa = (await client.post("/projects", json={"name": f"PhaseB-C-{suffix}"})).json()["id"]
    pb = (await client.post("/projects", json={"name": f"PhaseB-D-{suffix}"})).json()["id"]
    async with async_session_maker() as db:
        row = SessionRow(project_id=UUID(pb), name="s1")
        db.add(row)
        await db.commit()
        await db.refresh(row)
        sid = str(row.id)
    r = await client.post("/automl/start", json={"project_id": pa, "session_id": sid, "goal": "x"})
    assert r.status_code == 400


@pytest.mark.asyncio
async def test_two_project_runs_stay_isolated(client):
    orch = get_orchestrator()
    bus = get_event_bus()
    suffix = uuid.uuid4().hex[:6]
    ida = (await client.post("/projects", json={"name": f"PhaseB-A-{suffix}"})).json()["id"]
    idb = (await client.post("/projects", json={"name": f"PhaseB-B-{suffix}"})).json()["id"]

    def tiny_cfg(tag):
        return {
            "goal": f"Phase B probe {tag}",
            "dataset_source": "synthetic",
            "max_rows": 300,
            "max_iterations": 50,  # long enough to observe busy-guard
            "target_column": "target",
        }

    approve_project_brief_for_test(ida, tiny_cfg("A"))
    approve_project_brief_for_test(idb, tiny_cfg("B"))

    async def wait_state(*states, timeout=120):
        for _ in range(int(timeout / 0.2)):
            if orch.state in states:
                return orch.state
            await asyncio.sleep(0.2)
        raise AssertionError(f"orchestrator stuck in {orch.state}")

    # A starts via REST (validated path).
    r = await client.post("/automl/start", json={"project_id": ida, "config": tiny_cfg("A")})
    assert r.status_code == 200 and r.json()["status"] == "started"
    await wait_state("DATA_FETCH", "RESEARCH", "TRAINING")
    assert orch.snapshot()["run_context"]["project_id"] == ida
    run_a = orch.snapshot()["run_context"]["run_id"]
    assert run_a

    # B starts while A runs -> busy, no orphan, A's context intact.
    r = await client.post("/automl/start", json={"project_id": idb, "config": tiny_cfg("B")})
    assert r.json()["status"] == "busy"
    assert orch.snapshot()["run_context"]["project_id"] == ida

    # Stop A, wait for PAUSED, then start B via WS-shaped message (merge path).
    orch.request_stop()
    await wait_state("PAUSED", "DONE", "FAILED")
    res = orch.handle_message({"event": "start", "project_id": idb, "config": tiny_cfg("B")})
    assert res["status"] == "started"
    for _ in range(100):
        ctx = orch.snapshot()["run_context"]
        if ctx["run_id"] and ctx["run_id"] != run_a:
            break
        await asyncio.sleep(0.2)
    assert ctx["project_id"] == idb and ctx["run_id"] != run_a

    # Isolation: every tagged event belongs to exactly one project; B has none of A's.
    events_a = [e for e in bus.replay("t", all_projects=True) if e.get("run_id") == run_a]
    assert events_a, "expected tagged events for run A"
    assert all(e.get("project_id") == ida for e in events_a)
    assert not [e for e in bus.replay("t", all_projects=True) if e.get("project_id") == idb and e.get("run_id") == run_a]

    orch.request_stop()
    await wait_state("PAUSED", "DONE", "FAILED")
