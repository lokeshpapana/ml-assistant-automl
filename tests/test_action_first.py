"""Use the real workspace HTTP and WebSocket routes with isolated local storage.

The test never reads the developer's database/uploads or calls cloud providers.
The offline command router is deterministic; model training and predictions are real.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


SCENARIO = r'''
import json
from pathlib import Path
from fastapi.testclient import TestClient
from backend.main import app
from backend import runlog
from backend.agents import ml_workflow as wf
from backend.agents.llm import LocalLLM

def forbidden(*args, **kwargs):
    raise AssertionError("External research/provider was called during local actions")

wf.research_bundle = forbidden
wf.search_papers = forbidden
wf._search = forbidden
LocalLLM.chat_json = forbidden
LocalLLM.chat_with_tools = forbidden

def create(client, name):
    r = client.post("/projects", json={"name": name})
    assert r.status_code == 201, r.text
    pid = r.json()["id"]
    r = client.post("/sessions", params={"project_id": pid}, json={"name": "Action-first"})
    assert r.status_code == 201, r.text
    return pid, r.json()["id"]

def chat(client, pid, sid, message):
    r = client.post("/api/chat", json={"message": message, "project_id": pid, "session_id": sid})
    assert r.status_code == 200, r.text
    return r.json()["text"]

def runs(client, pid):
    r = client.get("/runs", params={"project_id": pid})
    assert r.status_code == 200, r.text
    return r.json()["runs"]

def upload(client, pid, sid, filename, text):
    r = client.post("/datasets", params={"project_id": pid, "session_id": sid},
                    files={"file": (filename, text.encode(), "text/csv")})
    assert r.status_code == 201, r.text
    return r.json()

def completed(client, pid, metric, expected_trials):
    rs = runs(client, pid)
    assert len(rs) == 1, rs
    result = rs[0]
    assert result["status"] == "done", result
    best = result["best"]
    assert best["metrics"][metric] >= 0, best
    assert len(best["trials"]) == expected_trials, best
    artifact = client.get("/models/" + best["model_id"] + "/artifact")
    assert artifact.status_code == 200 and len(artifact.content) > 100
    detail = client.get("/runs/" + result["run_id"] + "/diagnostics").json()
    assert detail["evidence_scope"] == "recorded_holdout"
    assert detail["stored_metrics"] == best["metrics"]
    return result

import secrets
import os
from backend.auth import write_credential
owner_password = secrets.token_urlsafe(24)
write_credential(Path(os.environ["AUTOML_AUTH_FILE"]), owner_password)

with TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 50000), headers={"origin":"http://127.0.0.1"}) as client:
    assert client.post("/auth/login", data={"password":owner_password}, follow_redirects=False).status_code == 303
    html = client.get("/static/workspace.html")
    assert html.status_code == 200 and "action-first-v2" in html.text
    js = client.get("/static/workspace.chat.js")
    assert "Draft prediction" in js.text and js.status_code == 200 and '["Run local demo", "Run the synthetic classification demo", 1]' in js.text
    # User-equivalent WebSocket route, from one click, with real progress.
    pid, sid = create(client, "Demo test")
    with client.websocket_connect("ws://127.0.0.1/ws/automl?project_id=" + pid) as ws:
        assert ws.receive_json()["type"] == "snapshot"
        ws.send_json({"event": "chat", "message": "Run the synthetic classification demo",
                      "project_id": pid, "session_id": sid})
        progress = []
        while True:
            event = ws.receive_json()
            if event["type"] == "chat_progress":
                progress.append(event["text"])
            elif event["type"] == "chat_response":
                report = event["text"]
                break
            elif event["type"] == "ack" and event.get("status") == "error":
                raise AssertionError(event)
        assert any("Validating" in text for text in progress), progress
        assert sum("Training" in text for text in progress) == 3
        assert any("held-out" in text for text in progress), progress
    assert "Experiment completed" in report and "Action executed locally" in report, report
    assert "no LLM or external search required" in report and "No external research" in report, report
    assert "Prediction executed" in report and "Synthetic sample" in report, report
    demo = completed(client, pid, "macro_f1", 3)
    assert "Synthetic classification demo" in chat(client, pid, sid, "List datasets")
    assert "280 rows" in chat(client, pid, sid, "Show dataset profile")
    assert "macro_f1" in chat(client, pid, sid, "Show saved run metrics")
    assert demo["run_id"] in chat(client, pid, sid, "List runs")
    assert "done" in chat(client, pid, sid, "Show run status")
    assert demo["best"]["model_id"] in report  # exact run artifact, not a later model
    assert demo["best"]["metrics"]["macro_f1"] > 0.7, demo
    result = chat(client, pid, sid, 'Predict with saved model: {"temperature": 25, "load": 0.7}')
    assert "Prediction executed" in result, result
    result = chat(client, pid, sid, 'Predict with saved model: {"wrong": 25}')
    assert "No prediction made" in result
    assert len(runs(client, pid)) == 1
    history = client.get("/sessions/" + sid + "/messages").json()["messages"]
    assert any("Experiment completed" in m["text"] for m in history)
    print("DEMO", demo["run_id"], demo["best"]["metrics"], "progress", len(progress), "model", demo["best"]["model_id"])

    # Actual uploaded dataset -> one natural instruction -> completed run.
    pid, sid = create(client, "Uploaded data")
    csv = "time_step,temperature,load,demand\n" + "\n".join(f"{i},{i / 5:.2f},{i % 9},{5 + 2 * i / 5 + 3 * (i % 9):.2f}" for i in range(160))
    upload(client, pid, sid, "demand.csv", csv)
    # Unknown target and guidance-only should not register an experiment.
    missing = chat(client, pid, sid, "Train my uploaded dataset to predict bogus using MAE")
    assert "Which target column" in missing and not runs(client, pid), missing
    result = chat(client, pid, sid, "How should I train my uploaded dataset to predict demand using MAE?")
    assert "Experiment completed" not in result and not runs(client, pid), result
    # The original typo is corrected by a single answer from the choices.
    result = chat(client, pid, sid, "demand")
    assert "Experiment completed" in result and "Action executed locally" in result, result
    actual = completed(client, pid, "mae", 2)
    assert actual["best"]["metrics"]["mae"] < 5
    pred = client.post("/models/" + actual["best"]["model_id"] + "/predict",
                       json={"rows": [{"time_step": 51, "temperature": 10.2, "load": 2}]})
    assert pred.status_code == 200 and pred.json()["source"] == "saved_model", pred.text
    print("UPLOADED", actual["run_id"], actual["best"]["metrics"], "prediction", pred.json()["predictions"])
    assert f"Prediction draft: Predict with run {actual['run_id']}:" in result
    draft_line = next(line for line in result.splitlines() if line.startswith("Prediction draft: "))
    assert draft_line.endswith("}") and "Automatic checks" not in draft_line
    assert '"time_step": <value>' in result and '"demand": <value>' not in result
    rows = {"time_step": 51, "temperature": 10.2, "load": 2}
    payload = json.dumps(rows)
    exact = chat(client, pid, sid, f"Predict with run {actual['run_id']}: {payload}")
    assert actual["best"]["model_id"] in exact and "No model was retrained" in exact, exact
    assert json.dumps(pred.json()["predictions"]) in exact, exact
    invalid_draft = chat(client, pid, sid, f"Predict with run {actual['run_id']}: " + '{"temperature": <value>}')
    assert "Supply valid JSON" in invalid_draft and "No prediction made" in invalid_draft
    unknown_run = chat(client, pid, sid, "Predict with run run-000000000000: " + payload)
    assert "No prediction made" in unknown_run and "Prediction executed" not in unknown_run
    # Train a second, deliberately shifted target using the same input columns.
    # A wrong/latest-model substitution would otherwise return a plausible value.
    shifted = "time_step,temperature,load,demand\n" + "\n".join(
        f"{i},{i / 5:.2f},{i % 9},{105 + 2 * i / 5 + 3 * (i % 9):.2f}" for i in range(160))
    upload(client, pid, sid, "shifted.csv", shifted)
    second = chat(client, pid, sid, 'Train dataset "shifted.csv" to predict demand using MAE')
    assert "Experiment completed" in second, second
    saved = runs(client, pid)
    assert len(saved) == 2 and all(r["status"] == "done" for r in saved)
    newer = next(r for r in saved if r["run_id"] != actual["run_id"])
    new_pred = client.post("/models/" + newer["best"]["model_id"] + "/predict", json={"rows": [rows]}).json()
    assert abs(new_pred["predictions"][0] - pred.json()["predictions"][0]) > 90
    ambiguous = chat(client, pid, sid, "Predict with saved model: " + payload)
    assert "More than one completed saved model" in ambiguous and "No prediction made" in ambiguous
    assert actual["run_id"] in ambiguous and newer["run_id"] in ambiguous
    assert "demand.csv" in ambiguous and "shifted.csv" in ambiguous
    old_pred = chat(client, pid, sid, f"Predict with run {actual['run_id']}: {payload}")
    recent_pred = chat(client, pid, sid, f"Predict with run {newer['run_id']}: {payload}")
    assert actual["best"]["model_id"] in old_pred and json.dumps(pred.json()["predictions"]) in old_pred
    assert newer["best"]["model_id"] in recent_pred and json.dumps(new_pred["predictions"]) in recent_pred
    explicit_artifact = chat(client, pid, sid, f"Predict with model {actual['best']['model_id']}: {payload}")
    assert actual["best"]["model_id"] in explicit_artifact and json.dumps(pred.json()["predictions"]) in explicit_artifact
    selected_file = Path(actual["best"]["model_path"])
    backup_file = selected_file.with_suffix(".temporary-test-backup")
    assert selected_file.is_file() and not backup_file.exists()
    selected_file.rename(backup_file)
    try:
        missing = chat(client, pid, sid, f"Predict with run {actual['run_id']}: {payload}")
        assert "artifact is missing" in missing and "No prediction made" in missing
        assert "Prediction executed" not in missing and newer["best"]["model_id"] not in missing
    finally:
        backup_file.rename(selected_file)
    second_sid = client.post("/sessions", params={"project_id": pid}, json={"name": "Other session"}).json()["id"]
    other_session = chat(client, pid, second_sid, f"Predict with run {actual['run_id']}: {payload}")
    assert "No prediction made" in other_session and "Prediction executed" not in other_session
    other_session = chat(client, pid, second_sid, f"Predict with model {actual['best']['model_id']}: {payload}")
    assert "no prediction made" in other_session.lower() and "Prediction executed" not in other_session
    assert len(runs(client, pid)) == 2
    print("EXACT-RUN REUSE: old", pred.json()["predictions"], "new", new_pred["predictions"],
          "ambiguity and cross-session refused; no retraining")
    uploaded_model_id, uploaded_run_id = actual["best"]["model_id"], actual["run_id"]

    # Two datasets must be disambiguated; an explicit named dataset resolves it.
    pid, sid = create(client, "Ambiguous")
    upload(client, pid, sid, "first.csv", csv)
    upload(client, pid, sid, "second.csv", csv)
    result = chat(client, pid, sid, "Train my uploaded dataset to predict demand using MAE")
    assert "Which dataset" in result and not runs(client, pid), result
    result = chat(client, pid, sid, "first.csv")
    assert "Experiment completed" in result, result
    completed(client, pid, "mae", 2)

    # Another project/session cannot use the first project's saved artifacts.
    pid, sid = create(client, "Empty project")
    result = chat(client, pid, sid, 'Predict with saved model: {"temperature": 25, "load": 0.7}')
    assert "No completed saved model" in result, result
    for selector in ("run " + uploaded_run_id, "model " + uploaded_model_id):
        result = chat(client, pid, sid, f"Predict with {selector}: {payload}")
        assert "no prediction made" in result.lower() and "Prediction executed" not in result
    result = chat(client, pid, sid, "Train my uploaded dataset to predict demand using MAE")
    assert "No matching ready dataset" in result and not runs(client, pid), result
    invalid_pid = pid
    race_pid, race_sid = create(client, "Concurrency test")

# Direct service calls must not depend only on the route ownership validation.
import asyncio
from backend.agents.action_first import execute_local_action
from backend.database import async_session_maker
from backend.database.models import Experiment
from sqlalchemy import select
from backend.config import settings

async def concurrency_check():
    wrong = await execute_local_action("Run the synthetic classification demo", invalid_pid, race_sid)
    assert "does not belong" in wrong
    assert not (Path(settings.upload_dir) / invalid_pid / "synthetic").exists()
    started = asyncio.Event()
    release = asyncio.Event()
    async def progress(text):
        if text.startswith("Validating"):
            started.set()
            await release.wait()
    first = asyncio.create_task(execute_local_action("Run the synthetic classification demo", race_pid, race_sid, progress))
    await asyncio.wait_for(started.wait(), 10)
    second = await execute_local_action("Run the synthetic classification demo", race_pid, race_sid)
    assert "already running" in second and "No duplicate" in second, second
    release.set()
    reply = await first
    assert "Experiment completed" in reply and "Prediction executed" in reply, reply
    async with async_session_maker() as db:
        experiments = list(await db.scalars(select(Experiment).where(Experiment.project_id == __import__('uuid').UUID(race_pid))))
        assert len(experiments) == 1
    print("CONCURRENT REQUESTS: single persisted experiment; cross-project direct call rejected")
asyncio.run(concurrency_check())

print("ACTION-FIRST SMOKE PASSED")
'''


def test_real_action_first_workflow(tmp_path):
    root = Path(__file__).resolve().parents[1]
    env = {**os.environ, "DATABASE_URL": "sqlite+aiosqlite:///" + (tmp_path / "action.db").as_posix(),
           "UPLOAD_DIR": str(tmp_path / "uploads"), "AUTOML_OUTPUT_DIR": str(tmp_path / "outputs"),
           "CENTRAL_STORE_PATH": str(tmp_path / "central.duckdb"),
           "MLFLOW_TRACKING_URI": str(tmp_path / "mlruns"), "LLM_PROVIDER": "local",
           "DEBUG": "false", "LLM_FALLBACK_PROVIDER": "none", "LOCAL_LLM_BASE_URL": "http://127.0.0.1:9",
           "LLM_RATE_LIMIT_REQUESTS": "60", "AUTOML_AUTH_FILE": str(tmp_path / "owner-auth.json")}
    result = subprocess.run([sys.executable, "-B", "-c", SCENARIO], cwd=root, env=env,
                            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=180)
    print(result.stdout)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "ACTION-FIRST SMOKE PASSED" in result.stdout
