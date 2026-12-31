"""Optional live Browser UI acceptance smoke for the action-first AutoML prototype.

Run with a Python that has Playwright and Microsoft Edge installed. The server uses
the project's own Python and a throwaway SQLite DB; it never reads user projects.
"""
from __future__ import annotations

import json
import os
import socket
import secrets
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from urllib.error import URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

from playwright.sync_api import sync_playwright
from backend.auth import write_credential

ROOT = Path(__file__).resolve().parents[1]


def request(base, path, data=None):
    body = json.dumps(data).encode() if data is not None else None
    req = Request(base + path, data=body, headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=5) as response:
        return json.load(response)


def main():
    with tempfile.TemporaryDirectory(prefix="automl-action-ui-") as temp:
        root = Path(temp)
        password = secrets.token_urlsafe(24)
        credential = root / "owner.json"
        write_credential(credential, password)
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        base = f"http://127.0.0.1:{port}"
        candidate = ROOT / ".venv" / "Scripts" / "python.exe"
        python = str(candidate) if candidate.exists() else sys.executable
        env = {**os.environ, "DATABASE_URL": "sqlite+aiosqlite:///" + (root / "ui.db").as_posix(),
               "UPLOAD_DIR": str(root / "uploads"), "AUTOML_OUTPUT_DIR": str(root / "outputs"),
               "CENTRAL_STORE_PATH": str(root / "central.duckdb"), "CENTRAL_STORE_IN_MEMORY": "true",
               "MLFLOW_TRACKING_URI": str(root / "mlruns"), "LLM_PROVIDER": "local",
               "LLM_FALLBACK_PROVIDER": "none", "INTELLIGENT_MODE": "false",
               "DEBUG": "false", "PYTHONDONTWRITEBYTECODE": "1", "AUTOML_AUTH_FILE": str(credential)}
        with (root / "server.log").open("w", encoding="utf-8") as log:
            proc = subprocess.Popen([python, "-B", "-m", "uvicorn", "backend.main:app",
                                     "--host", "127.0.0.1", "--port", str(port)], cwd=ROOT, env=env,
                                    stdout=log, stderr=subprocess.STDOUT,
                                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            try:
                until = time.monotonic() + 60
                while time.monotonic() < until:
                    if proc.poll() is not None:
                        raise RuntimeError("Temporary server exited before startup")
                    try:
                        if request(base, "/health")["status"] == "healthy":
                            break
                    except (URLError, TimeoutError):
                        time.sleep(0.3)
                else:
                    raise RuntimeError("Temporary server startup timed out")
                with sync_playwright() as play:
                    executable = shutil.which("chromium") or shutil.which("google-chrome")
                    browser = play.chromium.launch(executable_path=executable, headless=True, args=["--no-sandbox"]) if executable else play.chromium.launch(channel="msedge", headless=True)
                    page = browser.new_page(viewport={"width": 1440, "height": 900})
                    # The existing page can reference a chart CDN. This test
                    # blocks it and all other non-local network traffic.
                    def restrict(route):
                        parsed = urlparse(route.request.url)
                        if parsed.hostname == "127.0.0.1" and parsed.port == port:
                            route.continue_()
                        else:
                            route.abort()
                    page.route("**/*", restrict)
                    errors = []
                    page.on("pageerror", lambda exc: errors.append(str(exc)))
                    page.goto(base + "/static/workspace.html", wait_until="domcontentloaded")
                    assert page.url == base + "/auth/login"
                    assert page.request.get(base + "/projects").status == 401
                    page.get_by_label("Owner password").fill(password)
                    page.get_by_role("button", name="Sign in").click()
                    page.wait_for_url(base + "/static/workspace.html")
                    assert page.request.get(base + "/auth/status").json()["authenticated"]
                    def authenticated_request(path, data=None):
                        result = (page.request.post(base + path, data=data, headers={"origin": base})
                                  if data is not None else page.request.get(base + path))
                        assert result.ok, result.text()
                        return result.json()
                    project = authenticated_request("/projects", {"name": "Action-first UI smoke"})
                    pid = project["id"]
                    authenticated_request("/sessions?project_id=" + pid, {"name": "Demo"})
                    page.goto(base + "/static/workspace.html#/projects/" + pid + "/chat", wait_until="domcontentloaded")
                    button = page.locator("#chatSugs").get_by_role("button", name="Run local demo", exact=True)
                    button.wait_for(state="visible", timeout=30000)
                    page.wait_for_function("document.getElementById('sendBtn').disabled === false")
                    page.locator("#chatSugs").get_by_role("button", name="Find public datasets", exact=True).click()
                    assert page.locator("#chatInput").input_value() == "Find datasets for: "
                    assert not page.locator("#chatThread .msg").count()
                    page.locator("#chatInput").fill("")
                    started = time.monotonic()
                    button.click()
                    page.locator("#chatThread").get_by_text("Experiment completed", exact=True).wait_for(timeout=120000)
                    receipt = page.locator("#chatThread").inner_text()
                    assert "Action executed locally" in receipt and "Prediction executed" in receipt
                    assert "held-out macro_f1" in receipt
                    assert not errors, errors
                    elapsed = time.monotonic() - started
                    records = authenticated_request("/runs?project_id=" + pid)["runs"]
                    assert len(records) == 1 and records[0]["status"] == "done"
                    assert records[0]["best"]["model_id"] in receipt
                    page.reload(wait_until="domcontentloaded")
                    page.locator("#chatThread").get_by_text("Experiment completed", exact=True).wait_for(timeout=30000)
                    assert "Prediction executed" in page.locator("#chatThread").inner_text()
                    for question, evidence in (("List datasets", "Datasets in this project"),
                                               ("Show dataset profile", "280 rows"),
                                               ("Show saved run metrics", "Recorded held-out metrics"),
                                               ("Show run status", "Latest saved run")):
                        page.locator("#chatInput").fill(question)
                        page.locator("#sendBtn").click()
                        page.locator("#chatThread .msg.a").last.get_by_text(evidence, exact=False).wait_for(timeout=30000)
                        page.wait_for_function("document.getElementById('sendBtn').disabled === false")
                    assert len(authenticated_request("/runs?project_id=" + pid)["runs"]) == 1
                    print("UI smoke: public search drafts; four model-free reads; one actual training click; persisted receipt; no page errors")
                    print("UI elapsed:", round(elapsed, 3), "s; held-out metrics:", records[0]["best"]["metrics"])
                    # Real interactive disambiguation: one uploaded dataset
                    # selection and one target selection, then automatic training.
                    second = authenticated_request("/projects", {"name": "Action-first uploaded UI smoke"})
                    second_pid = second["id"]
                    second_session = authenticated_request("/sessions?project_id=" + second_pid, {"name": "Uploaded"})["id"]
                    csv = ("feature,demand\n" + "\n".join(f"{i / 5:.2f},{5 + 2 * i / 5:.2f}" for i in range(100))).encode()
                    for filename in ("first.csv", "second.csv"):
                        upload = page.request.post(base + "/datasets", params={"project_id": second_pid, "session_id": second_session},
                            multipart={"file": {"name": filename, "mimeType": "text/csv", "buffer": csv}}, headers={"origin": base})
                        assert upload.status == 201, upload.text()
                    page.goto(base + "/static/workspace.html#/projects/" + second_pid + "/chat", wait_until="domcontentloaded")
                    page.locator("#chatSugs").get_by_role("button", name="Run local demo", exact=True).wait_for(state="visible")
                    page.locator("#chatInput").fill("Train my uploaded dataset using MAE")
                    page.locator("#sendBtn").click()
                    page.locator("#chatSugs2").get_by_role("button", name="first.csv", exact=True).click(timeout=30000)
                    page.locator("#chatSugs2").get_by_role("button", name="demand", exact=True).click(timeout=30000)
                    page.locator("#chatThread").get_by_text("Experiment completed", exact=True).wait_for(timeout=120000)
                    second_runs = authenticated_request("/runs?project_id=" + second_pid)["runs"]
                    assert len(second_runs) == 1 and second_runs[0]["status"] == "done"
                    assert second_runs[0]["best"]["metrics"]["mae"] < 5
                    draft = page.locator("#chatSugs2").get_by_role("button", name="Draft prediction", exact=True)
                    draft.click(timeout=30000)
                    command = page.locator("#chatInput").input_value()
                    rid = second_runs[0]["run_id"]
                    assert command.startswith(f"Predict with run {rid}: ") and '"feature": <value>' in command
                    # Drafting is safe: no extra run or prediction request until send.
                    assert "Prediction executed" not in page.locator("#chatThread").inner_text()
                    page.locator("#chatInput").fill(f'Predict with run {rid}: {{"feature": 12.5}}')
                    page.locator("#sendBtn").click()
                    page.locator("#chatThread").get_by_text("Prediction executed", exact=True).wait_for(timeout=30000)
                    assert second_runs[0]["best"]["model_id"] in page.locator("#chatThread").inner_text()
                    assert len(authenticated_request("/runs?project_id=" + second_pid)["runs"]) == 1
                    assert not errors, errors
                    print("UI clarification and run-bound prediction: one instruction + two choice clicks, then draft and send; one completed regression run.")
                    mid = second_runs[0]["best"]["model_id"]
                    assert page.request.get(base + "/models/" + mid + "/artifact").ok
                    actual = authenticated_request("/models/" + mid + "/predict", {"rows":[{"feature":12.5}]})
                    assert json.dumps(actual["predictions"]) in page.locator("#chatThread").inner_text()
                    # A different project's run must never silently load this artifact.
                    mismatch = authenticated_request("/api/chat", {"message": f'Predict with run {rid}: {{"feature": 12.5}}', "project_id": pid})
                    assert "No prediction made" in mismatch["text"]
                    page.get_by_role("button", name="Sign out").click()
                    page.wait_for_url(base + "/auth/login")
                    assert page.request.get(base + "/models/" + mid + "/artifact").status == 401
                    assert page.request.get(base + "/runs?project_id=" + second_pid).status == 401
                    assert not page.request.get(base + "/auth/status").json()["authenticated"]
                    print("Browser login, authenticated workspace action/receipt, upload, exact run prediction, cross-project refusal and logout passed.")
                    browser.close()
            except Exception:
                log.flush()
                print((root / "server.log").read_text(encoding="utf-8", errors="replace")[-10000:])
                raise
            finally:
                proc.terminate()
                try:
                    proc.wait(10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


if __name__ == "__main__":
    main()
