"""Browser acceptance: synthetic credentials, provider selection only, no network."""
import os
import secrets
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import urlopen

from playwright.sync_api import sync_playwright, expect
from backend.auth import write_credential

ROOT = Path(__file__).resolve().parents[1]
MODEL = "nvidia/nemotron-3.5-super-vl-120b-a12b"

with tempfile.TemporaryDirectory(prefix="automl-provider-ui-") as td:
    root = Path(td)
    passwd = secrets.token_urlsafe(24)
    auth = root / "owner.json"
    write_credential(auth, passwd)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    env = {**os.environ, "DATABASE_URL": f"sqlite+aiosqlite:///{root/'data.db'}",
           "UPLOAD_DIR": str(root/"uploads"), "AUTOML_OUTPUT_DIR": str(root/"outputs"),
           "CENTRAL_STORE_PATH": str(root/"central.duckdb"), "MLFLOW_TRACKING_URI": str(root/"mlruns"),
           "CENTRAL_STORE_IN_MEMORY": "true", "AUTOML_AUTH_FILE": str(auth),
           "LLM_PROVIDER": "local", "LLM_FALLBACK_PROVIDER": "none", "INTELLIGENT_MODE": "false",
           "NVIDIA_API_KEY": "dummy-nvidia-only", "NVIDIA_MODEL": MODEL,
           "GROQ_API_KEY": "dummy-groq-only", "GROQ_MODEL": "openai/gpt-oss-20b",
           "CLOUDFLARE_ACCOUNT_ID": "dummy-account", "CLOUDFLARE_API_TOKEN": "dummy-cf",
           "CLOUDFLARE_MODEL": "@cf/dummy/model",
           "PYTHONPATH": str(ROOT/"scripts/offline_test_guard") + os.pathsep + str(ROOT)}
    with (root/"server.log").open("w") as log:
        proc = subprocess.Popen([sys.executable,"-m","uvicorn","backend.main:app","--host","127.0.0.1",
                                 "--port",str(port)], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        try:
            for _ in range(200):
                try:
                    with urlopen(base+"/health", timeout=.3) as response:
                        if response.status == 200: break
                except Exception: time.sleep(.25)
                assert proc.poll() is None
            else: raise AssertionError("private server did not start")
            with sync_playwright() as play:
                executable = shutil.which("chromium") or shutil.which("google-chrome")
                browser = (play.chromium.launch(executable_path=executable, headless=True, args=["--no-sandbox"])
                           if executable else play.chromium.launch(channel="msedge", headless=True))
                page = browser.new_page()
                page.route("**/*",lambda route: route.continue_() if urlparse(route.request.url).hostname=="127.0.0.1" else route.abort())
                page.goto(base+"/static/workspace.html")
                page.get_by_label("Owner password").fill(passwd)
                page.get_by_role("button",name="Sign in").click()
                page.wait_for_url(base+"/static/workspace.html")
                page.locator("#llmPill").click()
                expect(page.get_by_text("Use a free-only account", exact=False)).to_be_visible()
                expect(page.get_by_text(MODEL, exact=False)).to_be_visible()
                page.get_by_role("button",name="Use Nvidia",exact=True).click()
                expect(page.locator("#providerSelectMessage")).to_contain_text("Confirm cloud data sharing")
                assert page.request.get(base+"/llm/status").json()["provider"]=="local"
                def select(name, provider, button_selector=None):
                    if provider!="local": page.locator("#cloudProviderConsent").check()
                    if button_selector: page.locator(button_selector).click()
                    else: page.get_by_role("button",name=name,exact=True).click()
                    expect(page.locator("#llmPillT")).to_contain_text("Offline" if provider=="local" else name.replace("Use ",""))
                    assert page.request.get(base+"/llm/status").json()["provider"]==provider
                select("Use Nvidia","nvidia")
                select("Use Cloudflare","cloudflare")
                select("Groq","groq","#groqModelApply")
                select("Use Local","local")
                print("Verified owner login, hosted consent rejection, NVIDIA, Cloudflare, Groq and Local UI transitions; no hosted calls.")
                browser.close()
        finally:
            proc.terminate()
            try: proc.wait(timeout=10)
            except subprocess.TimeoutExpired: proc.kill(); proc.wait()
