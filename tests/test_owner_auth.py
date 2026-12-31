"""Auth through real HTTP routing and WebSocket handshakes; isolated test-only data."""
import os
import time
from pathlib import Path
import secrets

import httpx
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from backend.auth import COOKIE, INTERNAL_SESSION, internal_owner_app, owner_auth, write_credential, read_credential
from backend.main import app

ORIGIN = "http://127.0.0.1"


@pytest.fixture
def password(tmp_path, monkeypatch):
    credential = tmp_path / "owner.json"
    value = secrets.token_urlsafe(24)
    write_credential(credential, value)
    monkeypatch.setenv("AUTOML_AUTH_FILE", str(credential))
    owner_auth.sessions.clear()
    owner_auth.attempts.clear()
    yield value
    owner_auth.sessions.clear()
    owner_auth.attempts.clear()


def client():
    return TestClient(app, base_url=ORIGIN, client=("127.0.0.1", 50000),
                      headers={"origin": ORIGIN}, follow_redirects=False)


def login(c, password):
    result = c.post("/auth/login", data={"password": password})
    assert result.status_code == 303
    assert "HttpOnly" in result.headers["set-cookie"]
    assert "SameSite=strict" in result.headers["set-cookie"]
    assert c.get("/auth/status").json() == {"authenticated": True}
    return c.cookies.get(COOKIE)


def test_login_fail_closed_and_route_gates(password, monkeypatch):
    with client() as c:
        assert c.get("/").headers["location"] == "/auth/login"
        assert c.get("/static/workspace.html").headers["location"] == "/auth/login"
        assert c.get("/auth/login").status_code == 200
        assert c.get("/auth/login").headers["referrer-policy"] == "same-origin"
        assert c.post("/auth/login", data={"password": "x" * 5000}).status_code == 400
        paths = ["/projects", "/sessions", "/datasets", "/models", "/runs", "/llm/status",
                 "/automl/state", "/automl/export-best-model", "/openapi.json",
                 "/static/workspace.chat.js", "/models/00000000-0000-0000-0000-000000000000/artifact"]
        for path in paths:
            assert c.get(path).status_code == 401, path
        assert c.post("/datasets", files={"file": ("fixture.csv", b"x,y\n1,2\n")}).status_code == 401
        assert c.post("/api/chat", json={"message":"Run the synthetic classification demo"}).status_code == 401
        assert c.post("/llm/select", json={"provider":"nvidia", "model":"nvidia/nemotron-3.5-super-vl-120b-a12b", "cloud_consent":True}).status_code == 401
        with pytest.raises(WebSocketDisconnect) as exc:
            with c.websocket_connect("ws://127.0.0.1/ws/automl"):
                pass
        assert exc.value.code == 1008
        assert c.post("/auth/login", data={"password": password}, headers={"origin": "http://evil.test"}).status_code == 403
        c.cookies.set(COOKIE, "forged")
        assert c.get("/projects").status_code == 401
        c.cookies.clear()
        monkeypatch.setenv("AUTOML_AUTH_FILE", "/path/does/not/exist")
        assert c.post("/auth/login", data={"password": password}).status_code == 503
        assert c.get("/projects").status_code == 401


def test_valid_session_logout_revokes_http_and_ws(password):
    with client() as c:
        token = login(c, password)
        assert c.get("/static/workspace.html").status_code == 200
        assert c.get("/projects").headers["cache-control"] == "no-store"
        assert c.get("/projects", headers={"origin": "http://127.0.0.1:3000"}).status_code == 403
        assert c.post("/projects", json={"name":"CSRF"}, headers={"origin": "http://evil.test"}).status_code == 403
        assert c.get("/projects", headers={"host": "public.example"}).status_code == 403
        c.headers.pop("origin")
        assert c.post("/projects", json={"name":"Missing origin"}).status_code == 403
        c.headers["origin"] = ORIGIN
        with pytest.raises(WebSocketDisconnect):
            with c.websocket_connect("ws://127.0.0.1/ws/automl", headers={"origin":"http://evil.test"}):
                pass
        with c.websocket_connect("ws://127.0.0.1/ws/automl?project_id=none") as ws:
            assert ws.receive_json()["type"] == "snapshot"
            assert c.post("/auth/logout").status_code == 303
            # Buffered pre-logout replay may arrive before close.
            with pytest.raises(WebSocketDisconnect) as exc:
                while True:
                    ws.receive_json()
            assert exc.value.code == 1008
        c.cookies.set(COOKIE, token)
        assert c.get("/projects").status_code == 401
        assert c.get("/auth/status").json()["authenticated"] is False


def test_rate_limit_and_local_peer(password):
    with client() as c:
        for _ in range(5):
            assert c.post("/auth/login", data={"password":"not-the-password"}).status_code == 401
        assert c.post("/auth/login", data={"password":password}).status_code == 429
    with TestClient(app, base_url=ORIGIN, client=("198.51.100.1", 50000), headers={"origin":ORIGIN}) as remote:
        assert remote.get("/auth/login").status_code == 403


@pytest.mark.asyncio
async def test_internal_bridge_requires_owner_context(password):
    transport = httpx.ASGITransport(app=internal_owner_app)
    async with httpx.AsyncClient(transport=transport, base_url="http://workspace.internal") as c:
        assert (await c.get("/projects")).status_code == 401
        token, code = await owner_auth.authenticate(password)
        assert code == 200
        reset = INTERNAL_SESSION.set(token)
        try:
            assert (await c.get("/projects")).status_code == 200
            owner_auth.revoke(token)
            assert (await c.get("/projects")).status_code == 401
        finally:
            INTERNAL_SESSION.reset(reset)



def test_authenticated_project_scope_is_not_silently_changed(password):
    with client() as c:
        login(c, password)
        a = c.post("/projects", json={"name": "Auth scope A"}).json()["id"]
        b = c.post("/projects", json={"name": "Auth scope B"}).json()["id"]
        sid = c.post("/sessions", params={"project_id": b}, json={"name":"Auth scope B session"}).json()["id"]
        body = {"message": "Run the synthetic classification demo", "project_id": a, "session_id": sid}
        assert c.post("/api/chat", json=body).status_code == 400
        with c.websocket_connect("ws://127.0.0.1/ws/automl?project_id=" + a) as ws:
            assert ws.receive_json()["type"] == "snapshot"
            ws.send_json({"event":"chat", "message": body["message"], "project_id": b, "session_id": sid})
            while True:
                reply = ws.receive_json()
                if reply.get("type") == "ack":
                    break
            assert reply["code"] == 400 and reply["status"] == "error"
        assert c.get("/runs", params={"project_id": a}).json()["runs"] == []
        assert c.get("/runs", params={"project_id": b}).json()["runs"] == []



def test_verifier_no_plaintext_no_overwrite_and_session_expiry(password):
    credential = Path(os.environ["AUTOML_AUTH_FILE"])
    assert password not in credential.read_text()
    assert len(read_credential(credential)[0]) == 16
    with pytest.raises(FileExistsError):
        write_credential(credential, secrets.token_urlsafe(24))
    if os.name != "nt":
        assert credential.stat().st_mode & 0o077 == 0
    with client() as c:
        token = login(c, password)
        owner_auth.sessions[token] = time.monotonic() - 1
        assert c.get("/projects").status_code == 401
        assert c.get("/auth/status").json()["authenticated"] is False
