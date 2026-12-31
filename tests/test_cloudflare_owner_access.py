"""Synthetic keys and real ASGI request validation; no Cloudflare network calls."""
import secrets
import time
from types import SimpleNamespace

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from backend import cloudflare_access as gate
from backend.auth import COOKIE, owner_auth, write_credential
from backend.main import app

ORIGIN = "https://automl.example.test"
ISSUER = "https://test-team.cloudflareaccess.com"
AUD = "f" * 64
EMAIL = "owner@example.test"


@pytest.fixture()
def fixture(tmp_path, monkeypatch):
    private = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    attacker = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    class LocalKeys:
        def get_signing_key_from_jwt(self, token):
            assert jwt.get_unverified_header(token)["kid"] == "fixture"
            return SimpleNamespace(key=private.public_key())
    monkeypatch.setattr(gate, "_jwks", lambda issuer: LocalKeys())
    for k, v in zip(gate._NAMES, (ORIGIN, ISSUER, AUD, EMAIL)):
        monkeypatch.setenv(k, v)
    password = secrets.token_urlsafe(24)
    file = tmp_path / "owner.json"
    write_credential(file, password)
    monkeypatch.setenv("AUTOML_AUTH_FILE", str(file))
    owner_auth.sessions.clear()
    owner_auth.attempts.clear()
    def mint(key=private, **changes):
        now = int(time.time())
        claims = dict(iss=ISSUER, aud=[AUD], exp=now+300, iat=now, nbf=now-1,
                      sub="fixture-user", email=EMAIL, type="app")
        claims.update(changes)
        return jwt.encode(claims, key, algorithm="RS256", headers={"kid": "fixture"})
    yield SimpleNamespace(password=password, mint=mint, attacker=attacker)
    owner_auth.sessions.clear()
    owner_auth.attempts.clear()


def client(token=None, peer=("127.0.0.1", 40000), **headers):
    h = {"origin": ORIGIN, **headers}
    if token is not None:
        h["cf-access-jwt-assertion"] = token
    return TestClient(app, base_url=ORIGIN, client=peer, headers=h, follow_redirects=False)


def test_every_route_requires_signed_identity(fixture):
    for token in (None, "invalid", fixture.mint(key=fixture.attacker),
                  fixture.mint(aud=["a"*64]), fixture.mint(iss="https://other.cloudflareaccess.com"),
                  fixture.mint(email="other@example.test"), fixture.mint(sub=""),
                  fixture.mint(type="org"), fixture.mint(exp=int(time.time())-1),
                  fixture.mint(nbf=int(time.time())+1000)):
        with client(token) as c:
            assert c.get("/health").status_code == 403
            assert c.get("/auth/login").status_code == 403
            assert c.get("/static/workspace.html").status_code == 403
            with pytest.raises(WebSocketDisconnect):
                with c.websocket_connect("/ws/automl"):
                    pass


def test_valid_identity_still_needs_owner_password_and_secure_cookie(fixture):
    with client(fixture.mint()) as c:
        assert c.get("/auth/login").status_code == 200
        assert c.get("/projects").status_code == 401
        assert c.post("/auth/login",data={"password":fixture.password},headers={"origin":"https://attacker.example"}).status_code == 403
        login = c.post("/auth/login", data={"password":fixture.password}, headers={"x-forwarded-proto":"http"})
        assert login.status_code == 303
        assert "Secure" in login.headers["set-cookie"]
        assert c.get("/projects").status_code == 200
        assert c.get("/projects").headers["cache-control"] == "no-store"
        assert c.get("/projects",headers={"cf-access-jwt-assertion":"invalid"}).status_code == 403
        assert c.get("/projects",headers={"host":"127.0.0.1"}).status_code == 403
        # An app cookie cannot bypass the signed gate.
        saved = c.cookies.get(COOKIE)
        with client() as denied:
            denied.cookies.set(COOKIE,saved)
            assert denied.get("/projects").status_code == 403
        with c.websocket_connect("wss://automl.example.test/ws/automl?project_id=none") as ws:
            assert ws.receive_json()["type"] == "snapshot"
            assert c.post("/auth/logout").status_code == 303
            with pytest.raises(WebSocketDisconnect):
                while True:
                    ws.receive_json()


def test_spoofed_forwarding_headers_and_nonloopback(fixture, monkeypatch):
    token = fixture.mint()
    with client(peer=("198.51.100.1", 50000), token=token,
                **{"x-forwarded-for":"127.0.0.1", "cf-access-authenticated-user-email":EMAIL}) as c:
        assert c.get("/auth/login").status_code == 403
    with client(None, **{"cf-access-authenticated-user-email":EMAIL}) as c:
        assert c.get("/auth/login").status_code == 403
    monkeypatch.setenv("AUTOML_CF_PUBLIC_ORIGIN","https://abc.trycloudflare.com")
    with client(token) as c:
        assert c.get("/auth/login").status_code == 503
    monkeypatch.setenv("AUTOML_CF_PUBLIC_ORIGIN",ORIGIN)
    monkeypatch.delenv("AUTOML_CF_ACCESS_AUD")
    with client(token) as c:
        assert c.get("/auth/login").status_code == 503


def test_cloudflare_key_outage_is_closed(fixture, monkeypatch):
    class UnavailableKeys:
        def get_signing_key_from_jwt(self, token):
            raise jwt.PyJWKClientError("fixture unavailable")
    monkeypatch.setattr(gate,"_jwks",lambda issuer:UnavailableKeys())
    with client(fixture.mint()) as c:
        assert c.get("/health").status_code == 403
        assert c.get("/auth/login").status_code == 403

def test_socket_expires_with_access_identity(fixture):
    with client(fixture.mint()) as c:
        assert c.post("/auth/login",data={"password":fixture.password}).status_code == 303
        short = fixture.mint(exp=int(time.time())+2)
        with c.websocket_connect("wss://automl.example.test/ws/automl?project_id=none",
                                 headers={"cf-access-jwt-assertion":short}) as ws:
            assert ws.receive_json()["type"] == "snapshot"
            with pytest.raises(WebSocketDisconnect) as exc:
                while True:
                    ws.receive_json()
            assert exc.value.code == 1008
