"""Isolated HTTP and provider transport tests; no actual cloud credentials or data."""
import hashlib
import json
import os
import time
from uuid import uuid4

import httpx
import pytest
from fastapi.testclient import TestClient

from backend import supabase_cloud as cloud, turnstile
from backend.auth import COOKIE, owner_auth, write_credential
from backend.main import app

OWNER = str(uuid4())
OTHER = str(uuid4())
URL = "https://abcdefghijklmnopqrst.supabase.co"
KEY = "sb_publishable_fixture_fictional_key"
TOKEN = "fictional-user-token"
ORIGIN = "http://127.0.0.1"


@pytest.fixture
def setup(monkeypatch, tmp_path):
    for name in ("AUTOML_SUPABASE_URL", "AUTOML_SUPABASE_PUBLISHABLE_KEY", "AUTOML_SUPABASE_OWNER_ID",
                 "AUTOML_TURNSTILE_SITE_KEY", "AUTOML_TURNSTILE_SECRET_KEY", "AUTOML_TURNSTILE_HOSTNAME"):
        monkeypatch.delenv(name, raising=False)
    credential = tmp_path / "local.json"
    write_credential(credential, "fictional-local-password")
    monkeypatch.setenv("AUTOML_AUTH_FILE", str(credential))
    owner_auth.sessions.clear(); owner_auth.cloud_sessions.clear(); owner_auth.attempts.clear()
    yield monkeypatch
    owner_auth.sessions.clear(); owner_auth.cloud_sessions.clear(); owner_auth.attempts.clear()


def enable(monkeypatch):
    monkeypatch.setenv("AUTOML_SUPABASE_URL", URL)
    monkeypatch.setenv("AUTOML_SUPABASE_PUBLISHABLE_KEY", KEY)
    monkeypatch.setenv("AUTOML_SUPABASE_OWNER_ID", OWNER)


def browser():
    return TestClient(app, base_url=ORIGIN, client=("127.0.0.1",50001), headers={"Origin": ORIGIN},
                      follow_redirects=False)


def mocked(monkeypatch, *, user=OWNER, confirmed=True, corrupt=False, db_fail=False):
    calls, stored, objects = [], {}, {}
    def handler(r):
        calls.append(r)
        assert r.url.host == "abcdefghijklmnopqrst.supabase.co"
        assert r.headers["apikey"] == KEY
        path = r.url.path
        if path == "/auth/v1/token":
            assert json.loads(r.content)["email"] == "owner@example.invalid"
            if json.loads(r.content)["password"] != "fictional-password":
                return httpx.Response(400)
            return httpx.Response(200,json={"access_token":TOKEN,"expires_in":100,"refresh_token":"NEVER-RETURN"})
        assert r.headers["authorization"] == "Bearer " + TOKEN
        if path == "/auth/v1/user":
            return httpx.Response(200,json={"id":user,"email_confirmed_at":"2026-12-01" if confirmed else None})
        if path.startswith("/rest/v1/"):
            if db_fail:
                return httpx.Response(500,json={"message":"private body"})
            table = path.split("/")[-1]
            if r.method == "POST":
                body = json.loads(r.content)
                assert body["owner_id"] == OWNER
                stored[table] = body
                return httpx.Response(201,json=[body])
            assert r.url.params["owner_id"] == "eq."+OWNER
            return httpx.Response(200,json=[stored[table]] if table in stored else [])
        if path.startswith("/storage/v1/object/"):
            assert f"/automl-private-data/{OWNER}/" in path
            if r.method == "POST":
                if path in objects:
                    return httpx.Response(409)
                objects[path] = r.content
                return httpx.Response(200)
            return httpx.Response(200,content=b"corrupt" if corrupt else objects[path])
        raise AssertionError(path)
    monkeypatch.setattr(cloud, "client", lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    return calls, stored, objects


def login(c):
    return c.post("/auth/login", data={"email":"owner@example.invalid","password":"fictional-password"})


def test_local_login_and_cloud_mode_switch(setup):
    with browser() as c:
        assert c.get("/auth/login").status_code == 200
        assert 'name="email"' not in c.get("/auth/login").text
        assert c.post("/auth/login", data={"password":"fictional-local-password"}).status_code == 303
        assert c.get("/cloud-storage/status").json()["connected"] is False
        assert c.get("/cloud-storage/records").status_code == 409
        enable(setup); calls, _, _ = mocked(setup)
        assert c.get("/projects").status_code == 401
        assert 'name="email"' in c.get("/auth/login").text
        assert c.post("/auth/login", data={"password":"fictional-local-password"}).status_code == 401
        assert not calls
        result=login(c)
        assert result.status_code == 303
        assert "HttpOnly" in result.headers["set-cookie"] and "Max-Age=100" in result.headers["set-cookie"]
        assert TOKEN not in result.headers["set-cookie"]
        assert c.get("/cloud-storage/status").json()["connected"] is True
        cookie=c.cookies.get(COOKIE)
        c.post("/auth/logout")
        c.cookies.set(COOKIE,cookie)
        assert c.get("/cloud-storage/records").status_code == 401


@pytest.mark.parametrize("other,confirmed", [(OTHER,True),(OWNER,False)])
def test_denies_wrong_or_unverified_account(setup,other,confirmed):
    enable(setup); mocked(setup,user=other,confirmed=confirmed)
    with browser() as c:
        assert login(c).status_code == 401
        assert c.get("/projects").status_code == 401


def test_invalid_config_fails_closed(setup):
    enable(setup); setup.setenv("AUTOML_SUPABASE_PUBLISHABLE_KEY","sb_secret_fixture")
    with browser() as c:
        assert login(c).status_code == 503
        assert c.get("/projects").status_code == 401


def test_backup_round_trip_and_no_automatic_transfer(setup):
    enable(setup); calls,stored,objects=mocked(setup)
    with browser() as c:
        assert login(c).status_code == 303
        assert c.get("/cloud-storage").status_code == 200
        project=c.post("/projects",json={"name":"Synthetic backup fixture","description":"no real data"}).json()
        raw=b"x,y\n1,2\n3,4\n"
        dataset=c.post("/datasets",params={"project_id":project["id"]},files={"file":("fixture.csv",raw)}).json()
        n=len(calls)
        assert c.post("/cloud-storage/projects/"+project["id"],json={"confirm":False}).status_code == 422
        assert len(calls)==n
        result=c.post("/cloud-storage/projects/"+project["id"],json={"confirm":True})
        assert result.status_code == 200, result.text
        assert result.json()["verified"] and "file_path" not in json.dumps(stored)
        result=c.post("/cloud-storage/datasets/"+dataset["id"],json={"confirm":True})
        assert result.status_code == 200, result.text
        assert result.json()["record"]["sha256"] == hashlib.sha256(raw).hexdigest()
        assert list(objects.values()) == [raw]
        assert c.post("/cloud-storage/datasets/"+dataset["id"],json={"confirm":True}).status_code == 200
        records=c.get("/cloud-storage/records").json()
        assert len(records["projects"])==len(records["datasets"])==1
        assert c.get("/datasets/"+dataset["id"]).status_code == 200
        assert c.post("/cloud-storage/projects/"+project["id"],headers={"Origin":"https://evil.invalid"},json={"confirm":True}).status_code == 403


def test_cloud_readback_mismatch_is_not_success(setup):
    enable(setup); calls,stored,objects=mocked(setup,corrupt=True)
    with browser() as c:
        assert login(c).status_code==303
        project=c.post("/projects",json={"name":"Synthetic mismatch fixture"}).json()
        dataset=c.post("/datasets",params={"project_id":project["id"]},files={"file":("fixture.csv",b"x,y\n1,2\n")}).json()
        result=c.post("/cloud-storage/datasets/"+dataset["id"],json={"confirm":True})
        assert result.status_code==502
        assert cloud.DATASETS not in stored
        assert c.get("/datasets/"+dataset["id"]).status_code==200


def test_cloud_expiry_revokes_access(setup):
    enable(setup); mocked(setup)
    with browser() as c:
        assert login(c).status_code==303
        token=c.cookies.get(COOKIE)
        owner_auth.sessions[token]=time.monotonic()-1
        assert c.get("/projects").status_code==401
        assert token not in owner_auth.cloud_sessions


def test_turnstile_denies_before_auth_and_accepts_verified(setup,monkeypatch):
    enable(setup); calls,_,_=mocked(setup)
    setup.setenv("AUTOML_TURNSTILE_SITE_KEY","fixture_site")
    setup.setenv("AUTOML_TURNSTILE_SECRET_KEY","fixture_secret")
    setup.setenv("AUTOML_TURNSTILE_HOSTNAME","automl.example.invalid")
    async def verify(config, token): return token == "valid-test-token"
    monkeypatch.setattr(turnstile,"verify",verify)
    with browser() as c:
        page=c.get("/auth/login")
        assert "cf-turnstile" in page.text and "fixture_secret" not in page.text
        assert login(c).status_code == 403
        assert not calls
        result=c.post("/auth/login",data={"email":"owner@example.invalid","password":"fictional-password",
                    "cf-turnstile-response":"valid-test-token"})
        assert result.status_code==303
