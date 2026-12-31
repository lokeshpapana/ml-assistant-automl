"""OAuth flow tests use IO mocks, no live provider credentials."""
import base64
import hashlib
import json
import time
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest
from backend import social_auth, supabase_cloud as cloud
from backend.auth import COOKIE, owner_auth
from test_supabase_cloud import OWNER, OTHER, URL, KEY, TOKEN, enable, setup, browser, ORIGIN


@pytest.fixture
def social(setup):
    enable(setup)
    setup.setenv("AUTOML_SUPABASE_OAUTH_PROVIDERS", "google,github")
    setup.setenv("AUTOML_SUPABASE_OAUTH_ORIGIN", "http://127.0.0.1:8769")
    social_auth.pending.clear()
    social_auth.starts.clear()
    yield setup
    social_auth.pending.clear()
    social_auth.starts.clear()


def session():
    from fastapi.testclient import TestClient
    from backend.main import app
    origin="http://127.0.0.1:8769"
    return TestClient(app,base_url=origin,client=("127.0.0.1",50000),headers={"Origin":origin},follow_redirects=False)


def exchange_mock(monkeypatch,owner=OWNER,provider="google"):
    requests=[]
    def handler(r):
        requests.append(r)
        assert r.url.host == "abcdefghijklmnopqrst.supabase.co"
        assert r.headers["apikey"] == KEY
        if r.url.path == "/auth/v1/token":
            assert r.url.params["grant_type"] == "pkce"
            assert json.loads(r.content)["auth_code"] == "test-code"
            assert "code_verifier" in json.loads(r.content)
            return httpx.Response(200,json={"access_token":TOKEN,"expires_in":60,"provider_token":"not-retained"})
        assert r.url.path == "/auth/v1/user"
        return httpx.Response(200,json={"id":owner,"email_confirmed_at":"2026-12-31",
                                        "identities":[{"provider":provider}]})
    monkeypatch.setattr(cloud,"client",lambda:httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    return requests


def start(c,provider="google"):
    return c.post("/auth/oauth/"+provider)


def test_google_pkce_success_and_replay_denial(social):
    requests=exchange_mock(social)
    with session() as c:
        page=c.get("/auth/login")
        assert "Continue with Google" in page.text and "Continue with GitHub" in page.text
        assert "name=\"password\"" in page.text
        response=start(c)
        assert response.status_code==303
        url=urlsplit(response.headers["location"])
        q=parse_qs(url.query)
        assert url.netloc=="abcdefghijklmnopqrst.supabase.co" and url.path=="/auth/v1/authorize"
        assert q["provider"]==["google"] and q["redirect_to"]==["http://127.0.0.1:8769/auth/oauth/callback"]
        assert q["code_challenge_method"]==["s256"]
        state=c.cookies.get(social_auth.COOKIE)
        flow=social_auth.pending[state]
        computed=base64.urlsafe_b64encode(hashlib.sha256(flow.verifier.encode()).digest()).rstrip(b"=").decode()
        assert q["code_challenge"]==[computed]
        assert flow.verifier not in response.headers["location"] and "HttpOnly" in response.headers["set-cookie"]
        result=c.get(social_auth.CALLBACK+"?code=test-code")
        assert result.status_code==303
        assert TOKEN not in result.headers["set-cookie"]
        assert c.get("/auth/status").json()=={"authenticated":True}
        assert state not in social_auth.pending
        c.post("/auth/logout")
        c.cookies.set(social_auth.COOKIE,state,path="/auth/oauth")
        assert c.get(social_auth.CALLBACK+"?code=test-code").status_code==401
        assert len(requests)==2


@pytest.mark.parametrize("owner,provider",[(OTHER,"google"),(OWNER,"github")])
def test_wrong_account_or_provider_denied(social,owner,provider):
    exchange_mock(social,owner,provider)
    with session() as c:
        assert start(c).status_code==303
        assert c.get(social_auth.CALLBACK+"?code=test-code").status_code==401
        assert c.get("/projects").status_code==401


def test_cross_origin_wrong_host_missing_flow_and_expired(social):
    requests=exchange_mock(social)
    with session() as c:
        assert c.post("/auth/oauth/google",headers={"Origin":"https://evil.invalid"}).status_code==403
        assert c.get(social_auth.CALLBACK+"?code=test-code").status_code==401
        assert start(c).status_code==303
        from dataclasses import replace
        key=c.cookies.get(social_auth.COOKIE)
        social_auth.pending[key]=replace(social_auth.pending[key],expires=time.monotonic()-1)
        assert c.get(social_auth.CALLBACK+"?code=test-code").status_code==401
        assert not requests
    with browser() as c:
        assert start(c).status_code==404  # wrong configured origin


def test_disabled_provider_hidden_and_github_success(social):
    social.setenv("AUTOML_SUPABASE_OAUTH_PROVIDERS","github")
    exchange_mock(social,provider="github")
    with session() as c:
        assert "Continue with Google" not in c.get("/auth/login").text
        assert start(c).status_code==404
        assert start(c,"github").status_code==303
        assert c.get(social_auth.CALLBACK+"?code=test-code").status_code==303


def test_turnstile_social_no_bypass(social,monkeypatch):
    from backend import turnstile
    social.setenv("AUTOML_TURNSTILE_SITE_KEY","fixture_site")
    social.setenv("AUTOML_TURNSTILE_SECRET_KEY","fixture_secret")
    social.setenv("AUTOML_TURNSTILE_HOSTNAME","localhost")
    async def verify(cfg,token): return token=="good"
    monkeypatch.setattr(turnstile,"verify",verify)
    with session() as c:
        assert c.get("/auth/login").text.count("cf-turnstile")>=3
        assert start(c).status_code==403
        assert c.post("/auth/oauth/google",data={"cf-turnstile-response":"good"}).status_code==303


def test_local_profile_never_shows_social_buttons(setup):
    with browser() as c:
        assert "Continue with Google" not in c.get("/auth/login").text
        assert start(c).status_code==404
