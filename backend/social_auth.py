"""Optional owner OAuth via Supabase's authorization-code + PKCE flow."""
from __future__ import annotations

import base64
import hashlib
import os
import re
import secrets
import time
from collections import deque
from dataclasses import dataclass, field
from urllib.parse import urlencode, urlsplit

from backend.supabase_cloud import CloudConfig, cloud_config

PROVIDERS = {"google": "Google", "github": "GitHub"}
COOKIE = "automl_oauth_flow"
CALLBACK = "/auth/oauth/callback"
LIFETIME = 300
MAX_PENDING = 16


@dataclass(frozen=True)
class Config:
    cloud: CloudConfig
    origin: str
    providers: tuple[str, ...]


def config() -> Config | None:
    raw = os.environ.get("AUTOML_SUPABASE_OAUTH_PROVIDERS", "").strip()
    origin = os.environ.get("AUTOML_SUPABASE_OAUTH_ORIGIN", "").strip()
    if not raw and not origin:
        return None
    cloud = cloud_config()
    providers = tuple(x.strip().lower() for x in raw.split(","))
    if cloud is None or not providers or len(set(providers)) != len(providers) or any(
        x not in PROVIDERS for x in providers
    ):
        raise ValueError("Social sign-in configuration invalid.")
    url = urlsplit(origin)
    if url.path or url.query or url.fragment or url.username or url.password:
        raise ValueError("Configure an exact social sign-in origin.")
    if url.scheme == "http":
        if url.hostname not in ("127.0.0.1", "localhost") or not url.port:
            raise ValueError("Only explicit loopback development origins may use HTTP.")
    elif url.scheme == "https":
        if not re.fullmatch(r"https://(?:[a-z0-9-]+\.)+[a-z]{2,63}", origin):
            raise ValueError("Configure a named HTTPS origin.")
    else:
        raise ValueError("Invalid social sign-in origin.")
    return Config(cloud, origin, providers)


@dataclass(frozen=True)
class Flow:
    cfg: Config
    provider: str
    verifier: str = field(repr=False)
    expires: float


pending: dict[str, Flow] = {}
starts: deque[float] = deque()


def begin(cfg: Config, provider: str, prior: str | None) -> tuple[str, str] | None:
    now = time.monotonic()
    for k in list(pending):
        if pending[k].expires <= now:
            pending.pop(k)
    while starts and now - starts[0] >= 60:
        starts.popleft()
    if len(starts) >= MAX_PENDING:
        return None
    starts.append(now)
    if prior:
        pending.pop(prior, None)
    while len(pending) >= MAX_PENDING:
        pending.pop(next(iter(pending)))
    verifier = secrets.token_urlsafe(48)
    state = secrets.token_urlsafe(32)
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b"=").decode()
    pending[state] = Flow(cfg, provider, verifier, now + LIFETIME)
    url = cfg.cloud.url + "/auth/v1/authorize?" + urlencode({
        "provider": provider, "redirect_to": cfg.origin + CALLBACK,
        "code_challenge": challenge, "code_challenge_method": "s256",
    })
    return state, url


def consume(cfg: Config, state: str | None) -> Flow | None:
    # The one-time Lax cookie identifies a verifier stored only server-side.
    flow = pending.pop(state, None) if state else None
    if not flow or flow.cfg != cfg or flow.expires <= time.monotonic():
        return None
    return flow
