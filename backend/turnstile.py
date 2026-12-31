"""Optional Cloudflare Turnstile login verification, independent of auth."""
import os
import re
from dataclasses import dataclass, field

import httpx


@dataclass(frozen=True)
class TurnstileConfig:
    site_key: str
    secret: str = field(repr=False)
    hostname: str = ""


def config() -> TurnstileConfig | None:
    site, secret, host = (os.environ.get(n, "").strip() for n in (
        "AUTOML_TURNSTILE_SITE_KEY", "AUTOML_TURNSTILE_SECRET_KEY", "AUTOML_TURNSTILE_HOSTNAME"))
    if not (site or secret or host):
        return None
    if not re.fullmatch(r"[A-Za-z0-9_-]{8,128}", site) or not re.fullmatch(
        r"[A-Za-z0-9_-]{8,128}", secret) or not re.fullmatch(r"[a-z0-9.-]{1,253}", host):
        raise ValueError("Invalid Turnstile configuration.")
    return TurnstileConfig(site, secret, host)


async def verify(settings: TurnstileConfig, token: str) -> bool:
    if not 1 <= len(token) <= 2048:
        return False
    try:
        async with httpx.AsyncClient(timeout=8, follow_redirects=False, trust_env=False) as client:
            response = await client.post("https://challenges.cloudflare.com/turnstile/v0/siteverify",
                json={"secret": settings.secret, "response": token})
            if response.status_code != 200:
                return False
            value = response.json()
            return (value.get("success") is True and value.get("hostname") == settings.hostname
                    and value.get("action") == "automl_login")
    except (httpx.HTTPError, ValueError, AttributeError):
        return False
