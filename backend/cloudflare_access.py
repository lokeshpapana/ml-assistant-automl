"""Optional, fail-closed identity gate for a named Cloudflare Access application.

The local-only owner password gate remains mandatory. Only the operator's
fixed HTTPS hostname, issuer, application audience and verified email are
accepted. Never authorize a caller from an unsigned forwarding header.
"""
from dataclasses import dataclass
from functools import lru_cache
import os
import re

from starlette.datastructures import Headers

_NAMES = (
    "AUTOML_CF_PUBLIC_ORIGIN",
    "AUTOML_CF_ACCESS_ISSUER",
    "AUTOML_CF_ACCESS_AUD",
    "AUTOML_CF_OWNER_EMAIL",
)


@dataclass(frozen=True)
class AccessConfig:
    origin: str
    issuer: str
    audience: str
    email: str

    @property
    def host(self) -> str:
        return self.origin.removeprefix("https://")


def access_config() -> AccessConfig | None:
    values = tuple(os.environ.get(name, "").strip() for name in _NAMES)
    if not any(values):
        return None
    origin, issuer, aud, email = values
    # A named, fixed DNS hostname only (no path, wildcard, credentials or port).
    if not re.fullmatch(r"https://(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,63}", origin):
        raise ValueError("Invalid Cloudflare deployment origin.")
    if origin.endswith(".trycloudflare.com") or origin == "https://localhost":
        raise ValueError("Use a named Cloudflare Access application, not a Quick Tunnel.")
    if not re.fullmatch(r"https://[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.cloudflareaccess\.com", issuer):
        raise ValueError("Invalid Cloudflare Access issuer.")
    if not re.fullmatch(r"[a-f0-9]{64}", aud):
        raise ValueError("Invalid Cloudflare Access audience.")
    if not re.fullmatch(r"[^\s@*]+@[^\s@*]+\.[^\s@*]+", email) or len(email) > 254:
        raise ValueError("Exactly one owner email is required.")
    return AccessConfig(origin, issuer, aud, email.lower())


@lru_cache(maxsize=4)
def _jwks(issuer: str):
    import jwt
    # The URL is derived only from the configured issuer, never a JWT claim.
    return jwt.PyJWKClient(issuer + "/cdn-cgi/access/certs",
                           cache_jwk_set=True, lifespan=300, timeout=4)


def verify_assertion(config: AccessConfig, headers: Headers) -> int | None:
    """Return signed token expiry, or deny. Only valid human app JWTs."""
    import jwt
    tokens = headers.getlist("cf-access-jwt-assertion")
    if len(tokens) != 1 or not (1 <= len(tokens[0]) <= 8192):
        return None
    raw = tokens[0]
    try:
        header = jwt.get_unverified_header(raw)
        if header.get("alg") != "RS256" or not isinstance(header.get("kid"), str) or not 1 <= len(header["kid"]) <= 128:
            return None
        key = _jwks(config.issuer).get_signing_key_from_jwt(raw).key
        claims = jwt.decode(raw, key, algorithms=["RS256"], audience=config.audience,
                            issuer=config.issuer,
                            options={"require": ["iss", "aud", "exp", "iat", "sub", "email", "type"]})
        if claims["type"] != "app" or not isinstance(claims["sub"], str) or not claims["sub"]:
            return None
        if not isinstance(claims["email"], str) or claims["email"].lower() != config.email:
            return None
        if not isinstance(claims["exp"], int) or isinstance(claims["exp"], bool):
            return None
        return claims["exp"]
    except (jwt.PyJWTError, ValueError, TypeError, OSError):
        return None
