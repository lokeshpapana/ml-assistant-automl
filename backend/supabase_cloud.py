"""Opt-in Supabase owner identity and private data backup.

AutoML currently has one local workspace per server. Never grant that
workspace to arbitrary authenticated accounts. No service-role key is used.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from datetime import datetime
from uuid import UUID

import httpx


@dataclass(frozen=True)
class CloudConfig:
    url: str
    key: str = field(repr=False)
    owner_id: str


def cloud_config() -> CloudConfig | None:
    values = tuple(os.environ.get(n, "").strip() for n in (
        "AUTOML_SUPABASE_URL", "AUTOML_SUPABASE_PUBLISHABLE_KEY",
        "AUTOML_SUPABASE_OWNER_ID",
    ))
    if not any(values):
        return None
    url, key, owner = values
    if not re.fullmatch(r"https://[a-z0-9]{20}\.supabase\.co", url):
        raise ValueError("Configure a Supabase project HTTPS URL.")
    # Require the public, RLS-respecting key; never accept a service-role secret.
    if not re.fullmatch(r"sb_publishable_[A-Za-z0-9_-]{15,256}", key):
        raise ValueError("Configure a Supabase publishable key.")
    return CloudConfig(url, key, str(UUID(owner)))


@dataclass(frozen=True)
class CloudIdentity:
    config: CloudConfig
    access_token: str = field(repr=False)
    expires_in: int


class CloudError(Exception):
    """Safe generic error. Never reflect third-party response bodies."""


def client() -> httpx.AsyncClient:
    return httpx.AsyncClient(timeout=15, follow_redirects=False, trust_env=False)


def headers(config: CloudConfig, token: str | None = None) -> dict[str, str]:
    result = {"apikey": config.key}
    if token:
        result["Authorization"] = "Bearer " + token
    return result


async def _exchange(config: CloudConfig, grant: str, payload: dict,
                    provider: str | None = None) -> CloudIdentity | None:
    """Verify the account through Auth, not locally decoded untrusted JWTs."""
    try:
        async with client() as http:
            response = await http.post(config.url + "/auth/v1/token",
                params={"grant_type": grant}, headers=headers(config), json=payload)
            if response.status_code in (400, 401, 403):
                return None
            if response.status_code != 200:
                raise CloudError("Identity service unavailable.")
            result = response.json()
            token = result["access_token"]
            expiry = result["expires_in"]
            if not isinstance(token, str) or not 1 <= len(token) <= 8192:
                raise CloudError("Identity service unavailable.")
            if type(expiry) is not int or expiry <= 0:
                raise CloudError("Identity service unavailable.")
            verified = await http.get(config.url + "/auth/v1/user", headers=headers(config, token))
            if verified.status_code != 200:
                return None
            user = verified.json()
            if not isinstance(user, dict) or user.get("id") != config.owner_id or not user.get("email_confirmed_at"):
                return None
            if provider:
                identities = user.get("identities")
                if not isinstance(identities, list) or not any(
                    isinstance(item, dict) and item.get("provider") == provider for item in identities
                ):
                    return None
            # No refresh or third-party provider tokens are retained.
            return CloudIdentity(config, token, min(expiry, 3600))
    except (httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError) as exc:
        raise CloudError("Identity service unavailable.") from exc


async def sign_in(config: CloudConfig, email: str, password: str) -> CloudIdentity | None:
    return await _exchange(config, "password", {"email": email, "password": password})


async def exchange_oauth_code(config: CloudConfig, code: str, verifier: str,
                              provider: str) -> CloudIdentity | None:
    return await _exchange(config, "pkce", {"auth_code": code, "code_verifier": verifier}, provider)


BUCKET = "automl-private-data"
TABLE = "automl_project_backups"
DATASETS = "automl_dataset_backups"
MAX_BYTES = 10 * 1024 * 1024


async def _json_request(identity: CloudIdentity, method: str, resource: str,
                        *, params: dict | None = None, payload: dict | None = None) -> list:
    h = headers(identity.config, identity.access_token)
    if payload is not None:
        h["Prefer"] = "resolution=merge-duplicates,return=representation"
    try:
        async with client() as http:
            r = await http.request(method, identity.config.url + "/rest/v1/" + resource,
                                   headers=h, params=params, json=payload)
            if r.status_code not in (200, 201):
                raise CloudError("Cloud database request failed.")
            value = r.json()
            if not isinstance(value, list) or any(not isinstance(row, dict) for row in value):
                raise CloudError("Cloud database response invalid.")
            return value
    except (httpx.HTTPError, ValueError) as exc:
        raise CloudError("Cloud database request failed.") from exc


async def save_record(identity: CloudIdentity, table: str, payload: dict, conflict: str) -> dict:
    row = {**payload, "owner_id": identity.config.owner_id}
    values = await _json_request(identity, "POST", table,
                                 params={"on_conflict": conflict}, payload=row)
    # Treat mismatched database responses as a failure, not a successful upload.
    if len(values) != 1 or any(values[0].get(k) != v for k, v in row.items() if k != "saved_at"):
        raise CloudError("Saved database record did not match.")
    try:
        if datetime.fromisoformat(values[0]["saved_at"]) != datetime.fromisoformat(row["saved_at"]):
            raise CloudError("Saved database timestamp did not match.")
    except (ValueError, KeyError, TypeError) as exc:
        raise CloudError("Saved database timestamp invalid.") from exc
    return values[0]


async def list_records(identity: CloudIdentity, table: str) -> list:
    values = await _json_request(identity, "GET", table, params={
        "owner_id": "eq." + identity.config.owner_id, "select": "*", "limit": "100",
        "order": "saved_at.desc"})
    if any(row.get("owner_id") != identity.config.owner_id for row in values):
        raise CloudError("Cloud account scope mismatch.")
    return values


async def put_file(identity: CloudIdentity, path: str, data: bytes, digest: str) -> None:
    import hashlib
    if len(data) > MAX_BYTES or hashlib.sha256(data).hexdigest() != digest:
        raise CloudError("Dataset size or integrity invalid.")
    endpoint = identity.config.url + "/storage/v1/object/" + BUCKET + "/" + path
    h = headers(identity.config, identity.access_token)
    try:
        async with client() as http:
            # Content addressed; an existing identical object is safe to reuse.
            r = await http.post(endpoint, headers={**h, "Content-Type": "application/octet-stream",
                                                  "x-upsert": "false"}, content=data)
            if r.status_code not in (200, 201, 409, 400):
                raise CloudError("Cloud file upload failed.")
            # Supabase has returned 400 or 409 for already-existing objects.
            # Either way, accept only an exact independently read-back file.
            async with http.stream("GET", endpoint, headers=h) as read:
                if read.status_code != 200:
                    raise CloudError("Cloud file readback failed.")
                checked = hashlib.sha256()
                size = 0
                async for chunk in read.aiter_bytes():
                    size += len(chunk)
                    if size > len(data):
                        raise CloudError("Cloud file size mismatch.")
                    checked.update(chunk)
                if size != len(data) or checked.hexdigest() != digest:
                    raise CloudError("Cloud file hash mismatch.")
    except httpx.HTTPError as exc:
        raise CloudError("Cloud file transfer failed.") from exc
