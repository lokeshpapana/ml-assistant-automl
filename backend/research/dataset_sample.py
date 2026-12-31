"""Bounded, explicit Hugging Face public tabular sample gathering."""
from __future__ import annotations

import hashlib
import json
import math
import re
from datetime import datetime, timezone
from urllib.parse import quote

import httpx

from backend.research.dataset_catalog import HF_ID, SOURCE_URLS, TIMEOUT, _hf_licenses, _json

# Only a small clear subset of declared licenses is supported by this tool.
# A dataset card declaration does not independently prove all rights.
SAMPLE_LICENSES = {"cc0-1.0", "cc-by-4.0", "cc-by-3.0", "mit", "apache-2.0", "bsd-3-clause", "bsd-2-clause"}
VIEWER = "https://datasets-server.huggingface.co"
MAX_ROWS = 100
MAX_COLUMNS = 100
MAX_SAMPLE_BYTES = 512_000


def is_discovery_sample(profile) -> bool:
    """Registered samples are preview-only, never automatic training candidates."""
    origin = profile.get("acquisition") if isinstance(profile, dict) else None
    return isinstance(origin, dict) and origin.get("sample_only") is True


def _eligible_license(values: list[str]) -> bool:
    return bool(values) and all(v.strip().casefold() in SAMPLE_LICENSES for v in values)


def can_gather(candidate: dict) -> bool:
    return (candidate.get("source") == "huggingface" and candidate.get("status") == "identity_verified"
            and candidate.get("catalog_access") == "public_ungated_verified"
            and isinstance(candidate.get("identifier"), str) and bool(HF_ID.fullmatch(candidate["identifier"]))
            and _eligible_license(candidate.get("license_declared") or [])
            and isinstance(candidate.get("revision"), str) and bool(re.fullmatch(r"[0-9a-fA-F]{40}", candidate["revision"])))


def _public_and_unchanged(info: dict, candidate: dict) -> bool:
    return (isinstance(info, dict) and info.get("id") == candidate["identifier"]
            and info.get("private") is False and info.get("gated") is False and not info.get("disabled")
            and info.get("sha") == candidate["revision"]
            and set(_hf_licenses(info)) == set(candidate["license_declared"]))


def _canonical(value) -> bytes:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"), sort_keys=True).encode()


def _validate_rows(payload: dict) -> tuple[bytes, dict]:
    features = payload.get("features")
    items = payload.get("rows")
    if not isinstance(features, list) or not 1 <= len(features) <= MAX_COLUMNS:
        raise ValueError("Unsupported sample schema.")
    if not isinstance(items, list) or not 1 <= len(items) <= MAX_ROWS:
        raise ValueError("Sample row count is missing or outside the limit.")
    columns = [f.get("name") for f in features if isinstance(f, dict)]
    if (len(columns) != len(features) or any(not isinstance(n, str) or not n.strip() or len(n) > 200
                                            or "\x00" in n for n in columns)
            or len(set(columns)) != len(columns)):
        raise ValueError("Invalid, ambiguous or duplicate column names.")
    records, missing, seen = [], dict.fromkeys(columns, 0), set()
    duplicates = 0
    for ordinal, entry in enumerate(items):
        if (not isinstance(entry, dict) or type(entry.get("row_idx")) is not int
                or entry.get("row_idx") != ordinal or entry.get("truncated_cells")):
            raise ValueError("Viewer returned missing, reordered or truncated rows.")
        values = entry.get("row")
        if not isinstance(values, dict) or set(values) != set(columns):
            raise ValueError("Sample row does not match its declared schema.")
        for col, value in values.items():
            if value is not None and type(value) not in (str, float, int, bool):
                raise ValueError("Only scalar tabular samples are supported; media/nested data not downloaded.")
            if isinstance(value, float) and not math.isfinite(value):
                raise ValueError("Non-finite sample number.")
            if isinstance(value, str) and (len(value) > 8000 or "\x00" in value):
                raise ValueError("Sample cell exceeds the configured bound.")
            if value is None:
                missing[col] += 1
        normalized = {k: values[k] for k in columns}
        row_key = _canonical(normalized)
        if row_key in seen:
            duplicates += 1
        seen.add(row_key)
        records.append(normalized)
    data = json.dumps(records, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
    if len(data) > MAX_SAMPLE_BYTES:
        raise ValueError("Sample exceeds the configured file size limit.")
    return data, {"rows": len(records), "columns": len(columns), "column_names": columns,
                  "null_cells": sum(missing.values()), "nulls_by_column": missing, "exact_duplicate_rows": duplicates,
                  "sha256": hashlib.sha256(data).hexdigest(), "size_bytes": len(data)}


async def gather_sample(candidate: dict, *, client: httpx.AsyncClient | None = None) -> tuple[bytes, dict]:
    if not can_gather(candidate):
        raise ValueError("Candidate is not eligible for bounded sample gathering.")
    own = client is None
    if own:
        client = httpx.AsyncClient(timeout=TIMEOUT, follow_redirects=False, trust_env=False,
                                   headers={"User-Agent": "AutoML-Dataset-Evidence/1.0", "Accept": "application/json"})
    assert client is not None
    try:
        identifier = candidate["identifier"]
        endpoint = SOURCE_URLS["huggingface"] + "/" + quote(identifier, safe="/")
        before = await _json(client, endpoint)
        if not _public_and_unchanged(before, candidate):
            raise ValueError("Repository visibility, revision or declared license changed; search again.")
        listing = await _json(client, VIEWER + "/splits", params={"dataset": identifier})
        splits = listing.get("splits")
        if not isinstance(splits, list):
            raise ValueError("No usable split metadata.")
        configs = {s["config"] for s in splits[:1000] if isinstance(s, dict) and s.get("dataset") == identifier
                   and s.get("split") == "train" and isinstance(s.get("config"), str)
                   and 0 < len(s["config"]) <= 100}
        if len(configs) != 1 or listing.get("pending") or listing.get("failed"):
            raise ValueError("No unambiguous, available train configuration. Use the source's full review workflow.")
        config = configs.pop()
        payload = await _json(client, VIEWER + "/rows", params={
            "dataset": identifier, "config": config, "split": "train", "offset": 0, "length": MAX_ROWS})
        data, audit = _validate_rows(payload)
        after = await _json(client, endpoint)
        if not _public_and_unchanged(after, candidate):
            raise ValueError("Repository visibility, revision or declared license changed during retrieval.")
        return data, {**audit, "source": "huggingface_dataset_viewer", "identifier": identifier,
                      "source_url": candidate["source_url"], "config": config, "split": "train", "offset": 0,
                      "requested_rows": MAX_ROWS, "observed_catalog_revision": candidate["revision"],
                      "license_declared": candidate["license_declared"], "retrieved_at": datetime.now(timezone.utc).isoformat(),
                      "scope": "partial_nonrandom_sample", "source_revision_verification": "catalog metadata checked before/after; viewer cache revision is not independently verified",
                      "limitations": "First rows only, not representative or full dataset; license declarations are not rights clearance. No staging or training."}
    finally:
        if own:
            await client.aclose()
