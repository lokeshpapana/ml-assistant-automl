"""Public dataset discovery receipts. Metadata only, not data quality claims.

No dynamic URLs, credentials, model calls, training, downloads or private data.
Official public catalog APIs supply the candidates. Exact identities and bounded
metadata are recorded; license declarations are not legal clearance.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import re
import uuid
from datetime import datetime, timezone
from typing import Any, Literal
from urllib.parse import quote

import httpx
from pydantic import BaseModel, Field

from backend.research.evidence import DOI, _plain, _safe_markdown

MAX_PER_SOURCE = 3
MAX_RESPONSE_BYTES = 1_500_000
TIMEOUT = 6.0
HF_ID = re.compile(r"[A-Za-z0-9_-][A-Za-z0-9_.-]{0,95}(?:/[A-Za-z0-9_-][A-Za-z0-9_.-]{0,95})?")
SECRET = re.compile(
    r"(?i)(?:nvapi-|gsk_|sk-[A-Za-z0-9]|ghp_|github_pat_|Bearer\s+|"
    r"api[_ -]?key\s*[:=]|password\s*[:=]|secret\s*[:=]|private[_ -]?key\s*[:=]|"
    r"https?://|file://|[a-z]:[\\/]|[\w.+-]+@[\w.-]+\.[A-Za-z]{2,})"
)
SOURCE_URLS = {
    "openml": "https://www.openml.org/api/v1/json/data",
    "huggingface": "https://huggingface.co/api/datasets",
    "datacite": "https://api.datacite.org/dois",
}


class DatasetRecord(BaseModel):
    evidence_id: str = ""
    source: Literal["openml", "huggingface", "datacite"]
    identifier: str
    name: str
    source_url: str
    verification_endpoint: str
    status: Literal["catalog_record", "identity_verified"]
    revision: str | None = None
    license_declared: list[str] = Field(default_factory=list)
    license_status: Literal["declared_review_required", "unknown"] = "unknown"
    format: list[str] = Field(default_factory=list)
    catalog_access: Literal["public_metadata", "listed_public_repository", "public_ungated_verified", "listed_active"] = "public_metadata"
    rows_reported: int | None = None
    columns_reported: int | None = None
    missing_values_reported: int | None = None
    target_suggestion: str | None = None
    publication_year: int | None = None
    description: str = ""
    metadata_sha256: str = ""
    inspected_data: bool = False


def normalize_public_topic(value: str) -> str:
    value = " ".join(value.split())
    if not 3 <= len(value) <= 150:
        raise ValueError("Enter a public dataset topic or catalog name of 3–150 characters.")
    if SECRET.search(value) or value.startswith(("/", "~", ".")):
        raise ValueError("Use public search terms only; remove credentials, personal contact details, paths or URLs.")
    return value


def _scalar(value: Any, cap: int = 200) -> str:
    return _plain(value, cap) if isinstance(value, (str, int)) and not isinstance(value, bool) else ""


def _strings(value: Any, cap: int = 100) -> list[str]:
    values = value if isinstance(value, list) else [value]
    return list(dict.fromkeys(v for x in values[:8] if (v := _scalar(x, cap)) and v.lower() not in {"unknown", "none", "n/a"}))


def _int(value: Any) -> int | None:
    try:
        if isinstance(value, bool):
            return None
        n = int(str(value).removesuffix(".0"))
        return n if 0 <= n <= 10**12 else None
    except (ValueError, TypeError):
        return None


def _seal(record: DatasetRecord) -> DatasetRecord:
    if record.license_declared:
        record.license_status = "declared_review_required"
    record.metadata_sha256 = hashlib.sha256(json.dumps(
        record.model_dump(exclude={"metadata_sha256", "evidence_id"}), sort_keys=True,
        ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()
    return record


async def _json(client: httpx.AsyncClient, url: str, **kwargs: Any) -> Any:
    # Do not follow server links/redirects. The caller constructs only known endpoints.
    async with client.stream("GET", url, follow_redirects=False, **kwargs) as response:
        response.raise_for_status()
        body = bytearray()
        async for chunk in response.aiter_bytes():
            if len(body) + len(chunk) > MAX_RESPONSE_BYTES:
                raise ValueError("Catalog response exceeded its configured size limit.")
            body.extend(chunk)
        return json.loads(body)


async def _openml(client: httpx.AsyncClient, query: str) -> list[DatasetRecord]:
    base = SOURCE_URLS["openml"]
    # OpenML v1 data_name is an exact catalog name, not arbitrary natural language.
    name = "_".join(re.findall(r"[A-Za-z0-9-]+", query))[:120]
    if not name:
        return []
    payload = await _json(client, f"{base}/list/status/active/limit/{MAX_PER_SOURCE}/data_name/{quote(name, safe='')}")
    items = payload.get("data", {}).get("dataset", [])
    if isinstance(items, dict):
        items = [items]
    if not isinstance(items, list):
        raise ValueError("Invalid OpenML dataset list.")
    candidates = []
    for item in items[:MAX_PER_SOURCE]:
        if not isinstance(item, dict):
            continue
        did = _int(item.get("did"))
        title = _scalar(item.get("name"))
        if not did or not title or item.get("status", "active") != "active":
            continue
        qualities = item.get("quality") or []
        if isinstance(qualities, dict):
            qualities = [qualities]
        quality = {str(q.get("name")): q.get("value") for q in qualities if isinstance(q, dict)}
        endpoint = f"{base}/{did}"
        try:
            detail = (await _json(client, endpoint)).get("data_set_description", {})
            if _int(detail.get("id")) != did or _scalar(detail.get("name")).casefold() != title.casefold():
                continue
            if detail.get("status", "active") != "active":
                continue
            status = "identity_verified"
        except (httpx.HTTPError, ValueError, TypeError, AttributeError):
            detail, status = {}, "catalog_record"
        candidates.append(_seal(DatasetRecord(
            source="openml", identifier=str(did), name=title, source_url=f"https://www.openml.org/d/{did}",
            verification_endpoint=endpoint if status == "identity_verified" else base,
            status=status, revision=_scalar(detail.get("version") or item.get("version")) or None,
            license_declared=_strings(detail.get("licence") or detail.get("license") or item.get("licence")),
            format=_strings(detail.get("format") or item.get("format")), catalog_access="listed_active",
            rows_reported=_int(quality.get("NumberOfInstances")),
            columns_reported=_int(quality.get("NumberOfFeatures")),
            missing_values_reported=_int(quality.get("NumberOfMissingValues")),
            target_suggestion=_scalar(detail.get("default_target_attribute")) or None,
            description=_scalar(detail.get("description"), 600))))
    return candidates


def _hf_licenses(item: dict) -> list[str]:
    card = item.get("cardData")
    license_values = _strings(card.get("license")) if isinstance(card, dict) else []
    tags = item.get("tags")
    if not license_values and isinstance(tags, list):
        license_values = _strings([tag.removeprefix("license:") for tag in tags if isinstance(tag, str) and tag.startswith("license:")])
    return license_values


async def _hf(client: httpx.AsyncClient, query: str) -> list[DatasetRecord]:
    base = SOURCE_URLS["huggingface"]
    data = await _json(client, base, params={"search": query, "limit": MAX_PER_SOURCE * 2,
                                              "full": "true", "sort": "downloads", "direction": "-1"})
    if not isinstance(data, list):
        raise ValueError("Invalid Hugging Face dataset list.")
    candidates = []
    for item in data[: MAX_PER_SOURCE * 2]:
        if not isinstance(item, dict):
            continue
        identifier = item.get("id")
        if (not isinstance(identifier, str) or not HF_ID.fullmatch(identifier) or
                item.get("private") is not False or item.get("gated") not in (False, None) or item.get("disabled")):
            continue
        endpoint = f"{base}/{quote(identifier, safe='/')}"
        try:
            detail = await _json(client, endpoint)
        except (httpx.HTTPError, ValueError, TypeError):
            detail = None
        if detail is not None:
            if (not isinstance(detail, dict) or detail.get("id") != identifier or
                    detail.get("private") is not False or detail.get("gated") not in (False, None) or detail.get("disabled")):
                continue
            status = "identity_verified"
        else:
            detail, status = item, "catalog_record"
        # A repository's tag/category is not proof of content, rows or target.
        candidates.append(_seal(DatasetRecord(
            source="huggingface", identifier=identifier, name=identifier,
            status=status, source_url=f"https://huggingface.co/datasets/{quote(identifier, safe='/')}",
            verification_endpoint=endpoint if status == "identity_verified" else base,
            catalog_access=("public_ungated_verified" if status == "identity_verified" and detail.get("gated") is False
                            else "listed_public_repository"),
            revision=_scalar(detail.get("sha")) or None, license_declared=_hf_licenses(detail),
            description=_scalar(detail.get("description"), 600))))
        if len(candidates) >= MAX_PER_SOURCE:
            break
    return candidates


async def _datacite(client: httpx.AsyncClient, query: str) -> list[DatasetRecord]:
    base = SOURCE_URLS["datacite"]
    # Escaped phrase, type filter, one page; never execute a free-form catalog query.
    literal = query.replace("\\", "\\\\").replace('"', '\\"')
    data = await _json(client, base, params={
        "query": f'types.resourceTypeGeneral:Dataset AND "{literal}"',
        "page[size]": MAX_PER_SOURCE, "disable-facets": "true"})
    candidates = []
    for item in (data.get("data") or [])[:MAX_PER_SOURCE]:
        if not isinstance(item, dict) or not isinstance(item.get("attributes"), dict):
            continue
        a = item["attributes"]
        doi = a.get("doi")
        if (not isinstance(doi, str) or len(doi) > 250 or not DOI.fullmatch(doi) or
                str(item.get("id", "")).lower() != doi.lower() or
                (a.get("types") or {}).get("resourceTypeGeneral") != "Dataset"):
            continue
        title = next((_scalar(t.get("title")) for t in (a.get("titles") or [])
                      if isinstance(t, dict) and _scalar(t.get("title"))), "")
        if not title:
            continue
        # DataCite already returns the registered DOI metadata resource itself.
        # This receipt does not fetch whatever URL the metadata names.
        rights = _strings([x.get("rightsIdentifier") or x.get("rights") or x.get("rightsUri")
                           for x in (a.get("rightsList") or []) if isinstance(x, dict)])
        description = next((_scalar(x.get("description"), 600) for x in (a.get("descriptions") or [])
                            if isinstance(x, dict) and _scalar(x.get("description"))), "")
        candidates.append(_seal(DatasetRecord(
            source="datacite", identifier=doi.lower(), name=title,
            source_url="https://doi.org/" + quote(doi.lower(), safe="/"),
            verification_endpoint=base + "/" + quote(doi.lower(), safe=""),
            status="catalog_record", revision=_scalar(a.get("version")) or None,
            license_declared=rights, format=_strings(a.get("formats")),
            publication_year=_int(a.get("publicationYear")), description=description)))
    return candidates


async def collect_dataset_evidence(query: str, *, client: httpx.AsyncClient | None = None) -> dict:
    query = normalize_public_topic(query)
    checked = datetime.now(timezone.utc).isoformat()
    owned = client is None
    if owned:
        client = httpx.AsyncClient(timeout=TIMEOUT, follow_redirects=False, trust_env=False,
                                   headers={"User-Agent": "AutoML-Dataset-Evidence/1.0", "Accept": "application/json"})
    assert client is not None

    async def run(fn):
        try:
            rows = await asyncio.wait_for(fn(client, query), timeout=14)
            return {"status": "ok", "count": len(rows)}, rows
        except (httpx.HTTPError, asyncio.TimeoutError, ValueError, TypeError, KeyError, AttributeError):
            return {"status": "unavailable", "count": 0}, []

    try:
        result = await asyncio.gather(*(run(fn) for fn in (_openml, _hf, _datacite)))
    finally:
        if owned:
            await client.aclose()

    records, statuses, seen = [], {}, set()
    for source, (outcome, rows) in zip(("openml", "huggingface", "datacite"), result):
        statuses[source] = outcome
        for row in rows:
            identity = (row.source, row.identifier.casefold())
            if identity in seen:
                continue
            seen.add(identity)
            row.evidence_id = f"D{len(records)+1}"
            records.append(row.model_dump())

    return {"schema_version": 1, "report_id": str(uuid.uuid4()), "query": query,
            "checked_at": checked, "catalogs": statuses, "datasets": records,
            "limitations": "Metadata discovery only. Catalog counts and licenses are publisher-reported, may be stale, and are not verified dataset contents or legal clearance. No files were downloaded, no rows inspected, no project dataset changed and no training started. OpenML uses exact catalog names, while the other catalogs use bounded term/phrase searches; absence from this limited search does not prove absence from the catalogs. Review licenses and audit actual selected data before use."}


def render_dataset_report(report: dict) -> str:
    rows = report.get("datasets", [])
    lines = [f"**Dataset discovery receipt — {len(rows)} candidates.**",
             "Public topic: " + _safe_markdown(report["query"]),
             f"Report ID: `{report['report_id']}`. Checked {report['checked_at']}.",
             "Catalogs: " + "; ".join(f"{k}: {v['status']} ({v['count']})"
                                      for k, v in report["catalogs"].items()) + "."]
    for r in rows:
        dimensions = ("; " + ", ".join(
            f"{r[key]:,} {label}" for key, label in
            (("rows_reported", "reported rows"), ("columns_reported", "reported columns"),
             ("missing_values_reported", "reported missing values")) if r[key] is not None))
        license_text = ", ".join(r["license_declared"]) or "not declared"
        target = ("; reported target: " + _safe_markdown(r["target_suggestion"])) if r["target_suggestion"] else ""
        lines.append(f"- {r['evidence_id']}: [{_safe_markdown(r['name'])}]({r['source_url']}) — "
                     f"{r['source']}, {r['status']}; license: {_safe_markdown(license_text)}; "
                     f"license review required{dimensions if dimensions != '; ' else ''}{target}; "
                     f"metadata SHA-256 `{r['metadata_sha256'][:12]}…`.")
    if not rows:
        lines.append("No catalog records returned; this is not proof that no relevant dataset exists.")
    lines.append(report["limitations"])
    return "\n\n".join(lines)
