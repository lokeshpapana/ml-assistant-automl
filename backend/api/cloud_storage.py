"""Explicit owner-initiated cloud backups; never called by an agent tool."""
from __future__ import annotations

import asyncio
import hashlib
import math
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.auth import COOKIE, owner_auth
from backend.config import settings
from backend.database import get_async_session
from backend.database.models import Dataset, DatasetStatus, Project, ProjectStatus, Run
from backend.supabase_cloud import (CloudError, CloudIdentity, DATASETS, MAX_BYTES,
                                    TABLE, list_records, put_file, save_record)

router = APIRouter(prefix="/cloud-storage", include_in_schema=False)


class Consent(BaseModel):
    model_config = ConfigDict(extra="forbid")
    confirm: Literal[True]


def identity(request: Request) -> CloudIdentity:
    # In-process agents are not allowed to trigger transfers. Browser cookie
    # plus existing same-origin middleware and an explicit confirmation.
    if request.scope.get("automl_internal_marker") is not None:
        raise HTTPException(403, "Cloud backup requires direct owner action.")
    session = owner_auth.cloud_identity(request.cookies.get(COOKIE))
    if session is None:
        raise HTTPException(409, "Cloud storage is not connected. Use the configured Supabase account.")
    return session


def safe_metrics(best: dict | None) -> dict:
    best = best if isinstance(best, dict) else {}
    fields = ("accuracy", "f1", "macro_f1", "precision", "recall", "auc",
              "roc_auc", "mae", "rmse", "mse", "r2", "score")
    out = {}
    for key in fields:
        value = best.get(key)
        if type(value) in (int, float) and math.isfinite(value):
            out[key] = value
    return out


@router.get("")
async def cloud_page():
    return FileResponse(Path(__file__).parent.parent / "static" / "cloud-storage.html")


@router.get("/status")
async def cloud_status(request: Request):
    return {"connected": owner_auth.cloud_identity(request.cookies.get(COOKIE)) is not None,
            "max_dataset_bytes": MAX_BYTES, "mode": "private-owner-only"}


@router.get("/records")
async def records(request: Request):
    account = identity(request)
    try:
        return {"projects": await list_records(account, TABLE),
                "datasets": await list_records(account, DATASETS)}
    except CloudError:
        raise HTTPException(502, "Unable to read private Supabase records.")


@router.post("/projects/{project_id}")
async def save_project(project_id: UUID, body: Consent, request: Request,
                       db: AsyncSession = Depends(get_async_session)):
    account = identity(request)
    project = await db.get(Project, project_id)
    if not project or project.status == ProjectStatus.DELETED:
        raise HTTPException(404, "Project not found.")
    # Intentionally export only structured project metadata and numeric metrics.
    # No prompts/chat, provider configuration, paths, credentials, model binary
    # or user file contents in this operation.
    datasets = (await db.scalars(select(Dataset).where(
        Dataset.project_id == project_id).order_by(Dataset.created_at).limit(501))).all()
    runs = (await db.scalars(select(Run).where(
        Run.project_id == project_id).order_by(Run.created_at).limit(501))).all()
    if len(datasets) > 500 or len(runs) > 500:
        raise HTTPException(413, "Project backup limit exceeded; no data sent.")
    snapshot = {
        "name": project.name, "description": project.description, "status": str(project.status),
        "datasets": [{"id": str(d.id), "name": d.name, "bytes": d.file_size_bytes,
                      "rows": d.rows, "columns": d.columns, "status": str(d.status)} for d in datasets],
        "runs": [{"id": r.id, "status": r.status, "stage": r.stage,
                  "metrics": safe_metrics((r.best or {}).get("metrics") or r.best)}
                 for r in runs],
    }
    try:
        saved = await save_record(account, TABLE, {"project_id": str(project_id),
             "snapshot": snapshot, "saved_at": datetime.now(UTC).isoformat()}, "owner_id,project_id")
    except CloudError:
        raise HTTPException(502, "Project backup could not be verified; local data is unchanged.")
    return {"verified": True, "record": saved}


def read_dataset(dataset: Dataset) -> bytes:
    root = Path(settings.upload_dir).resolve()
    path = Path(dataset.file_path)
    resolved = path.resolve(strict=True)
    if path.is_symlink() or root not in resolved.parents or not resolved.is_file():
        raise ValueError("Dataset is not an approved local upload.")
    if not 1 <= dataset.file_size_bytes <= MAX_BYTES:
        raise ValueError("Dataset exceeds the private backup limit.")
    with resolved.open("rb") as stream:
        data = stream.read(MAX_BYTES + 1)
    if len(data) != dataset.file_size_bytes or not 1 <= len(data) <= MAX_BYTES:
        raise ValueError("Dataset changed or exceeds the private backup limit.")
    return data


@router.post("/datasets/{dataset_id}")
async def save_dataset(dataset_id: UUID, body: Consent, request: Request,
                       db: AsyncSession = Depends(get_async_session)):
    account = identity(request)
    dataset = await db.get(Dataset, dataset_id)
    if not dataset or dataset.status != DatasetStatus.READY:
        raise HTTPException(404, "Ready dataset not found.")
    project = await db.get(Project, dataset.project_id)
    if not project or project.status == ProjectStatus.DELETED:
        raise HTTPException(404, "Project not found.")
    try:
        data = await asyncio.to_thread(read_dataset, dataset)
    except (ValueError, OSError):
        raise HTTPException(400, "Dataset missing, changed, not an approved upload, or exceeds 10 MiB.")
    digest = hashlib.sha256(data).hexdigest()
    object_path = f"{account.config.owner_id}/{dataset.project_id}/{dataset.id}/{digest}"
    try:
        await put_file(account, object_path, data, digest)
        saved = await save_record(account, DATASETS, {
            "project_id": str(dataset.project_id), "dataset_id": str(dataset.id),
            "object_path": object_path, "sha256": digest, "size_bytes": len(data),
            "name": dataset.name, "saved_at": datetime.now(UTC).isoformat()
        }, "owner_id,project_id,dataset_id")
    except CloudError:
        raise HTTPException(502, "Cloud backup not confirmed. Local data is unchanged; a retry can verify the same file.")
    return {"verified": True, "record": saved}
