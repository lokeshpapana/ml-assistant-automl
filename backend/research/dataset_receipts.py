"""Action-first, project/session scoped dataset discovery and explicit gathering."""
from __future__ import annotations

import asyncio
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from uuid import UUID, uuid4

from backend.config import settings
from backend import database
from backend.database.models import Dataset, DatasetStatus, Session
from backend.filecheck import check_size, dataset_info, read_tabular
from backend.research.dataset_catalog import collect_dataset_evidence, normalize_public_topic, render_dataset_report
from backend.research.dataset_sample import can_gather, gather_sample
from backend.research.evidence import _safe_markdown

MAX_RECEIPTS = 20
STATE_KEY = "dataset_search_receipts"
PENDING_KEY = "dataset_sample_pending"
SAMPLES_KEY = "dataset_sample_receipts"

_SEARCH = re.compile(
    r"\s*(?:(?:please|can you|could you)\s+)?(?:dataset search\s*:\s*|"
    r"(?:find|discover|search for|search)\s+(?:some\s+)?(?:public\s+|online\s+)?datasets?"
    r"(?:\s*:\s*|\s+(?:for|about|on)\s*:?\s+))(.+?)\s*[.!?]?\s*", re.I | re.S)
_SHOW = re.compile(r"\s*(?:show|view)\s+(?:the\s+)?(?:latest\s+)?(?:dataset search|dataset evidence|dataset discovery)(?:\s+(?:receipt|results?))?[.! ]*", re.I)
_PREPARE = re.compile(r"\s*(?:gather|download)\s+(?:a\s+)?sample\s+(D[1-9])\s*[.! ]*", re.I)
_CONFIRM = re.compile(r"\s*confirm\s+gather\s+sample\s+(D[1-9])\s*[.! ]*", re.I)
_CANCEL = re.compile(r"\s*cancel\s+gather\s+sample\s*[.! ]*", re.I)


async def _session(db, project_id, session_id):
    row = await db.get(Session, UUID(str(session_id)))
    if not row or str(row.project_id) != str(project_id):
        raise ValueError("The selected session does not belong to this project.")
    return row


async def get_dataset_receipt(project_id, session_id, report_id):
    async with database.async_session_maker() as db:
        row = await _session(db, project_id, session_id)
        reports = (row.metadata_ or {}).get(STATE_KEY) or []
        return next((x for x in reports if x.get("report_id") == report_id), None)


def _link(project_id, session_id, rid):
    return f"\n\n[Open dataset discovery receipt (JSON)](/sessions/{UUID(str(session_id))}/dataset-evidence/{UUID(str(rid))}?project_id={UUID(str(project_id))})"


def _render_catalog(report, project_id, session_id):
    eligible = [r["evidence_id"] for r in report["datasets"] if can_gather(r)]
    choices = ("\n\nAvailable sample actions: " + "; ".join(f"**Gather sample {cid}**" for cid in eligible)
               + ". Select one to review what would be downloaded." if eligible else
               "\n\nNo candidate qualified for the bounded sample tool. Use the linked catalogs to review suitability and license.")
    return render_dataset_report(report) + _link(project_id, session_id, report["report_id"]) + choices


def _validate_readback_values(frame, records):
    """Reject semantic coercion by the normal dataset parser before registry insertion."""
    import pandas as pd

    changes = 0
    for i, record in enumerate(records):
        for j, raw in enumerate(record.values()):
            parsed = frame.iat[i, j]
            if raw is None:
                if not bool(pd.isna(parsed)):
                    raise ValueError("Dataset parser changed a null into a value.")
                continue
            if bool(pd.isna(parsed)):
                raise ValueError("Dataset parser changed a value into a null.")
            if hasattr(parsed, "item"):
                parsed = parsed.item()
            if isinstance(raw, str):
                valid = isinstance(parsed, str) and parsed == raw
            elif type(raw) is bool:
                valid = type(parsed) is bool and parsed == raw
            else:
                valid = type(parsed) in (float, int) and parsed == raw
            if not valid:
                raise ValueError("Dataset parser would change a sample value or type; inspect the source instead.")
            if type(parsed) is not type(raw):
                changes += 1
    return changes


async def _register_sample(db, row, report, candidate, data, audit):
    sample_id = uuid4()
    filename = f"public-dataset-sample-{sample_id}.json"
    directory = Path(settings.upload_dir) / str(row.project_id)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / filename
    check_size(len(data), context=filename)
    created = False
    try:
        # Never overwrite any existing data; the unique server filename is not model/user input.
        with path.open("xb") as out:
            created = True
            out.write(data)
        readback = path.read_bytes()
        if len(readback) != audit["size_bytes"] or hashlib.sha256(readback).hexdigest() != audit["sha256"] or readback != data:
            raise ValueError("The saved file did not match the received bytes.")
        captured = json.loads(data)
        if json.loads(readback) != captured:
            raise ValueError("The saved JSON did not match the validated sample.")
        frame = read_tabular(path)
        info = dataset_info(frame)
        if info["rows"] != audit["rows"] or info["columns"] != audit["columns"] or info["column_names"] != audit["column_names"]:
            raise ValueError("The saved sample did not parse with its validated schema.")
        numeric_type_changes = _validate_readback_values(frame, captured)
        provenance = {**audit, "discovery_receipt": report["report_id"], "candidate_id": candidate["evidence_id"],
                      "dataset_id": str(sample_id), "sample_only": True, "training_eligible": False,
                      "parser_values_matched": True, "parser_equal_numeric_type_changes": numeric_type_changes}
        dataset = Dataset(id=sample_id, project_id=row.project_id, session_id=row.id,
                          name=f"PUBLIC SAMPLE ONLY — {candidate['name']}"[:255],
                          original_filename=filename, file_path=str(path),
                          file_size_bytes=len(data), mime_type="application/json",
                          status=DatasetStatus.READY, rows=info["rows"], columns=info["columns"],
                          column_info={"columns": info["column_names"]}, profile={"acquisition": provenance})
        meta = dict(row.metadata_ or {})
        meta[SAMPLES_KEY] = [*(meta.get(SAMPLES_KEY) or []), provenance]
        row.metadata_ = meta
        db.add(dataset)
        await db.commit()
    except Exception:
        if created:
            path.unlink(missing_ok=True)
        await db.rollback()
        raise
    return provenance


async def dataset_command(message, project_id, session_id, progress):
    search, show = _SEARCH.fullmatch(message), _SHOW.fullmatch(message)
    prepare, confirm, cancel = _PREPARE.fullmatch(message), _CONFIRM.fullmatch(message), _CANCEL.fullmatch(message)
    if not any((search, show, prepare, confirm, cancel)):
        return None
    # Compound training requests continue through the existing ML workflow instead.
    if search and re.search(r"\b(?:and|then)\s+(?:train|fit|run|deploy|build)\b", search[1], re.I):
        return None
    if not project_id or not session_id:
        return "Choose a project and session before discovering datasets."
    if search:
        try:
            topic = normalize_public_topic(search[1])
        except ValueError as exc:
            return str(exc)

    from backend.agents.ml_workflow import _lock
    lock = _lock(str(session_id))
    if lock.locked():
        return "Another operation is active in this session; no duplicate dataset action started."
    async with lock:
        try:
            async with database.async_session_maker() as db:
                row = await _session(db, project_id, session_id)
                meta = dict(row.metadata_ or {})
                reports = list(meta.get(STATE_KEY) or [])
                if show:
                    if not reports:
                        return "No dataset discovery receipt has been saved in this session."
                    return _render_catalog(reports[-1], project_id, session_id)
                if cancel:
                    meta.pop(PENDING_KEY, None)
                    row.metadata_ = meta
                    await db.commit()
                    return "Sample request cancelled. No files downloaded or datasets changed."
                if search:
                    if len(reports) >= MAX_RECEIPTS:
                        return f"This session already has {MAX_RECEIPTS} discovery receipts. Start a new session; all receipts are preserved."
                    # A fresh discovery invalidates a stale candidate approval.
                    meta.pop(PENDING_KEY, None)
                    row.metadata_ = meta
                    await db.commit()
                elif prepare:
                    if not reports:
                        return "Discover public datasets first, then select a candidate by its D-number."
                    report = reports[-1]
                    cid = prepare[1].upper()
                    candidate = next((x for x in report["datasets"] if x["evidence_id"] == cid), None)
                    if not candidate:
                        return "That candidate is not in this session's latest dataset receipt."
                    if not can_gather(candidate):
                        return "This candidate cannot be gathered safely here. Only exact, publicly verified Hugging Face repositories with supported declared permissive licenses and revision metadata are eligible for this small sample. Review the linked dataset source or use the existing separately approved acquisition workflow."
                    if len(meta.get(SAMPLES_KEY) or []) >= MAX_RECEIPTS:
                        return "This session reached its sample receipt limit. Start a new session; all existing samples are preserved."
                    if any(r.get("discovery_receipt") == report["report_id"] and r.get("candidate_id") == cid
                           for r in meta.get(SAMPLES_KEY) or []):
                        return "This candidate sample was already gathered in this session. It remains in the project datasets."
                    meta[PENDING_KEY] = {"candidate_id": cid, "report_id": report["report_id"],
                                         "expires": datetime.now(timezone.utc).timestamp() + 300}
                    row.metadata_ = meta
                    await db.commit()
                    return (f"**Ready to gather {cid}: {_safe_markdown(candidate['name'])}.** "
                            f"Declared license: {_safe_markdown(', '.join(candidate['license_declared']))}. "
                            "Review the linked catalog license before using the data. This will fetch up to 100 scalar train rows "
                            "from the public dataset viewer and register a clearly labeled local JSON sample in this project. "
                            "It is a preview-only, non-random first-row sample, not a full dataset; training and staging are disabled. No cloud backup. "
                            f"\n\nTo gather this sample, reply: Confirm gather sample {cid}\n\nThis approval expires in five minutes. Reply **Cancel gather sample** to cancel.")
                elif confirm:
                    cid = confirm[1].upper()
                    pending = meta.get(PENDING_KEY) or {}
                    if (pending.get("candidate_id") != cid or not reports
                            or pending.get("report_id") != reports[-1]["report_id"]
                            or pending.get("expires", 0) < datetime.now(timezone.utc).timestamp()):
                        return "No current matching gather approval. Request Gather sample " + cid + " first."
                    report = reports[-1]
                    candidate = next((x for x in report["datasets"] if x["evidence_id"] == cid), None)
                    # Consume the one-time explicit approval before any network activity.
                    meta.pop(PENDING_KEY, None)
                    row.metadata_ = meta
                    await db.commit()
                    if not candidate or not can_gather(candidate):
                        return "This candidate is no longer eligible; no files downloaded."
        except (ValueError, TypeError, AttributeError):
            return "The selected session does not belong to this project or is unavailable."

        if search:
            if progress:
                await progress("Searching public OpenML, Hugging Face and DataCite datasets...")
            try:
                report = await collect_dataset_evidence(topic)
                async with database.async_session_maker() as db:
                    row = await _session(db, project_id, session_id)
                    meta = dict(row.metadata_ or {})
                    previous = list(meta.get(STATE_KEY) or [])
                    if len(previous) >= MAX_RECEIPTS:
                        return "Receipt capacity reached; existing receipts preserved."
                    meta[STATE_KEY] = [*previous, report]
                    row.metadata_ = meta
                    await db.commit()
            except Exception:
                return "Dataset catalogs were unavailable or the receipt could not be saved; no dataset is claimed."
            return _render_catalog(report, project_id, session_id)
        if progress:
            await progress("Rechecking candidate identity and license, then validating the bounded public sample...")
        try:
            data, audit = await asyncio.wait_for(gather_sample(candidate), 27)
            async with database.async_session_maker() as db:
                row = await _session(db, project_id, session_id)
                receipt = await _register_sample(db, row, report, candidate, data, audit)
        except ValueError as exc:
            return "Sample not registered. " + _safe_markdown(str(exc))
        except Exception:
            return "Sample not registered: source unavailable, unsafe response, or local validation/storage failed. No result or training claimed."
        return (f"**Public sample saved and verified locally.** {receipt['rows']} rows, {receipt['columns']} columns, "
                f"{receipt['null_cells']} null cells, {receipt['exact_duplicate_rows']} exact duplicate rows. "
                f"SHA-256 `{receipt['sha256']}`. "
                f"[Open registered dataset metadata](/datasets/{receipt['dataset_id']}). "
                "First rows only; not representative, not a full dataset or a verified benchmark. No staging, cloud backup or training.")
