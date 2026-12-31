"""Session-scoped receipts for explicit public research, no training."""
from __future__ import annotations

import re
from uuid import UUID

from backend import database
from backend.database.models import Session
from backend.research.evidence import collect_evidence, public_research_topic, render_report, synthesize

_RECEIPT_LIMIT = 30


async def _session(db, project_id, session_id):
    row = await db.get(Session, UUID(str(session_id)))
    if not row or str(row.project_id) != str(project_id):
        raise ValueError("The selected session does not belong to this project.")
    return row


async def get_receipt(project_id, session_id, report_id=None):
    async with database.async_session_maker() as db:
        row = await _session(db, project_id, session_id)
        reports = (row.metadata_ or {}).get("research_receipts") or []
        if report_id:
            return next((r for r in reports if r.get("report_id") == report_id), None)
        return reports[-1] if reports else None


async def research_command(message, project_id, session_id, llm, progress):
    from backend.research.dataset_receipts import dataset_command

    dataset_result = await dataset_command(message, project_id, session_id, progress)
    if dataset_result is not None:
        return dataset_result
    match = re.fullmatch(
        r"\s*(?:(?:please|can you|could you)\s+)?(?:research evidence|research proof|search papers|research papers)\s*:\s*(.*?)\s*",
        message, re.I | re.S)
    if not match:
        match = re.fullmatch(
            r"\s*(?:(?:please|can you|could you)\s+)?(?:find|search for|search)\s+(?:research\s+)?(?:papers|studies|literature)\s+(?:on|about|for)\s+(.+?)\s*[.!?]?\s*",
            message, re.I | re.S)
    show = re.fullmatch(r"\s*(?:show|view) (?:the )?(?:latest )?research (?:evidence|proof|receipt)[.! ]*", message, re.I)
    if match and re.search(r"\b(?:and|then)\s+(?:train|fit|run|deploy|build)\b", match[1], re.I):
        return None
    if not match and not show:
        return None
    if not project_id or not session_id:
        return "Choose a project and session before requesting research evidence."
    if show:
        try:
            report = await get_receipt(project_id, session_id)
        except ValueError:
            return "The selected session does not belong to this project."
        if not report:
            return "No research evidence receipt has been saved in this session."
        return render_report(report) + _receipt_link(project_id, session_id, report["report_id"])
    try:
        query = public_research_topic(match.group(1))
    except ValueError as exc:
        return str(exc)
    from backend.agents.ml_workflow import _lock
    lock = _lock(str(session_id))
    if lock.locked():
        return "Another operation is active in this session; no duplicate research started."
    async with lock:
        try:
            async with database.async_session_maker() as db:
                row = await _session(db, project_id, session_id)
                if len((row.metadata_ or {}).get("research_receipts") or []) >= _RECEIPT_LIMIT:
                    return "This session has 30 saved research receipts. Start a new session; existing receipts are preserved."
        except ValueError:
            return "The selected session does not belong to this project."
        if progress:
            await progress("Searching public literature and verifying exact source identifiers...")
        try:
            report = await collect_evidence(query)
            if progress and getattr(llm, "name", None) == "nvidia":
                await progress("Asking selected NVIDIA to propose evidence-cited experiments...")
            report = await synthesize(report, llm)
        except Exception:
            return "Research tools were unavailable; no source or experimental result is claimed."
        async with database.async_session_maker() as db:
            row = await _session(db, project_id, session_id)
            meta = dict(row.metadata_ or {})
            previous = list(meta.get("research_receipts") or [])
            if len(previous) >= _RECEIPT_LIMIT:
                return "Research receipt capacity reached. Existing receipts preserved; this result was not saved."
            meta["research_receipts"] = [*previous, report]
            row.metadata_ = meta
            await db.commit()
        return render_report(report) + _receipt_link(project_id, session_id, report["report_id"])


def _receipt_link(project_id, session_id, report_id):
    return (
        f"\n\n[Open verified source receipt (JSON)](/sessions/{UUID(str(session_id))}/research-evidence/{UUID(report_id)}?project_id={UUID(str(project_id))})"
        "\nNo training or model deployment was started."
    )
