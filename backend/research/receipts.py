"""Session-scoped receipts for explicit public research, no training."""
from __future__ import annotations

import re
from uuid import UUID

from backend.database import async_session_maker
from backend.database.models import Session
from backend.research.evidence import collect_evidence, render_report, synthesize

_RECEIPT_LIMIT = 30


async def _session(db, project_id, session_id):
    row = await db.get(Session, UUID(str(session_id)))
    if not row or str(row.project_id) != str(project_id):
        raise ValueError("The selected session does not belong to this project.")
    return row


async def get_receipt(project_id, session_id, report_id=None):
    async with async_session_maker() as db:
        row = await _session(db, project_id, session_id)
        reports = (row.metadata_ or {}).get("research_receipts") or []
        if report_id:
            return next((r for r in reports if r.get("report_id") == report_id), None)
        return reports[-1] if reports else None


async def research_command(message, project_id, session_id, llm, progress):
    match = re.fullmatch(r"\s*(?:please\s+)?(?:research evidence|research proof)\s*:\s*(.*?)\s*", message, re.I | re.S)
    show = re.fullmatch(r"\s*(?:show|view) (?:the )?(?:latest )?research (?:evidence|proof|receipt)[.! ]*", message, re.I)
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
    query = " ".join(match.group(1).split())
    if not 3 <= len(query) <= 250:
        return "Enter a public research topic of 3 to 250 characters after Research evidence:."
    # No secret-like content in external search terms. Public research command
    # never sends dataset files, stored chat, project context or provider keys.
    if re.search(r"(?i)(?:nvapi-|gsk_|sk-|ghp_|github_pat_|Bearer\s+|api[_ -]?key\s*[:=]|password\s*[:=])", query):
        return "Research evidence accepts public topic terms only; remove the credential-like text."
    from backend.agents.ml_workflow import _lock
    lock = _lock(str(session_id))
    if lock.locked():
        return "Another operation is active in this session; no duplicate research started."
    async with lock:
        try:
            async with async_session_maker() as db:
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
        async with async_session_maker() as db:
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
