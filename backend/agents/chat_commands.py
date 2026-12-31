"""Fast, model-free workspace chat for explicit read-only commands.

Answers are rendered directly from saved records. No LLM, raw dataset rows,
external searches, project changes, or global orchestrator state are involved.
"""
from __future__ import annotations

import math
import re
from uuid import UUID

from sqlalchemy import select

from backend.database.models import Dataset, Experiment, Model, Project, Run, Session

_LIMIT = 12


def _command(message: str) -> str | None:
    text = " ".join(message.strip().lower().split()).rstrip("?!., ")
    text = re.sub(r"^(?:(?:please|can you|could you|would you)\s+)+", "", text)
    if re.fullmatch(r"(?:hi|hey|hello|good morning|good evening)(?: automl)?", text):
        return "hello"
    if re.fullmatch(r"(?:help|what can you do|show commands|what can i do here)", text):
        return "help"
    if re.fullmatch(r"(?:how (?:do|can) i (?:attach|upload) (?:a |my |the )?(?:file|csv|dataset)|how to (?:attach|upload) (?:a |my |the )?(?:file|csv|dataset))", text):
        return "upload"
    prefix = r"(?:(?:show(?: me)?|give me|list|view|display|check|inspect|what are|what is)\s+)?"
    scope = r"(?:(?:the|my|our|this project's|project|saved|uploaded|attached|current|available)\s+)*"
    for kind, noun in (("datasets", r"datasets|data files|csv files"), ("runs", r"runs|training runs"),
                       ("experiments", r"experiments"), ("models", r"models|trained models"),
                       ("sessions", r"sessions|chat sessions")):
        if re.fullmatch(prefix + scope + "(?:" + noun + ")", text):
            return kind
    if re.fullmatch(prefix + r"(?:(?:the|my|latest|last|saved|current|run|model|held.out|test|evaluation)\s+)*(?:metrics|results|scores)", text):
        return "metrics"
    if re.fullmatch(prefix + r"(?:(?:the|my|current|latest|last|training|run)\s+)*(?:run status|training status|run progress|training progress|status of (?:my|the) run)", text):
        return "status"
    if re.fullmatch(prefix + r"(?:(?:the|my|current|attached|uploaded|saved)\s+)*(?:dataset summary|data summary|dataset profile|dataset details|dataset schema|dataset statistics|dataset stats|data quality)", text):
        return "profile"
    return None


def _label(value):
    return str(value or "not recorded").replace("_", " ")


def _metric_lines(values):
    if not isinstance(values, dict):
        return []
    return [f"{name}: {value:.6g}" for name, value in values.items()
            if isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value)][:12]


def _row_count(row):
    return f"{row.rows:,} rows" if row.rows is not None else "row count not recorded"


def _col_count(row):
    return f"{row.columns:,} columns" if row.columns is not None else "column count not recorded"


async def _latest_run(db, pid, sid):
    return await db.scalar(select(Run).where(Run.project_id == pid, Run.session_id == sid)
                           .order_by(Run.created_at.desc(), Run.id.desc()).limit(1))


async def answer_command(message, project_id, session_id):
    kind = _command(message)
    if kind is None:
        return None
    if kind in {"hello", "help", "upload"}:
        if kind == "upload":
            return "Click **Attach dataset**, select the file and wait for the upload to finish. Then ask me to inspect it or train it against a named target."
        intro = "Hi. Tell me the task and I'll work on it." if kind == "hello" else "Here are tasks I can actually start from this chat."
        return intro + "\n\n- List datasets or show dataset profile\n- Find datasets for: <public topic>\n- Research evidence: <public topic>\n- Train my uploaded dataset to predict <column> using <metric>\n- Show saved run metrics or run status\n- Run the synthetic classification demo"
    try:
        pid, sid = UUID(str(project_id)), UUID(str(session_id))
    except (ValueError, TypeError):
        return "Choose a project and chat session first."
    from backend.database import async_session_maker
    async with async_session_maker() as db:
        session = await db.get(Session, sid)
        if not session or session.project_id != pid or not await db.get(Project, pid):
            return "The selected chat session is not available in this project."
        if kind in {"datasets", "profile"}:
            query = select(Dataset).where(Dataset.project_id == pid)
            rows = (await db.scalars(query.order_by(Dataset.created_at.desc(), Dataset.id).limit(_LIMIT + 1))).all()
            if not rows:
                return "No datasets are registered in this project. Attach a file or ask me to find public datasets. No data was downloaded."
            if kind == "profile":
                session_rows = [row for row in rows if row.session_id == sid]
                if len(session_rows) == 1 and len(rows) <= _LIMIT:
                    rows = session_rows
                if len(rows) != 1:
                    return "More than one dataset is registered. Open Data to inspect the exact dataset:\n" + "\n".join(
                        f"- {row.name} · {_row_count(row)} · {_col_count(row)}" for row in rows[:_LIMIT])
                row = rows[0]
                profile = row.profile if isinstance(row.profile, dict) else {}
                source = profile.get("source")
                lines = [f"**{row.name}** · {_label(row.status)}",
                         f"- {_row_count(row)}; {_col_count(row)}",
                         f"- Saved file size: {row.file_size_bytes:,} bytes"]
                ci = row.column_info if isinstance(row.column_info, dict) else {}
                cols = ci.get("columns")
                if isinstance(cols, list):
                    names = [c for c in cols if isinstance(c, str)]
                    if names:
                        lines.append("- Saved columns: " + ", ".join(names[:30]))
                elif ci and all(isinstance(k, str) and isinstance(v, str) for k, v in ci.items()):
                    lines.append("- Saved column types: " + ", ".join(f"{k} ({v})" for k, v in list(ci.items())[:30]))
                if isinstance(source, dict):
                    if isinstance(source.get("license"), str):
                        lines.append("- Reported license: " + source["license"][:200])
                audit = profile.get("acquisition")
                if isinstance(audit, dict) and audit.get("sample_only") is True:
                    lines.append("- Public discovery sample only; not representative or eligible for training.")
                    if isinstance(audit.get("null_cells"), int):
                        lines.append(f"- Recorded sample validation: {audit['null_cells']} null cells; "
                                     f"{audit.get('exact_duplicate_rows', 'unknown')} exact duplicate rows.")
                    if isinstance(audit.get("sha256"), str):
                        lines.append("- Saved sample SHA-256: `" + audit["sha256"] + "`.")
                lines.append("These are recorded metadata; no new quality checks, data downloads, or training have been performed.")
                return "\n".join(lines)
            lines = ["**Datasets in this project**"]
            lines += [f"- {row.name} · {_row_count(row)} · {_col_count(row)} · {_label(row.status)}" for row in rows[:_LIMIT]]
        elif kind in {"runs", "experiments", "models", "sessions"}:
            if kind == "runs":
                rows = (await db.scalars(select(Run).where(Run.project_id == pid)
                                         .order_by(Run.created_at.desc(), Run.id).limit(_LIMIT + 1))).all()
                lines = ["**Runs in this project**"] + [
                    f"- [Open run](#/projects/{pid}/runs/{row.id}) · {_label(row.status)} · {_label(row.stage)}"
                    for row in rows[:_LIMIT]]
            elif kind == "experiments":
                rows = (await db.scalars(select(Experiment).where(Experiment.project_id == pid)
                                         .order_by(Experiment.created_at.desc(), Experiment.id).limit(_LIMIT + 1))).all()
                lines = ["**Experiments in this project**"] + [f"- {row.name} · {_label(row.status)}" for row in rows[:_LIMIT]]
            elif kind == "models":
                rows = (await db.scalars(select(Model).join(Experiment, Model.experiment_id == Experiment.id)
                                         .where(Experiment.project_id == pid)
                                         .order_by(Model.created_at.desc(), Model.id).limit(_LIMIT + 1))).all()
                lines = ["**Saved models in this project**"] + [
                    f"- {row.name} · {_label(row.model_type)} · {'artifact path recorded' if row.model_path else 'no recorded artifact'}"
                    for row in rows[:_LIMIT]]
            else:
                rows = (await db.scalars(select(Session).where(Session.project_id == pid)
                                         .order_by(Session.created_at.desc(), Session.id).limit(_LIMIT + 1))).all()
                lines = ["**Chat sessions in this project**"] + [f"- {row.name}" for row in rows[:_LIMIT]]
            if not rows:
                return f"No {kind} are recorded in this project."
        elif kind in {"status", "metrics"}:
            run = await _latest_run(db, pid, sid)
            if not run:
                return "No run is recorded in this chat session. Use **List runs** to see the other sessions in this project."
            lines = [f"**Latest saved run** · {_label(run.status)} · {_label(run.stage)}",
                     f"[Open run](#/projects/{pid}/runs/{run.id}) · [Compare trials](#/projects/{pid}/compare/{run.id})"]
            if kind == "status":
                if isinstance(run.progress, (int, float)) and math.isfinite(run.progress):
                    lines.append(f"Recorded progress: {run.progress:.6g}%." if 0 <= run.progress <= 100 else "Recorded progress is outside the expected range.")
                return "\n".join(lines)
            eid = (run.config or {}).get("experiment_id")
            try:
                exp = await db.get(Experiment, UUID(str(eid)))
            except (ValueError, TypeError):
                exp = None
            if exp and exp.project_id == pid and exp.session_id == sid:
                final = (exp.metrics or {}).get("final") or {}
                metrics = _metric_lines(final.get("metrics"))
                if metrics and exp.status.value == "completed":
                    return "\n".join(lines + ["Recorded held-out metrics · " + _label(final.get("model"))] + ["- " + x for x in metrics])
            best = run.best or {}
            recorded = _metric_lines(best.get("metrics"))
            if recorded:
                return "\n".join(lines + ["Saved run metrics (evaluation split not independently established):"] + ["- " + x for x in recorded])
            return "\n".join(lines + ["No verified held-out metrics are recorded for this run."])
        else:
            return None
        if len(rows) > _LIMIT:
            lines.append(f"Showing the first {_LIMIT} saved records; open the relevant workspace page for the rest.")
        return "\n".join(lines)
