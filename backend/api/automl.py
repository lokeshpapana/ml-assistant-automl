"""REST + WebSocket API for the Interactive AutoML Multi-Agent engine.

Endpoints
---------
* ``POST /automl/start``      start a campaign (or reuse form config;
  accepts optional ``project_id`` / ``session_id``, validated, no orphans)
* ``POST /automl/stop``       set the interrupt event
* ``GET  /automl/state``      full snapshot for the UI (includes run_context)
* ``GET  /workspace``         Phase B project workspace shell (old /ui untouched)
* ``GET  /automl/leaderboard``  MLflow runs + best model
* ``GET  /automl/dataset-preview``  live single-dataset preview
* ``POST /automl/upload``     stage a CSV for the data-fetcher agent
* ``GET  /automl/export-best-model``  download .pkl artifact
* ``GET  /automl/papers``     MCP-style research tool proxy
* ``WS   /ws/automl``         bidirectional real-time channel (events carry
  project_id / session_id / run_id for per-project association)
"""

from __future__ import annotations

import shutil
from threading import Lock
from pathlib import Path

from backend.config import settings
from backend.database import async_session_maker, get_async_session
from backend.orchestrator import get_orchestrator
from backend.project_context import extract_run_context, validate_run_context
from backend.project_planning import can_start_project
from backend.research import fetch_paper_content, search_papers
from backend.ws_bus import get_event_bus
from fastapi import (
    APIRouter,
    Depends,
    File,
    HTTPException,
    Query,
    Request,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, StrictBool
from sqlalchemy.ext.asyncio import AsyncSession

router = APIRouter(tags=["automl"])

OUTPUT_DIR = Path(settings.automl_output_dir)
UPLOAD_DIR = OUTPUT_DIR / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


# ------------------------------------------------------------------ REST


@router.post("/automl/start")
async def start_automl(
    body: dict | None = None, db: AsyncSession = Depends(get_async_session)
) -> dict:
    """Start a campaign. ``body`` is the run config (unchanged shape); optional
    top-level (or config-nested) ``project_id`` / ``session_id`` are validated
    against Track 1 rows first — invalid ids return 404/400 and start nothing.
    """
    ctx = extract_run_context(body)
    validated = await validate_run_context(ctx["project_id"], ctx["session_id"], db)
    config = {key: value for key, value in ctx["config"].items() if key not in ("project_id", "session_id")}
    if validated["project_id"]:
        config["project_id"] = validated["project_id"]
    if validated["session_id"]:
        config["session_id"] = validated["session_id"]
    if validated["project_id"]:
        from backend import runlog

        allowed, missing = can_start_project(
            runlog.get_memory(validated["project_id"]),
            config,
        )
        if not allowed:
            raise HTTPException(
                status_code=409,
                detail={"message": "Discuss and confirm the project brief before starting.", "missing": missing},
            )
    return get_orchestrator().start(config)


@router.post("/automl/stop")
async def stop_automl() -> dict:
    get_orchestrator().request_stop()
    return {"status": "stop_signal_sent", "state": get_orchestrator().state}


@router.post("/api/chat")
async def chat_with_interviewer(
    request: Request,
    body: dict,
    db: AsyncSession = Depends(get_async_session),
) -> dict:
    """Chat with the LLM workspace agent (REST fallback for the WebSocket)."""
    message = str(body.get("message") or "").strip()
    if not message:
        raise HTTPException(status_code=400, detail="Message is required")
    if len(message) > settings.llm_max_input_chars:
        raise HTTPException(
            status_code=413,
            detail=f"Message is too long. The limit is {settings.llm_max_input_chars} characters.",
        )

    project_id = body.get("project_id")
    session_id = body.get("session_id")

    if project_id or session_id:
        validated = await validate_run_context(project_id, session_id, db)
        project_id = validated["project_id"]
        session_id = validated["session_id"]
    await db.close()

    from backend.llm_usage import LLMRateLimitExceeded, llm_usage_guard

    identity = llm_usage_guard.key(
        request.client.host if request.client else None,
        str(session_id) if session_id else None,
        str(project_id) if project_id else None,
    )
    try:
        llm_usage_guard.check(identity)
    except LLMRateLimitExceeded as exc:
        raise HTTPException(
            status_code=429,
            detail="Chat request limit reached. Please wait before trying again.",
            headers={"Retry-After": str(exc.retry_after)},
        ) from exc

    text = await _website_agent_turn(message, project_id, session_id)
    return {"text": text, "agent": "assistant"}


@router.get("/llm/status")
async def llm_status(check_health: bool = Query(False)) -> dict:
    """Return provider/model health and in-process usage without credentials."""
    import asyncio

    from backend.agents.llm import GROQ_FREE_CHAT_MODELS, NVIDIA_FREE_CHAT_MODELS

    provider = _website_agent.llm if _website_agent is not None else _get_runtime_llm()
    # Status is configuration-only for hosted providers; no automatic API traffic.
    status = await asyncio.to_thread(provider.status, check_health=check_health and provider.name in {"local", "ollama"})
    statuses = {item.get("provider"): item for item in status.get("providers", [])}
    cloudflare_missing = [
        name for name, value in (
            ("CLOUDFLARE_ACCOUNT_ID", settings.cloudflare_account_id),
            ("CLOUDFLARE_API_TOKEN", settings.cloudflare_api_token),
            ("CLOUDFLARE_MODEL", settings.cloudflare_model),
        ) if not value
    ]
    groq_missing = [
        name for name, value in (
            ("GROQ_API_KEY", settings.groq_api_key),
        ) if not value
    ]
    nvidia_missing = [
        name for name, value in (
            ("NVIDIA_API_KEY", settings.nvidia_api_key),
            ("NVIDIA_MODEL (supported catalog ID)", settings.nvidia_model in NVIDIA_FREE_CHAT_MODELS),
        ) if not value
    ]
    ollama_missing = [
        name for name, value in (
            ("OLLAMA_BASE_URL", settings.ollama_base_url),
            ("OLLAMA_MODEL", settings.ollama_model),
        ) if not value
    ]
    provider_options = [
        {
            "provider": "cloudflare",
            "configured": not cloudflare_missing,
            "reachable": statuses.get("cloudflare", {}).get("reachable"),
            "model": settings.cloudflare_model or None,
            "missing": cloudflare_missing,
        },
        {
            "provider": "groq",
            "configured": not groq_missing,
            "reachable": statuses.get("groq", {}).get("reachable"),
            "model": status.get("model") if status.get("provider") == "groq" else settings.groq_model or None,
            "missing": groq_missing,
        },
        {
            "provider": "nvidia",
            "configured": not nvidia_missing,
            "reachable": statuses.get("nvidia", {}).get("reachable"),
            "model": settings.nvidia_model if settings.nvidia_model in NVIDIA_FREE_CHAT_MODELS else None,
            "missing": nvidia_missing,
        },
        {
            "provider": "ollama",
            "configured": not ollama_missing,
            "reachable": statuses.get("ollama", {}).get("reachable"),
            "model": settings.ollama_model or None,
            "missing": ollama_missing,
        },
        {"provider": "local", "configured": True, "model": None, "missing": []},
    ]
    safe_status = {
        key: value for key, value in status.items()
        if key not in {"api_key", "token", "account_id"}
    }
    safe_status["provider_options"] = provider_options
    safe_status["groq_models"] = list(GROQ_FREE_CHAT_MODELS)
    return safe_status


class LLMSelection(BaseModel):
    provider: str
    model: str = ""
    cloud_consent: StrictBool = False


@router.post("/llm/select")
async def select_llm(body: LLMSelection) -> dict:
    """Select a provider explicitly for the owner workspace, never send a probe."""
    global _runtime_llm_selection

    from backend.agents.llm import GROQ_FREE_CHAT_MODELS, NVIDIA_FREE_CHAT_MODELS, get_llm

    provider = body.provider.strip().lower()
    model = body.model.strip()
    allowed_models = {
        "groq": {item["id"] for item in GROQ_FREE_CHAT_MODELS},
        "cloudflare": {settings.cloudflare_model},
        "nvidia": {settings.nvidia_model} & set(NVIDIA_FREE_CHAT_MODELS),
        "ollama": {settings.ollama_model},
        "local": {""},
    }
    if provider not in allowed_models:
        raise HTTPException(status_code=400, detail="Choose a listed provider.")
    if provider == "nvidia" and not settings.nvidia_api_key:
        raise HTTPException(status_code=409, detail="Add NVIDIA_API_KEY to the server configuration and restart.")
    if provider == "nvidia" and settings.nvidia_model not in NVIDIA_FREE_CHAT_MODELS:
        raise HTTPException(status_code=409, detail="Configure NVIDIA_MODEL with a supported NVIDIA catalog ID and restart.")
    if provider == "cloudflare" and not all((settings.cloudflare_account_id, settings.cloudflare_api_token, settings.cloudflare_model)):
        raise HTTPException(status_code=409, detail="Configure CLOUDFLARE_ACCOUNT_ID, CLOUDFLARE_API_TOKEN and CLOUDFLARE_MODEL, then restart.")
    if provider == "groq" and not settings.groq_api_key:
        raise HTTPException(status_code=409, detail="Groq is not configured yet. Add GROQ_API_KEY to backend/.env, then restart the backend.")
    if model not in allowed_models[provider]:
        raise HTTPException(status_code=400, detail="Choose a listed or exactly configured model.")
    if provider in {"groq", "cloudflare", "nvidia"} and not body.cloud_consent:
        raise HTTPException(status_code=400, detail="Confirm cloud data sharing and free-quota-only usage before selecting.")
    selected_llm = get_llm(provider_override=provider, model_override=model, allow_fallback=False)
    if not selected_llm.available():
        raise HTTPException(status_code=409, detail="Provider is not configured.")
    with _runtime_llm_lock:
        _runtime_llm_selection = {"provider": provider, "model": model}
        if _website_agent is not None:
            _website_agent.llm = selected_llm
    return {
        "provider": provider,
        "model": model or None,
        "message": f"{provider} selected for this running workspace.",
        "persists_across_restart": False,
    }


_website_agent = None
_website_agent_lock = Lock()
_runtime_llm_lock = Lock()
_runtime_llm_selection: dict[str, str] | None = None


def _get_runtime_llm():
    """Build the configured LLM, honoring a model selected in the workspace UI."""
    from backend.agents.llm import get_llm

    with _runtime_llm_lock:
        selection = dict(_runtime_llm_selection) if _runtime_llm_selection else None
    if selection:
        return get_llm(
            provider_override=selection["provider"],
            model_override=selection["model"],
            allow_fallback=False,
        )
    return get_llm(provider_override="local")


def _get_website_agent():
    global _website_agent
    if _website_agent is not None:
        return _website_agent
    with _website_agent_lock:
        if _website_agent is None:
            from backend.agents.website_agent import WebsiteAgent

            _website_agent = WebsiteAgent(llm=_get_runtime_llm())
    return _website_agent


async def _website_agent_turn(
    message: str,
    project_id: str | None,
    session_id: str | None,
    on_progress=None,
    on_delta=None,
) -> str:
    """Persist one chat turn and route it through the shared LLM agent."""
    from backend import runlog

    runlog.save_chat(project_id, session_id, "user", _chat_history_text(message))
    response = await _get_website_agent().respond(
        message,
        project_id=project_id,
        session_id=session_id,
        on_progress=on_progress,
        on_delta=on_delta,
    )
    runlog.save_chat(project_id, session_id, "agent", response, agent="assistant")
    return response


def _chat_history_text(message: str) -> str:
    """Keep pasted table rows out of durable conversation history."""
    lines = [line.strip() for line in message.splitlines() if line.strip()]
    if len(lines) >= 4:
        separators = [max(line.count(","), line.count("\t"), line.count(";")) for line in lines]
        tabular_lines = sum(count >= 2 for count in separators)
        if tabular_lines >= max(3, int(len(lines) * 0.6)):
            return "[Pasted table data omitted from chat history; use dataset upload for analysis.]"
    return message


@router.get("/automl/state")
async def automl_state() -> dict:
    return get_orchestrator().snapshot()


@router.get("/automl/leaderboard")
async def automl_leaderboard() -> dict:
    return get_orchestrator().leaderboard()


@router.get("/automl/dataset-preview")
async def automl_dataset_preview(limit: int = Query(25, ge=1, le=100)):
    return get_orchestrator()._safe_preview(limit=limit)


@router.get("/automl/dataset-details")
async def automl_dataset_details(project_id: str | None = None):
    """Live dataset + per-column details computed from the real working table.

    Includes the preview, declared dtypes, real column statistics (nulls,
    uniques, min/mean/max or top values), and the dataset provenance the agent
    recorded for this project (source / path / imported_snapshot_of). Every
    number comes from the actual single-source table — nothing is estimated.
    """
    orch = get_orchestrator()
    try:
        preview = orch._safe_preview(limit=50)
        stats = orch.store.column_stats()
    except Exception as exc:  # noqa: BLE001
        return {
            "preview": {
                "rows": 0,
                "columns": [],
                "dtypes": {},
                "preview": [],
                "unavailable": str(exc),
            },
            "stats": {},
            "provenance": None,
        }
    provenance = None
    if project_id:
        try:
            from backend import runlog

            memory = runlog.get_memory(str(project_id))
            provenance = memory.get("dataset") or memory.get("provenance")
        except Exception:
            provenance = None
    target = orch.requirements.target_column
    if not target and project_id:
        try:
            from backend import runlog

            target = runlog.get_memory(str(project_id)).get("target")
        except Exception:
            pass
    return {
        "preview": preview,
        "stats": stats["columns"],
        "provenance": provenance,
        "target": target,
    }


@router.post("/automl/upload")
async def upload_dataset(file: UploadFile = File(...)) -> dict:
    from backend.filecheck import check_filename, check_size, dataset_info, read_tabular

    check_filename(file.filename)
    check_size(file.size, context=file.filename or "upload")
    suffix = Path(file.filename or "data.csv").suffix.lower() or ".csv"
    dest = UPLOAD_DIR / f"upload_{len(list(UPLOAD_DIR.glob('*'))) + 1}{suffix}"
    with open(dest, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
    try:
        check_size(dest.stat().st_size, context=file.filename or "upload")
        info = dataset_info(read_tabular(dest))
    except HTTPException:
        dest.unlink(missing_ok=True)
        raise
    orch = get_orchestrator()
    orch.upload_path = str(dest)
    # Also load into the central single-source-of-truth store so that chat
    # without a project/session can still see the dataset via
    # /automl/dataset-preview and _dataset_context(None).
    try:
        orch.store.load_path(dest)
    except Exception:  # noqa: BLE001 - store load is best-effort; upload still succeeds
        pass
    return {
        "status": "uploaded",
        "path": str(dest),
        "size_bytes": dest.stat().st_size,
        "rows": info["rows"],
        "columns": info["columns"],
    }


@router.get("/automl/export-best-model")
async def export_best_model():
    from fastapi.responses import FileResponse

    orch = get_orchestrator()
    if not orch.trainer or not orch.trainer.best:
        raise HTTPException(status_code=404, detail="No trained model available yet")
    path = orch.trainer.export_best_model()
    if not path:
        raise HTTPException(status_code=404, detail="No best model artifact found")
    return FileResponse(path, filename="best_model.pkl", media_type="application/octet-stream")


@router.get("/automl/papers")
async def papers_proxy(
    query: str = Query(..., description="Search query"),
    domain: str = Query("", description="Optional domain hint"),
    max_results: int = Query(5, ge=1, le=12),
) -> dict:
    """MCP-style research tool exposed over plain HTTP for local use."""
    results = search_papers(query, domain=domain, max_results=max_results)
    return {"query": query, "domain": domain, "results": results}


@router.get("/automl/papers/{paper_id:path}")
async def paper_content_proxy(paper_id: str) -> dict:
    """MCP-style fetch_paper_content exposed over HTTP."""
    return fetch_paper_content(paper_id)


@router.get("/ui")
async def automl_ui() -> HTMLResponse:
    content = (Path(__file__).parent.parent / "static" / "automl_ui.html").read_text(encoding="utf-8")
    return HTMLResponse(content)


@router.post("/automl/resume")
async def resume_automl(
    body: dict | None = None,
    db: AsyncSession = Depends(get_async_session),
) -> dict:
    """Continue a stopped run from its latest persisted checkpoint.

    ``project_id`` is validated first (404/400, nothing starts on failure); the
    orchestrator additionally refuses a run that belongs to another project.
    """
    payload = body or {}
    project_id = payload.get("project_id")
    if not project_id:
        return get_orchestrator().resume_from(
            run_id=payload.get("run_id"), session_id=payload.get("session_id")
        )
    from uuid import UUID as _UUID

    try:
        pid = str(_UUID(str(project_id)))
    except (ValueError, AttributeError, TypeError) as err:
        raise HTTPException(status_code=400, detail=f"Invalid project_id: {project_id!r}") from err
    validated = await validate_run_context(pid, None, db)
    result = get_orchestrator().resume_from(
        run_id=payload.get("run_id"),
        project_id=validated["project_id"],
        session_id=payload.get("session_id"),
    )
    if result.get("status") in ("not_found", "wrong_project"):
        raise HTTPException(
            status_code=404 if result["status"] == "not_found" else 400, detail=result.get("detail")
        )
    return result


@router.get("/workspace")
async def workspace_ui() -> HTMLResponse:
    """Phase B project workspace shell. The classic /ui above is untouched."""
    content = (Path(__file__).parent.parent / "static" / "workspace.html").read_text(encoding="utf-8")
    return HTMLResponse(content)


@router.get("/automl/features")
async def feature_state(run_id: str | None = None) -> dict:
    """Feature state: live working table + persisted per-run feature history.

    The live columns/ops describe the table in memory right now. The
    ``run_history`` block is read from the stored run record, so the Features
    page still shows a run's pipeline after the working table was replaced by a
    later run or after a refresh.
    """
    orch = get_orchestrator()
    live: dict = {}
    try:
        live = {
            "columns": orch.store.columns(),
            "dtypes": orch.store.dtypes(),
            "excluded": orch.excluded_features(),
            "added": orch.store.feature_log[-50:],
            "ops": orch.store.op_log[-50:],
            "target": orch.requirements.target_column,
        }
    except Exception as exc:
        live = {
            "columns": [],
            "dtypes": {},
            "excluded": [],
            "added": [],
            "ops": [],
            "target": orch.requirements.target_column,
            "unavailable": str(exc),
        }

    history: list[dict] = []
    try:
        from backend import runlog as _runlog

        rows = _runlog.list_runs(project_id=orch.project_id, limit=10) if orch.project_id else []
        if run_id:
            rows = [
                r
                for r in _runlog.list_runs(project_id=orch.project_id, limit=50)
                if r["run_id"] == run_id
            ] or rows
        history = [
            {
                "run_id": r["run_id"],
                "status": r["status"],
                "features": r.get("feature_history") or [],
                "research": r.get("research") or [],
                "n_features": len(r.get("feature_history") or []),
            }
            for r in rows
        ]
    except Exception:
        history = []
    return {**live, "run_history": history}


@router.post("/automl/features/disable")
async def feature_disable(body: dict) -> dict:
    orch = get_orchestrator()
    return {
        "note": orch.disable_feature(body.get("column", ""), body.get("project_id")),
        "excluded": orch.excluded_features(),
    }


@router.post("/automl/features/enable")
async def feature_enable(body: dict) -> dict:
    orch = get_orchestrator()
    return {
        "note": orch.enable_feature(body.get("column", ""), body.get("project_id")),
        "excluded": orch.excluded_features(),
    }


@router.post("/automl/features/remove")
async def feature_remove(body: dict) -> dict:
    orch = get_orchestrator()
    return {"note": orch.remove_feature(body.get("column", ""), body.get("project_id"))}


@router.post("/automl/features/undo")
async def feature_undo(body: dict | None = None) -> dict:
    orch = get_orchestrator()
    pid = (body or {}).get("project_id")
    return {"note": orch.undo_last_feature(pid)}


@router.post("/automl/target")
async def set_target(body: dict) -> dict:
    """Set the prediction target for the next run (validated against the table)."""
    orch = get_orchestrator()
    payload = body or {}
    col = payload.get("column") or payload.get("target_column")
    nested = payload.get("automl_target")
    if isinstance(nested, str):
        import json

        try:
            nested = json.loads(nested)
        except json.JSONDecodeError:
            nested = None
    if not col and isinstance(nested, dict):
        col = nested.get("target") or nested.get("column") or nested.get("target_column")
    col = col if isinstance(col, str) else ""
    try:
        cols = orch.store.columns()
    except Exception as exc:
        raise HTTPException(status_code=404, detail=f"No working dataset loaded: {exc}") from exc
    if col not in cols:
        raise HTTPException(status_code=400, detail=f"Column '{col}' not in working dataset.")
    orch.requirements.target_column = col
    pid = (body or {}).get("project_id") or orch.project_id
    if pid:
        from backend import runlog as _runlog

        _runlog.remember(pid, "target", col)
    return {"target": col}


# ------------------------------------------------------------------ WebSocket


@router.websocket("/ws/automl")
async def automl_websocket(ws: WebSocket) -> None:
    await ws.accept()
    orch = get_orchestrator()
    bus = get_event_bus()
    loop = _running_loop()
    # Optional per-project filter: ?project_id=<uuid> (or "none"). Without it the
    # connection keeps the classic whole-buffer behaviour.
    raw_project = ws.query_params.get("project_id")
    if raw_project is None:
        filter_project, all_projects = None, True
    else:
        filter_project = None if raw_project in ("none", "null", "") else raw_project
        all_projects = False
    client_id, queue = bus.subscribe(loop)

    try:
        # Initial state + replay so late-joining clients sync instantly.
        await ws.send_json({"type": "snapshot", "data": orch.snapshot()})
        for event in bus.replay(client_id, project_id=filter_project, all_projects=all_projects):
            await ws.send_json(event)

        async def pump() -> None:
            while True:
                event = await queue.get()
                if not all_projects and event.get("project_id") != filter_project:
                    continue  # live events of other projects never reach this client
                await ws.send_json(event)

        import asyncio

        tasks = [asyncio.create_task(pump())]
        try:
            while True:
                message = await ws.receive_json()
                event_type = message.get("event") or message.get("type")
                if event_type == "chat":
                    text = str(message.get("message") or message.get("content") or "").strip()
                    if not text:
                        await ws.send_json({"type": "ack", "status": "error", "detail": "Message is required"})
                        continue
                    if len(text) > settings.llm_max_input_chars:
                        await ws.send_json(
                            {
                                "type": "ack",
                                "status": "error",
                                "detail": f"Message is too long. The limit is {settings.llm_max_input_chars} characters.",
                            }
                        )
                        continue
                    project_id = message.get("project_id")
                    session_id = message.get("session_id")
                    if project_id or session_id:
                        try:
                            async with async_session_maker() as db:
                                validated = await validate_run_context(project_id, session_id, db)
                            project_id = validated["project_id"]
                            session_id = validated["session_id"]
                        except HTTPException as exc:
                            await ws.send_json(
                                {"type": "ack", "status": "error", "detail": exc.detail, "code": exc.status_code}
                            )
                            continue
                    if not all_projects and project_id != filter_project:
                        await ws.send_json({"type": "ack", "status": "error",
                                            "detail": "Project does not match this socket.", "code": 400})
                        continue
                    from backend.llm_usage import LLMRateLimitExceeded, llm_usage_guard

                    identity = llm_usage_guard.key(
                        ws.client.host if ws.client else None,
                        str(session_id) if session_id else None,
                        str(project_id) if project_id else None,
                    )
                    try:
                        llm_usage_guard.check(identity)
                    except LLMRateLimitExceeded as exc:
                        await ws.send_json(
                            {
                                "type": "ack",
                                "status": "error",
                                "detail": "Chat request limit reached. Please wait before trying again.",
                                "retry_after": exc.retry_after,
                            }
                        )
                        continue
                    async def send_progress(detail: str) -> None:
                        await ws.send_json(
                            {
                                "type": "chat_progress",
                                "text": detail,
                                "project_id": project_id,
                                "session_id": session_id,
                            }
                        )

                    async def send_delta(chunk: str) -> None:
                        await ws.send_json(
                            {
                                "type": "chat_delta",
                                "text": chunk,
                                "project_id": project_id,
                                "session_id": session_id,
                            }
                        )

                    await send_progress("Reviewing your request...")
                    reply = await _website_agent_turn(
                        text,
                        project_id,
                        session_id,
                        on_progress=send_progress,
                        on_delta=send_delta,
                    )
                    await ws.send_json(
                        {
                            "type": "chat_response",
                            "role": "agent",
                            "agent": "assistant",
                            "source": "workspace",
                            "text": reply,
                            "project_id": project_id,
                            "session_id": session_id,
                        }
                    )
                    continue
                if event_type == "start":
                    # Same project/session validation as REST. On failure send
                    # an error ack and start nothing (never kill the socket).
                    message = await _validate_ws_start(message, ws)
                    if message is None:
                        continue
                    if not all_projects and message.get("project_id") != filter_project:
                        await ws.send_json({"type": "ack", "status": "error",
                                            "detail": "Project does not match this socket.", "code": 400})
                        continue
                result = await asyncio.to_thread(orch.handle_message, message)
                if result:
                    await ws.send_json({"type": "ack", **result})
        except WebSocketDisconnect:
            pass
        finally:
            for task in tasks:
                task.cancel()
    finally:
        bus.unsubscribe(client_id)


def _running_loop():
    import asyncio

    try:
        return asyncio.get_running_loop()
    except RuntimeError:
        return None


async def _validate_ws_start(message: dict, ws: WebSocket) -> dict | None:
    """Validate a WS ``start`` message's project/session context.

    Returns the message with validated context attached, or ``None`` when
    validation failed (an error ``ack`` has been sent; the run was NOT started).
    """
    ctx = extract_run_context(message)
    try:
        async with async_session_maker() as db:
            validated = await validate_run_context(ctx["project_id"], ctx["session_id"], db)
    except HTTPException as exc:
        await ws.send_json(
            {"type": "ack", "status": "error", "detail": exc.detail, "code": exc.status_code}
        )
        return None
    message = dict(message)
    config = {key: value for key, value in ctx["config"].items() if key not in ("project_id", "session_id")}
    for key in ("project_id", "session_id"):
        message.pop(key, None)
        if validated[key]:
            message[key] = validated[key]
            config[key] = validated[key]
    message["config"] = config
    if validated["project_id"]:
        from backend import runlog

        allowed, missing = can_start_project(
            runlog.get_memory(validated["project_id"]),
            ctx["config"],
        )
        if not allowed:
            await ws.send_json(
                {
                    "type": "ack",
                    "status": "needs_project_discussion",
                    "detail": "Discuss and confirm the project brief before starting.",
                    "missing": missing,
                    "code": 409,
                }
            )
            return None
    return message
