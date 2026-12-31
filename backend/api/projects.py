import re
from uuid import UUID

from backend import runlog
from backend.agents.project_evaluator import evaluate_and_persist_project
from backend.api.schemas import (
    PaginatedResponse,
    ProjectBriefApproval,
    ProjectBriefUpdate,
    ProjectCreate,
    ProjectResponse,
    ProjectUpdate,
)
from backend.database import get_async_session
from backend.database.models import (
    Dataset,
    Experiment,
    Model,
    Project,
    ProjectImport,
    ProjectStatus,
    Session,
)
from backend.project_export import create_project_archive
from backend.project_planning import project_brief_response, update_agent_project_brief
from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi.responses import FileResponse
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession
from starlette.background import BackgroundTask

router = APIRouter(prefix="/projects", tags=["projects"])


@router.post("", response_model=ProjectResponse, status_code=status.HTTP_201_CREATED)
async def create_project(
    project_in: ProjectCreate,
    session: AsyncSession = Depends(get_async_session),
) -> ProjectResponse:
    project = Project(**project_in.model_dump())
    session.add(project)
    await session.commit()
    await session.refresh(project)
    return project


@router.get("", response_model=PaginatedResponse)
async def list_projects(
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    status: ProjectStatus | None = None,
    session: AsyncSession = Depends(get_async_session),
) -> PaginatedResponse:
    query = select(Project)
    if status:
        query = query.where(Project.status == status)

    count_query = select(func.count()).select_from(query.subquery())
    total = await session.scalar(count_query)

    query = (
        query.order_by(Project.created_at.desc()).offset((page - 1) * page_size).limit(page_size)
    )
    result = await session.execute(query)
    projects = result.scalars().all()

    return PaginatedResponse(
        items=[ProjectResponse.model_validate(p) for p in projects],
        total=total,
        page=page,
        page_size=page_size,
        total_pages=(total + page_size - 1) // page_size,
    )


@router.get("/{project_id}", response_model=ProjectResponse)
async def get_project(
    project_id: UUID,
    session: AsyncSession = Depends(get_async_session),
) -> ProjectResponse:
    project = await session.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    return project


@router.patch("/{project_id}", response_model=ProjectResponse)
async def update_project(
    project_id: UUID,
    project_in: ProjectUpdate,
    session: AsyncSession = Depends(get_async_session),
) -> ProjectResponse:
    project = await session.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    update_data = project_in.model_dump(exclude_unset=True)
    for field, value in update_data.items():
        setattr(project, field, value)

    await session.commit()
    await session.refresh(project)
    return project


@router.delete("/{project_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_project(
    project_id: UUID,
    session: AsyncSession = Depends(get_async_session),
) -> None:
    project = await session.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    project.status = ProjectStatus.DELETED
    await session.commit()


@router.get("/{project_id}/context")
async def project_context(
    project_id: UUID,
    session: AsyncSession = Depends(get_async_session),
) -> dict:
    """Compact PROJECT_CONTEXT.json: structured memory + latest run pointer.

    This (plus the current task and the user's message) is the entire context
    budget — history, logs, and full project data are never resent wholesale.
    """
    project = await session.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    memory = runlog.get_memory(str(project_id))
    from backend.database.models import Run
    from backend.workflow_runs import reconcile_workflow_runs

    await reconcile_workflow_runs(session, project_id)
    records = await session.scalars(select(Run).where(Run.project_id == project_id)
                                    .order_by(Run.created_at.desc()).limit(10))
    latest = [runlog._run_to_dict(row) for row in records]
    latest_run = latest[0] if latest else None
    completed = next((r for r in latest if r["status"] == "done" and r.get("best")), {})
    dataset = completed.get("dataset") or memory.get("dataset") or {}
    return {
        "project_id": str(project_id),
        "goal": memory.get("goal") or project.description or project.name,
        "task": dataset.get("task_type") or memory.get("task_type"),
        "dataset": dataset,
        "target": dataset.get("target_column") or memory.get("target"),
        "constraints": memory.get("constraints"),
        "decisions": (memory.get("decisions") or [])[-10:],
        "experiments": [
            {
                "run_id": r["run_id"],
                "status": r["status"],
                "best_model": (r.get("best") or {}).get("model"),
            }
            for r in latest
        ],
        "best_model": completed.get("best") or memory.get("best"),
        "research": (completed.get("research") or memory.get("research") or [])[-10:],
        "warnings": memory.get("warnings") or [],
        "pending_config": memory.get("pending_config"),
        "current_run": (
            {k: latest_run.get(k) for k in ("run_id", "status", "stage", "progress")}
            if latest_run
            else None
        ),
        "pending_features": memory.get("pending_features"),
        "excluded_features": memory.get("excluded_features"),
        "pending_model": memory.get("pending_model"),
        "project_brief": project_brief_response(memory),
        "project_evaluation": memory.get("project_evaluation"),
    }


@router.get("/{project_id}/brief")
async def project_brief(
    project_id: UUID,
    session: AsyncSession = Depends(get_async_session),
) -> dict:
    if not await session.get(Project, project_id):
        raise HTTPException(status_code=404, detail="Project not found")
    return project_brief_response(runlog.get_memory(str(project_id)))


@router.put("/{project_id}/brief")
async def update_project_brief(
    project_id: UUID,
    body: ProjectBriefUpdate,
    session: AsyncSession = Depends(get_async_session),
) -> dict:
    """Save fields gathered by the workspace agent without approving them."""
    if not await session.get(Project, project_id):
        raise HTTPException(status_code=404, detail="Project not found")
    try:
        return update_agent_project_brief(
            str(project_id), body.model_dump(exclude_unset=True)
        )
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/{project_id}/brief/approve")
async def approve_project_brief(
    project_id: UUID,
    body: ProjectBriefApproval,
    session: AsyncSession = Depends(get_async_session),
) -> dict:
    """Approve the exact ready project brief revision the user reviewed."""
    if not await session.get(Project, project_id):
        raise HTTPException(status_code=404, detail="Project not found")
    memory = runlog.get_memory(str(project_id))
    brief = memory.get("project_brief") or {}
    if not brief.get("ready"):
        raise HTTPException(
            status_code=409,
            detail={"message": "The project brief is incomplete.", "missing": brief.get("missing") or []},
        )
    if int(brief.get("revision") or 0) != body.revision:
        raise HTTPException(
            status_code=409,
            detail={"message": "The project brief changed. Review the latest revision before approving it."},
        )
    approved = dict(brief)
    approved.update(
        {
            "approved": True,
            "approved_revision": body.revision,
            "status": "approved",
        }
    )
    runlog.remember(str(project_id), "project_brief", approved)
    return project_brief_response(runlog.get_memory(str(project_id)))


@router.get("/{project_id}/evaluation")
async def project_evaluation(
    project_id: UUID,
    session: AsyncSession = Depends(get_async_session),
) -> dict:
    if not await session.get(Project, project_id):
        raise HTTPException(status_code=404, detail="Project not found")
    return runlog.get_memory(str(project_id)).get("project_evaluation") or {
        "status": "not_evaluated",
        "summary": "No project evaluation has been recorded yet.",
        "findings": [],
        "suggestions": [],
        "questions": [],
    }


@router.post("/{project_id}/evaluate")
async def evaluate_project_endpoint(
    project_id: UUID,
    session: AsyncSession = Depends(get_async_session),
) -> dict:
    if not await session.get(Project, project_id):
        raise HTTPException(status_code=404, detail="Project not found")
    try:
        return evaluate_and_persist_project(str(project_id))
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.get("/{project_id}/export.zip")
async def export_project(
    project_id: UUID,
    session: AsyncSession = Depends(get_async_session),
) -> FileResponse:
    """Download a project archive with its records, data, and available artifacts."""
    project = await session.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    sessions = (await session.execute(select(Session).where(Session.project_id == project_id))).scalars().all()
    datasets = (await session.execute(select(Dataset).where(Dataset.project_id == project_id))).scalars().all()
    experiments = (
        await session.execute(select(Experiment).where(Experiment.project_id == project_id))
    ).scalars().all()
    experiment_ids = [experiment.id for experiment in experiments]
    models = (
        (await session.execute(select(Model).where(Model.experiment_id.in_(experiment_ids)))).scalars().all()
        if experiment_ids
        else []
    )
    imports = (
        await session.execute(
            select(ProjectImport).where(ProjectImport.target_project_id == project_id)
        )
    ).scalars().all()

    def as_record(row, excluded: set[str] | None = None) -> dict:
        excluded = excluded or set()
        data = {}
        for column in row.__table__.columns:
            if column.name not in excluded:
                value = getattr(row, column.key)
                data[column.name] = value.isoformat() if hasattr(value, "isoformat") else value
        return data

    model_by_experiment: dict[UUID, list[dict]] = {}
    for model in models:
        model_by_experiment.setdefault(model.experiment_id, []).append(as_record(model))
    experiment_records = []
    for experiment in experiments:
        record = as_record(experiment)
        record["models"] = model_by_experiment.get(experiment.id, [])
        experiment_records.append(record)

    memory = runlog.get_memory(str(project_id))
    runs = []
    offset = 0
    while True:
        page = runlog.list_runs(project_id=str(project_id), limit=500, offset=offset)
        runs.extend(page)
        if len(page) < 500:
            break
        offset += len(page)
    for run in runs:
        events = []
        offset = 0
        while True:
            page = runlog.list_events(run["run_id"], limit=1000, offset=offset)
            events.extend(page)
            if len(page) < 1000:
                break
            offset += len(page)
        run["events"] = events
    chats = []
    offset = 0
    while True:
        page = runlog.list_chat(project_id=str(project_id), limit=500, offset=offset)
        chats.extend(page)
        if len(page) < 500:
            break
        offset += len(page)
    archive_path = create_project_archive(
        str(project_id),
        as_record(project),
        [as_record(item) for item in sessions],
        [as_record(item) for item in datasets],
        experiment_records,
        [as_record(item) for item in imports],
        memory,
        runs,
        chats,
    )
    safe_name = re.sub(r"[^A-Za-z0-9._-]+", "-", project.name).strip("-") or "project"
    return FileResponse(
        archive_path,
        media_type="application/zip",
        filename=f"{safe_name}-export.zip",
        background=BackgroundTask(archive_path.unlink, missing_ok=True),
    )
