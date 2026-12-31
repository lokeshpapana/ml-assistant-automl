"""Operational run records for research experiments, including legacy reconciliation."""

from uuid import UUID

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from backend.database.models import Dataset, Experiment, ExperimentStatus, Model, Run, RunEvent
from ml.dataset_acquisition.disclosures import dataset_disclosure


def workflow_run_id(experiment_id) -> str:
    return "run-" + UUID(str(experiment_id)).hex[:12]


def _event(db, run, event_type, message):
    db.add(RunEvent(run_id=run.id, event_type=event_type, message=message,
                    status=run.status, stage=run.stage, progress=run.progress))


async def sync_workflow_run(db, exp, dataset, *, reconciled=False):
    """Mirror only persisted experiment evidence. Caller owns the transaction."""
    rid = workflow_run_id(exp.id)
    run = await db.get(Run, rid)
    if run and (run.config or {}).get("experiment_id") != str(exp.id):
        raise ValueError("Workflow run identifier collision.")
    created = run is None
    if created:
        run = Run(id=rid, project_id=exp.project_id, session_id=exp.session_id,
                  created_at=exp.created_at)
        db.add(run)
    config = exp.config or {}
    metrics = exp.metrics or {}
    final = metrics.get("final") or {}
    status = {ExperimentStatus.COMPLETED: "done", ExperimentStatus.FAILED: "failed",
              ExperimentStatus.CANCELLED: "cancelled", ExperimentStatus.RUNNING: "running"}.get(exp.status, "pending")
    run.status = status
    run.stage = {"done": "COMPLETED", "failed": "FAILED", "cancelled": "CANCELLED",
                 "running": "TRAINING"}.get(status, "STARTING")
    run.progress = 100.0 if status == "done" else 0.0
    run.started_at = exp.started_at or exp.created_at
    run.completed_at = exp.completed_at
    run.error = exp.error_message
    run.config = {**config, "experiment_id": str(exp.id), "source": "research_workflow"}
    source = (dataset.profile or {}).get("source")
    source_details = dataset_disclosure({"name": dataset.name, **(source if isinstance(source, dict) else {})})
    source = source.get("source", "project") if isinstance(source, dict) else (source or "project")
    run.dataset = {"name": dataset.name, "rows": dataset.rows,
                   "columns": (dataset.column_info or {}).get("columns", []),
                   "target_column": config.get("target_column"), "task_type": config.get("task_type"),
                   "source": source,
                   **{k: source_details[k] for k in ("url", "license", "limitations", "license_url")
                      if source_details.get(k)}}
    metric = config.get("metric")
    artifact = config.get("artifact")
    model_id = None
    if final.get("model"):
        model_id = await db.scalar(select(Model.id).where(
            Model.experiment_id == exp.id, Model.name == final["model"]))
    run.best = ({"model": final.get("model"), "model_id": str(model_id) if model_id else None,
                 "metrics": final.get("metrics") or {},
                 "target_metric": (final.get("metrics") or {}).get(metric),
                 "target_met": metrics.get("target_met"), "model_path": artifact,
                 "training_time_seconds": final.get("seconds"),
                 "hyperparameters": {}, "trials": metrics.get("trials") or [],
                 "baseline_metrics": final.get("baseline_metrics") or {},
                 "evaluation_receipt": final.get("evaluation_receipt"),
                 "n_features": len((config.get("experiment") or {}).get("features") or [])}
                if final else None)
    run.research = list((dataset.profile or {}).get("papers") or [])
    if created:
        await db.flush()
        _event(db, run, "reconciled" if reconciled else "started",
               "Reconciled from the stored experiment." if reconciled else "Research experiment started.")
    return run


async def reconcile_workflow_runs(db, project_id=None):
    """Idempotently add missing run rows for older research experiments."""
    query = select(Experiment).where(Experiment.status.in_(
        [ExperimentStatus.COMPLETED, ExperimentStatus.FAILED, ExperimentStatus.CANCELLED]))
    if project_id is not None:
        query = query.where(Experiment.project_id == project_id)
    count = 0
    for exp in (await db.execute(query)).scalars():
        config = exp.config or {}
        if not isinstance(config.get("plan"), dict) or not isinstance(config.get("experiment"), dict):
            continue
        if await db.get(Run, workflow_run_id(exp.id)):
            continue
        dataset = await db.get(Dataset, exp.dataset_id)
        if dataset:
            try:
                async with db.begin_nested():
                    await sync_workflow_run(db, exp, dataset, reconciled=True)
            except IntegrityError:
                # Concurrent first loads of Overview and Experiments may race.
                existing = await db.get(Run, workflow_run_id(exp.id))
                if not existing or (existing.config or {}).get("experiment_id") != str(exp.id):
                    raise
                continue
            count += 1
    if count:
        await db.commit()
    return count
