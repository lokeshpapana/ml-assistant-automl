"""Deterministic readiness checks for project-scoped AutoML runs."""

from __future__ import annotations

from typing import Any

from backend.agents.common import Requirements, TargetSpec, parse_target_spec


def build_project_brief(
    requirements: Requirements,
    previous: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a reviewable brief and decide whether the project may start."""
    meta = requirements.meta or {}
    missing: list[str] = []
    if not requirements.goal.strip():
        missing.append("project goal")
    if not meta.get("metric_explicit"):
        missing.append("success metric (or approval to choose automatically)")
    if not meta.get("source_explicit"):
        missing.append("data source")
    elif requirements.dataset_source == "upload" and not requirements.dataset_path:
        missing.append("upload and stage a dataset")
    if not (
        requirements.target_column
        or meta.get("target_explicit")
        or meta.get("target_inferred")
    ):
        missing.append("prediction target (or approval to detect it)")
    if not meta.get("rows_explicit"):
        missing.append("data size / row limit")

    fields = {
        "goal": requirements.goal.strip(),
        "task_type": requirements.task_type,
        "dataset_source": requirements.dataset_source,
        "dataset_path": requirements.dataset_path,
        "dataset_query": requirements.dataset_query,
        "target_column": requirements.target_column,
        "target_selection": (
            "auto-detect"
            if meta.get("target_explicit") and not requirements.target_column
            else "inferred"
            if meta.get("target_inferred")
            else "user-selected"
            if requirements.target_column
            else None
        ),
        "metric": requirements.metric_expr or (
            f"{requirements.metric} "
            f"{'>=' if requirements.direction == 'maximize' else '<='} "
            f"{requirements.target_value}"
        ),
        "metric_name": requirements.metric,
        "target_value": requirements.target_value,
        "direction": requirements.direction,
        "max_rows": requirements.max_rows,
        "max_iterations": requirements.max_iterations,
        "feature_engineering_every_n": requirements.feature_engineering_every_n,
        "model_hint": meta.get("model_hint"),
    }

    previous = previous or {}
    previous_fields = previous.get("fields")
    revision = int(previous.get("revision") or 0)
    if fields != previous_fields:
        revision += 1

    approved = bool(requirements.confirm and not missing)
    return {
        "fields": fields,
        "missing": missing,
        "ready": not missing,
        "approved": approved,
        "revision": revision,
        "approved_revision": revision if approved else None,
        "status": "approved" if approved else "ready_for_review" if not missing else "discovery",
    }


def can_start_project(
    memory: dict[str, Any], config: dict[str, Any] | None = None
) -> tuple[bool, list[str]]:
    brief = memory.get("project_brief") or {}
    missing = list(
        brief.get("missing")
        or (
            [
                "project goal",
                "success metric (or approval to choose automatically)",
                "data source",
                "prediction target (or approval to detect it)",
                "data size / row limit",
            ]
            if not brief
            else []
        )
    )
    if brief.get("ready") and (
        not brief.get("approved") or brief.get("approved_revision") != brief.get("revision")
    ):
        missing.append("review and confirm the project brief in chat")
    fields = brief.get("fields") or {}
    config = config or {}
    aliases = {"metric_expr": "metric"}
    for key in (
        "goal",
        "metric",
        "metric_expr",
        "dataset_source",
        "dataset_path",
        "dataset_query",
        "target_column",
        "target_value",
        "direction",
        "task_type",
        "max_rows",
        "max_iterations",
        "feature_engineering_every_n",
        "model_hint",
    ):
        if key not in config:
            continue
        field = aliases.get(key, key)
        requested = config[key]
        approved = fields.get(field)
        if requested is None or requested == "":
            continue
        if key in ("metric", "metric_expr"):
            spec = parse_target_spec(str(requested))
            target_value = config.get("target_value", spec.value)
            direction = config.get("direction", spec.direction)
            try:
                target_matches = float(target_value) == float(fields.get("target_value", 0))
            except (TypeError, ValueError):
                target_matches = False
            if spec.metric != fields.get("metric_name") or not target_matches or direction != fields.get(
                "direction"
            ):
                missing.append("review changed run setting: metric")
            continue
        if isinstance(requested, str):
            requested = requested.strip()
        if isinstance(approved, str):
            approved = approved.strip()
        if key == "target_value":
            try:
                if float(requested) == float(approved):
                    continue
            except (TypeError, ValueError):
                pass
            missing.append(f"review changed run setting: {field}")
            continue
        if requested != approved:
            missing.append(f"review changed run setting: {field}")
    return bool(brief.get("ready") and not missing), missing


def project_brief_response(memory: dict[str, Any]) -> dict[str, Any]:
    brief = memory.get("project_brief") or {}
    if not brief:
        brief = {
            "fields": {},
            "missing": [
                "project goal",
                "success metric (or approval to choose automatically)",
                "data source",
                "prediction target (or approval to detect it)",
                "data size / row limit",
            ],
            "ready": False,
            "approved": False,
            "revision": 0,
            "approved_revision": None,
            "status": "discovery",
        }
    allowed, missing = can_start_project({**memory, "project_brief": brief})
    return {
        **brief,
        "can_start": allowed,
        "missing": list(dict.fromkeys(missing)),
    }


def restore_requirements(memory: dict[str, Any]) -> tuple[Requirements, str] | None:
    """Restore a project's in-progress interview after a project switch/restart."""
    state = memory.get("interview_state")
    if not isinstance(state, dict) or not isinstance(state.get("fields"), dict):
        return None
    fields = state["fields"]
    allowed = {
        "goal",
        "target_column",
        "task_type",
        "metric_expr",
        "metric",
        "target_value",
        "direction",
        "max_rows",
        "dataset_source",
        "dataset_path",
        "dataset_query",
        "confirm",
        "max_iterations",
        "feature_engineering_every_n",
    }
    values = {key: value for key, value in fields.items() if key in allowed}
    requirements = Requirements(**values)
    requirements.meta = dict(state.get("meta") or {})
    requirements.confirm = False
    return requirements, str(state.get("awaiting") or "goal")


def save_interview_state(
    project_id: str,
    requirements: Requirements,
    awaiting: str,
    previous_brief: dict[str, Any] | None,
) -> dict[str, Any]:
    from backend import runlog

    brief = build_project_brief(requirements, previous_brief)
    runlog.remember(project_id, "project_brief", brief)
    runlog.remember(
        project_id,
        "interview_state",
        {
            "fields": requirements.to_dict(),
            "meta": dict(requirements.meta or {}),
            "awaiting": awaiting,
        },
    )
    return brief


def update_agent_project_brief(project_id: str, updates: dict[str, Any]) -> dict[str, Any]:
    """Merge LLM-gathered fields into the deterministic project readiness brief.

    Updating a brief never approves it. A separate user confirmation is still
    required before ``can_start_project`` allows a run.
    """
    from backend import runlog
    from backend.config import settings

    memory = runlog.get_memory(project_id)
    previous = memory.get("project_brief") or {}
    fields = dict(previous.get("fields") or {})
    previous_missing = set(previous.get("missing") or [])
    had_previous = bool(previous)
    fields.update({key: value for key, value in updates.items() if key in {
        "goal", "task_type", "dataset_source", "dataset_path", "dataset_query",
        "target_column", "target_selection", "metric", "target_value", "direction",
        "max_rows", "max_iterations", "feature_engineering_every_n", "model_hint",
    }})

    metric_text = str(fields.get("metric") or "").strip()
    automatic_metric = metric_text.lower() in {"auto", "automatic", "best"}
    if automatic_metric or not metric_text:
        spec = parse_target_spec(None, default_metric=settings.automl_default_metric)
        metric_expr = ""
        if automatic_metric:
            fields["metric"] = ""
    else:
        spec = parse_target_spec(metric_text, default_metric=settings.automl_default_metric)
        if fields.get("target_value") is not None:
            op = "<=" if str(fields.get("direction") or spec.direction) == "minimize" else ">="
            spec = TargetSpec(
                metric=spec.metric,
                value=float(fields["target_value"]),
                direction=str(fields.get("direction") or spec.direction),
                op=op,
            )
            metric_expr = f"{spec.metric} {op} {spec.value:g}"
        else:
            metric_expr = metric_text

    raw_source = str(fields.get("dataset_source") or "").strip().lower()
    allowed_sources = {"synthetic", "upload", "local", "openml", "kaggle", "existing"}
    if raw_source and raw_source not in allowed_sources:
        raise ValueError(f"Unsupported dataset source '{raw_source}'. Choose one of {', '.join(sorted(allowed_sources))}.")

    target_column = fields.get("target_column")
    target_selection = str(fields.get("target_selection") or "").strip().lower()
    if target_selection in {"auto", "auto-detect", "detect"}:
        target_selection = "auto-detect"
        target_column = None
        fields["target_column"] = None
        fields["target_selection"] = target_selection
    elif target_selection == "inferred" and "target_selection" in updates:
        fields["target_selection"] = "inferred"
    elif target_column:
        fields["target_column"] = str(target_column).strip()
        fields["target_selection"] = "user-selected"
        target_selection = "user-selected"
    elif target_selection == "inferred":
        fields["target_selection"] = "inferred"

    requirements = Requirements(
        goal=str(fields.get("goal") or "").strip(),
        target_column=fields.get("target_column"),
        task_type=str(fields.get("task_type") or "auto"),
        metric_expr=metric_expr,
        metric=spec.metric,
        target_value=spec.value,
        direction=spec.direction,
        max_rows=int(fields.get("max_rows") or settings.automl_default_max_rows),
        dataset_source=raw_source,
        dataset_path=str(fields.get("dataset_path") or ""),
        dataset_query=str(fields.get("dataset_query") or ""),
        max_iterations=int(fields.get("max_iterations") or settings.automl_max_iterations),
        feature_engineering_every_n=int(
            fields.get("feature_engineering_every_n") or settings.automl_feature_engineering_every_n
        ),
    )
    metric_explicit = (
        bool(updates.get("metric") or automatic_metric)
        if "metric" in updates
        else had_previous and "success metric (or approval to choose automatically)" not in previous_missing
    )
    source_explicit = (
        bool(updates.get("dataset_source"))
        if "dataset_source" in updates
        else had_previous and "data source" not in previous_missing
    )
    if "target_column" in updates or "target_selection" in updates:
        target_explicit = target_selection == "auto-detect" or bool(
            requirements.target_column and target_selection != "inferred"
        )
    else:
        target_explicit = (
            had_previous
            and "prediction target (or approval to detect it)" not in previous_missing
            and target_selection != "inferred"
        )
    rows_explicit = (
        updates.get("max_rows") is not None
        if "max_rows" in updates
        else had_previous and "data size / row limit" not in previous_missing
    )
    requirements.meta = {
        "metric_explicit": metric_explicit,
        "source_explicit": source_explicit,
        "target_explicit": target_explicit,
        "target_inferred": target_selection == "inferred",
        "rows_explicit": rows_explicit,
    }
    if fields.get("model_hint"):
        requirements.meta["model_hint"] = fields["model_hint"]

    brief = build_project_brief(requirements, previous)
    runlog.remember(project_id, "project_brief", brief)
    runlog.remember(
        project_id,
        "interview_state",
        {
            "fields": requirements.to_dict(),
            "meta": dict(requirements.meta),
            "awaiting": "confirm" if brief["ready"] else "goal",
        },
    )
    if requirements.goal:
        runlog.remember(project_id, "goal", requirements.goal)
    if requirements.target_column:
        runlog.remember(project_id, "target", requirements.target_column)
    updated_memory = runlog.get_memory(project_id)
    return project_brief_response(updated_memory)
