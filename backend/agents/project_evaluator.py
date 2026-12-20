"""Evidence-based project evaluation with durable per-project reports."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from backend.agents.common import met_target, parse_target_spec
from backend.project_planning import project_brief_response


class ProjectEvaluatorAgent:
    """Assess project readiness and the latest run without changing user data."""

    def evaluate(
        self,
        memory: dict[str, Any],
        runs: list[dict[str, Any]],
        events: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        brief = project_brief_response(memory)
        report: dict[str, Any] = {
            "evaluated_at": datetime.now(UTC).isoformat(),
            "status": "needs_input",
            "summary": "",
            "run_id": None,
            "findings": [],
            "suggestions": [],
            "questions": [],
            "autonomy_note": (
                "The evaluator does not edit datasets or start/resume training. "
                "Those actions require your explicit instruction."
            ),
        }

        if not brief["ready"]:
            missing = brief.get("missing") or ["project brief"]
            report["summary"] = "The project brief is incomplete, so the project is not ready to run."
            report["findings"].append(
                {
                    "severity": "action_needed",
                    "title": "Project details are missing",
                    "detail": ", ".join(missing),
                }
            )
            report["suggestions"].append("Continue the project discussion to fill in the missing details.")
            report["questions"].append("Which of these details can you provide: " + ", ".join(missing) + "?")
            return report

        if not brief["can_start"]:
            report["summary"] = "The brief has details, but it still needs your review and confirmation."
            report["findings"].append(
                {
                    "severity": "action_needed",
                    "title": "Project brief is not approved",
                    "detail": "Review the brief in chat before starting a run.",
                }
            )
            report["suggestions"].append("Open the project chat and confirm the current brief.")
            report["questions"].append("Would you like to review and confirm the brief in chat?")
            return report

        latest = runs[0] if runs else None
        if latest is None:
            report.update(
                {
                    "status": "ready",
                    "summary": "The project brief is approved, but no experiment has been recorded yet.",
                }
            )
            report["findings"].append(
                {
                    "severity": "information",
                    "title": "No experiment runs yet",
                    "detail": "There is no run evidence to assess model quality.",
                }
            )
            report["suggestions"].append("Start an experiment when you are ready.")
            report["questions"].append("Would you like to start the approved experiment?")
            return report

        report["run_id"] = latest.get("run_id")
        status = str(latest.get("status") or "unknown").lower()
        if status == "running":
            report.update(
                {
                    "status": "monitoring",
                    "summary": (
                        f"Run {latest.get('run_id')} is still in progress"
                        + (f" at stage {latest.get('stage')}." if latest.get("stage") else ".")
                    ),
                }
            )
            report["findings"].append(
                {
                    "severity": "information",
                    "title": "Experiment is running",
                    "detail": f"Recorded progress: {latest.get('progress', 0)}%.",
                }
            )
            return report

        if status in {"failed", "paused"}:
            report["status"] = "attention"
            if status == "failed":
                detail = str(latest.get("error") or _latest_failure(events) or "No failure detail was recorded.")
                report["summary"] = f"Run {latest.get('run_id')} failed."
                report["findings"].append(
                    {"severity": "error", "title": "Latest run failed", "detail": detail}
                )
                if "too small after dropping missing targets" in detail.lower():
                    report["suggestions"].append(
                        "Use a larger labeled dataset and verify that the selected target column has enough non-missing values."
                    )
                    report["questions"].append(
                        "Would you like to upload a larger labeled dataset or select a different dataset?"
                    )
                else:
                    report["suggestions"].append(
                        "Review the failure and the dataset/target settings; resume only after the cause is understood."
                    )
                    report["questions"].append(
                        "Would you like to inspect the failure details, or have you already corrected the cause and want to resume?"
                    )
            else:
                report["summary"] = f"Run {latest.get('run_id')} was paused before completion."
                report["findings"].append(
                    {
                        "severity": "warning",
                        "title": "Latest run is paused",
                        "detail": "No final model result is available for this run.",
                    }
                )
                report["suggestions"].append("Resume from the saved checkpoint or leave the run paused.")
                report["questions"].append("Would you like to resume this run?")
            return report

        if status != "done":
            report.update(
                {
                    "status": "review_needed",
                    "summary": f"The latest run has unrecognized status '{status}'.",
                }
            )
            report["findings"].append(
                {
                    "severity": "warning",
                    "title": "Run status needs review",
                    "detail": "The evaluator cannot safely infer a result from this status.",
                }
            )
            report["questions"].append("Would you like to inspect the run record and its events?")
            return report

        best = latest.get("best") or {}
        value = best.get("target_metric")
        if value is None:
            report.update(
                {
                    "status": "review_needed",
                    "summary": f"Run {latest.get('run_id')} finished without a recorded target metric.",
                }
            )
            report["findings"].append(
                {
                    "severity": "warning",
                    "title": "Model quality is unknown",
                    "detail": "The completed run has no target_metric value to compare with the approved goal.",
                }
            )
            report["suggestions"].append("Open the run report and check its saved metrics.")
            return report

        spec = _target_spec(latest.get("config") or {})
        if spec is None:
            report.update(
                {
                    "status": "review_needed",
                    "summary": f"Run {latest.get('run_id')} finished, but its approved metric target is unavailable.",
                }
            )
            report["findings"].append(
                {
                    "severity": "warning",
                    "title": "Metric target is missing",
                    "detail": "The stored run configuration does not contain a usable metric threshold.",
                }
            )
            report["questions"].append("Which success metric should this project use?")
            return report

        try:
            target_met = met_target({spec.metric: value}, spec)
        except (TypeError, ValueError):
            target_met = False

        metric_detail = f"{spec.metric}={value} (target {spec.op} {spec.value})"
        report["status"] = "healthy" if target_met else "attention"
        report["summary"] = (
            f"Run {latest.get('run_id')} met the approved success target."
            if target_met
            else f"Run {latest.get('run_id')} completed, but did not meet the approved success target."
        )
        report["findings"].append(
            {
                "severity": "success" if target_met else "warning",
                "title": "Success target reached" if target_met else "Success target not reached",
                "detail": metric_detail,
            }
        )
        if not target_met:
            report["suggestions"].append(
                "Review the run comparison and data quality before changing the metric, dataset, or training budget."
            )
            report["questions"].append(
                "What should be prioritized next: improving the data, comparing models, or revisiting the success target?"
            )
        return report


def _latest_failure(events: list[dict[str, Any]] | None) -> str | None:
    for event in reversed(events or []):
        if event.get("event_type") == "run_failed" and event.get("message"):
            return str(event["message"])
    return None


def _target_spec(config: dict[str, Any]):
    expression = config.get("metric_expr")
    if expression:
        return parse_target_spec(str(expression))
    metric = config.get("metric")
    target_value = config.get("target_value")
    if not metric or target_value is None:
        return None
    direction = str(config.get("direction") or "maximize")
    return parse_target_spec(
        {
            "metric": str(metric),
            "value": target_value,
            "direction": direction,
            "op": "<=" if direction == "minimize" else ">=",
        }
    )


def format_evaluation(report: dict[str, Any]) -> str:
    """Render a concise, factual chat reply from the structured evaluation."""
    lines = [f"**Project evaluation · {report.get('status', 'unknown')}**", report.get("summary", "")]
    for finding in report.get("findings") or []:
        lines.append(f"- **{finding.get('title', 'Finding')}:** {finding.get('detail', '')}")
    suggestions = report.get("suggestions") or []
    if suggestions:
        lines.append("Suggestions:")
        lines.extend(f"- {item}" for item in suggestions)
    questions = report.get("questions") or []
    if questions:
        lines.append("Question:")
        lines.extend(f"- {item}" for item in questions)
    lines.append(str(report.get("autonomy_note") or ""))
    return "\n\n".join(line for line in lines if line)


def evaluate_and_persist_project(project_id: str) -> dict[str, Any]:
    """Evaluate the latest persisted project evidence and save the report."""
    from backend import runlog

    if not runlog.enabled():
        raise RuntimeError("Project evaluation storage is unavailable.")
    memory = runlog.get_memory(project_id)
    runs = runlog.list_runs(project_id=project_id, limit=1)
    events = runlog.list_events(runs[0]["run_id"]) if runs else []
    report = ProjectEvaluatorAgent().evaluate(memory, runs, events)
    runlog.remember(project_id, "project_evaluation", report)
    return report
