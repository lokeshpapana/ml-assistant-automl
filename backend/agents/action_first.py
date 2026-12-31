"""Local action-first commands. Clear requests execute without provider round trips.

This is a deliberately bounded shortcut, not general natural-language understanding.
It reuses the existing MLWorkflow for validation, trials, held-out evaluation and persistence.
"""
from __future__ import annotations

import asyncio
import re
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
from sqlalchemy import select

from backend.agents import ml_workflow as wf
from backend.database.models import Dataset, DatasetStatus, Session
from backend.config import settings


DEMO_COMMAND = "Run the synthetic classification demo"
_ACTION = re.compile(
    r"^\s*(?:(?:please|can you|could you|would you|i (?:want|need) (?:you )?to)\s+)*(?:train|fit|build|run|compare)\b",
    re.I,
)
_LOCAL = re.compile(r"\b(?:uploaded|attached|existing|current|saved|project|local|provided)\s+(?:data(?:set)?|csv|file)\b|\bdataset\s+(?:i|we)\s+uploaded\b|\bmy\s+(?:data(?:set)?|csv)\b", re.I)
_NO_ACTION = re.compile(r"^(?:please\s+)?(?:how|why|what|which|should|explain|describe|tell me how)\b|\b(?:do not|don.t|not yet|never)\s+(?:train|fit|run|build|start|perform)\b|\b(?:just|only)\s+(?:plan|explain|describe|research)\b|\b(?:before\s+(?:i|we)\s+(?:confirm|start)|without\s+(?:training|running|starting)|no\s+(?:training|experiments?))\b", re.I)
_OUTSIDE = re.compile(r"\b(?:search|download|fetch|acquire|find|research)\b.{0,40}\b(?:dataset|data|papers?|public|online|web|openml|hugging ?face)\b|\b(?:openml|hugging ?face|public datasets?)\b", re.I)


def _unquoted_tokens(message: str) -> str:
    return re.sub(r'[\x60"][^\x60"\n]+[\x60"]', " ", message)


def _demo_request(message: str) -> bool:
    return bool(re.fullmatch(r"(?:please\s+)?(?:run|train|classify|try)\s+(?:the\s+)?(?:synthetic\s+(?:classification\s+)?demo(?:\s+dataset)?|demo\s+synthetic\s+dataset)[.! ]*", message, re.I))


def _supported_column(column: str) -> bool:
    # Obvious identifiers shouldn't be features in the automatic shortcut.
    return not re.search(r"(?i)^(?:id|index|row[_ -]?id|uuid|guid|unnamed:\s*\d+)$|(?:^|[_ -])(?:id|identifier)$", column)


def _target(message: str, columns: list[str], saved: str | None) -> str | None:
    # The target must be named immediately after predict/classify/target.
    # Do not guess based on a mention elsewhere in the sentence.
    matches = []
    for col in sorted(columns, key=len, reverse=True):
        pattern = r"\b(?:predict|classify|target(?:\s+column)?(?:\s+is)?)\s*(?:[:=]\s*)?(?:the\s+)?(?:column\s+)?[\x60\"']?" + re.escape(col) + r"[\x60\"']?(?![\w.-])"
        if re.search(pattern, message, re.I):
            matches.append(col)
    if len(matches) == 1:
        return matches[0]
    if matches:
        return None
    explicit = re.search(r"\b(?:predict|target(?:\s+column)?)\s*(?:[:=]\s*)?[\x60\"']?(\w+)", message, re.I)
    if explicit:
        # If a target was supplied but isn't a column, don't substitute a default.
        return None
    if saved in columns and _supported_column(saved):
        return saved
    conventional = [c for c in columns if c.lower() in {"target", "label", "class", "outcome", "y"}]
    return conventional[0] if len(conventional) == 1 else None


def _task_metric(message: str, y: pd.Series) -> tuple[str, str, float | None]:
    raw = _unquoted_tokens(message).lower()
    words = {
        "macro_f1": r"\b(?:macro[\s_-]*)?f[\s_-]*1\b",
        "macro_recall": r"\b(?:macro[\s_-]*)?recall\b",
        "macro_precision": r"\b(?:macro[\s_-]*)?precision\b",
        "accuracy": r"\baccuracy\b",
        "r2": r"\br[\s_-]*2\b",
        "mae": r"\bmae\b",
        "rmse": r"\brmse\b",
    }
    hits = [(name, re.search(pattern, raw)) for name, pattern in words.items()]
    hits = [(name, hit) for name, hit in hits if hit]
    if len(hits) > 1:
        raise ValueError("Which one metric should select the best model? Choose one of macro F1, accuracy, MAE, RMSE or R2.")
    task_from_metric = ("classification" if hits and hits[0][0] in wf.METRICS["classification"]
                        else "regression" if hits else None)
    classifier = re.search(r"\b(?:classif(?:y|ier|ication))\b", raw)
    regression = re.search(r"\bregression\b", raw)
    explicit = "classification" if classifier else "regression" if regression else task_from_metric
    if (classifier and regression) or (task_from_metric and explicit != task_from_metric):
        raise ValueError("The requested task and metric conflict. Choose classification or regression, with a matching metric.")
    if not explicit:
        if pd.api.types.is_bool_dtype(y.dtype) or not pd.api.types.is_numeric_dtype(y.dtype):
            explicit = "classification"
        elif y.dropna().nunique() <= 10 and pd.api.types.is_integer_dtype(y.dtype):
            raise ValueError("Is this numeric target a class label or a regression value? Say classification or regression.")
        else:
            explicit = "regression"
    metric = hits[0][0] if hits else ("macro_f1" if explicit == "classification" else "mae")
    threshold = None
    if hits:
        # Only thresholds directly attached to the selected metric are interpreted.
        rest = raw[hits[0][1].end():]
        match = re.match(r"\s*(?:of\s+)?(>=|<=|>|<|at least|at most|above|below|target(?:\s+of)?)\s*(\d+(?:\.\d+)?|\.\d+)\s*(%)?", rest)
        if match:
            lower_better = metric in {"mae", "rmse"}
            if (lower_better and match[1] in {">=", ">", "at least", "above"}) or (
                not lower_better and match[1] in {"<=", "<", "at most", "below"}
            ):
                raise ValueError("The threshold direction conflicts with the metric. MAE/RMSE should be lower; accuracy/F1/recall/precision/R2 should be higher.")
            threshold = float(match[2]) / (100 if match[3] else 1)
            if explicit == "classification" and not 0 <= threshold <= 1:
                raise ValueError("Classification metric targets must be between 0 and 1, or an explicit percentage.")
    return explicit, metric, threshold


def _make_demo(folder: Path) -> tuple[str, pd.DataFrame]:
    rng = np.random.default_rng(42)
    n = 280
    temperature = rng.normal(20, 5, n)
    load = rng.uniform(0, 1, n)
    label = np.where(temperature + 8 * load + rng.normal(0, 0.7, n) > 24, "high", "normal")
    frame = pd.DataFrame({"temperature": temperature.round(4), "load": load.round(4), "label": label})
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "synthetic_action_demo.csv"
    frame.to_csv(path, index=False)
    return str(path.resolve()), frame


class _BoundedLocalWorkflow(wf.MLWorkflow):
    """Use deterministic validation comparison; no LLM or external traffic."""

    async def _decide(self, schema, instruction, evidence):
        if schema is not wf.Review:
            raise ValueError("Local runner only performs bounded trial comparison.")
        used = {trial["model"] for trial in evidence["trials"]}
        available = [model for model in evidence["models"] if model not in used]
        return wf.Review(next_model=available[0] if available else None,
                         rationale="Compare supported candidates on the same validation split; select by the requested metric.")


async def _clarification(project_id: str, session_id: str, value=...):
    """Session-scoped, reversible clarification; never stores dataset rows."""
    from backend.database import async_session_maker
    async with async_session_maker() as db:
        session = await db.get(Session, uuid.UUID(session_id))
        if not session or str(session.project_id) != project_id:
            return None
        metadata = dict(session.metadata_ or {})
        if value is ...:
            return metadata.get("local_action_pending")
        if value is None:
            metadata.pop("local_action_pending", None)
        else:
            metadata["local_action_pending"] = value
        session.metadata_ = metadata
        await db.commit()


def _choice(message: str, options: list[dict]) -> dict | None:
    raw = message.strip().strip("\x60\"'").rstrip(".!").casefold()
    if raw.isdigit() and 1 <= int(raw) <= len(options):
        return options[int(raw) - 1]
    hits = [item for item in options if raw == item["label"].casefold()]
    return hits[0] if len(hits) == 1 else None


def _display_options(options: list[dict]) -> str:
    return "\n".join(f"{i + 1}. {item['label']}" for i, item in enumerate(options))


async def _structured_prediction(message: str, project_id: str, session_id: str, *, run_id: str | None = None) -> str | None:
    """Use an exact completed artifact, or ask rather than guessing between runs."""
    match = re.fullmatch(
        r"(?:please\s+)?predict\s+with\s+(?:(?:the\s+)?saved\s+model|run\s+(?P<run>[^\s:]+)|model\s+(?P<model>[^\s:]+))\s*:\s*(?P<data>.*)",
        message.strip(), re.I | re.S,
    )
    if not match:
        return None
    import json
    from backend.api.models import PredictionRequest, _predict_saved
    from backend.database import async_session_maker
    from backend.database.models import Experiment, ExperimentStatus, Model, Run
    explicit_run = run_id or match["run"]
    explicit_model = match["model"]
    try:
        if explicit_run and not re.fullmatch(r"run-[0-9a-f]{12}", explicit_run, re.I):
            raise ValueError("Invalid run ID")
        model_id = uuid.UUID(explicit_model) if explicit_model else None
    except ValueError:
        return "Use an exact run ID or model artifact ID from this session. No prediction made."
    try:
        value = json.loads(match["data"])
        rows = PredictionRequest(rows=value if isinstance(value, list) else [value]).rows
    except (ValueError, TypeError):
        return ('Supply valid JSON inputs after the colon, replacing every <value> placeholder. '
                'For example, {"temperature": 26, "load": 0.8}. No prediction made.')
    selected_run = None
    async with async_session_maker() as db:
        # Keep scope explicit even for direct service calls, not just HTTP chat.
        query = select(Model, Experiment, Dataset.name).join(
            Experiment, Model.experiment_id == Experiment.id
        ).join(Dataset, Experiment.dataset_id == Dataset.id).where(
            Experiment.project_id == uuid.UUID(project_id),
            Experiment.session_id == uuid.UUID(session_id),
            Experiment.status == ExperimentStatus.COMPLETED,
            Model.model_path.is_not(None),
        )
        if explicit_run:
            selected_run = await db.get(Run, explicit_run.lower())
            if (not selected_run or selected_run.status != "done"
                    or str(selected_run.project_id) != project_id or str(selected_run.session_id) != session_id):
                return "No completed saved model matches that run in this session. No prediction made."
            try:
                model_id = uuid.UUID((selected_run.best or {}).get("model_id") or "")
            except (ValueError, TypeError):
                return "No model artifact is linked to this completed run. No prediction made."
        if model_id:
            query = query.where(Model.id == model_id)
        candidates = list((await db.execute(query.order_by(
            Experiment.completed_at.desc(), Model.created_at.desc(), Model.id
        ).limit(21))).all())
        if not candidates:
            return "No completed saved model is available in this session for that request. Train one first or select the correct run; no prediction made."
        if len(candidates) > 1:
            # Run IDs make the choices stable; older completed models without a
            # Run record can still be selected by their actual artifact ID.
            runs = (await db.scalars(select(Run).where(
                Run.project_id == uuid.UUID(project_id), Run.session_id == uuid.UUID(session_id),
                Run.status == "done",
            ).order_by(Run.completed_at.desc(), Run.id))).all()
            linked = {}
            for stored in runs:
                saved_id = str((stored.best or {}).get("model_id") or "")
                linked.setdefault(saved_id, stored)
            options = []
            for model, experiment, dataset_name in candidates[:20]:
                stored = linked.get(str(model.id))
                linked_experiment = (stored.config or {}).get("experiment_id") if stored else None
                if stored and (not linked_experiment or linked_experiment == str(experiment.id)):
                    selector = f"run {stored.id}"
                else:
                    selector = f"model {model.id}"
                target = (experiment.config or {}).get("target_column") or experiment.name
                options.append(f"- {selector} — {dataset_name}; target {target}; model {model.name}")
            return ("More than one completed saved model is available in this session. No prediction made; "
                    "I won't guess which trained artifact you mean. Use `Predict with run <run ID>: <your JSON>` "
                    "or `Predict with model <artifact ID>: <your JSON>`.\n\n" + "\n".join(options)
                    + ("\nMore results are available in Runs." if len(candidates) > 20 else ""))
        model, experiment, _ = candidates[0]
        if selected_run:
            linked_experiment = (selected_run.config or {}).get("experiment_id")
            if linked_experiment and linked_experiment != str(experiment.id):
                return "The saved artifact does not match the requested run. No prediction made."
        artifact_id, model_name, artifact_path = str(model.id), model.name, model.model_path
    if not Path(artifact_path).is_file():
        return "The selected saved artifact is missing. No prediction made; I didn't substitute another model."
    try:
        result = await asyncio.to_thread(_predict_saved, artifact_path, rows)
    except (ValueError, TypeError, KeyError) as exc:
        return f"The saved model could not use these inputs: {str(exc)[:300]}. No prediction made."
    except Exception:
        return "The saved model could not be used for these inputs. No prediction made."
    values = json.dumps(result["predictions"], ensure_ascii=False, default=str)
    run_label = f" from run {selected_run.id}" if selected_run else ""
    return (f"**Prediction executed** using saved model {model_name}{run_label}: {values}.\n"
            f"Model artifact {artifact_id}. No model was retrained.")


async def execute_local_action(message: str, project_id: str, session_id: str, progress=None) -> str | None:
    """Return None for unrecognized requests, leaving ordinary chat untouched."""
    try:
        uuid.UUID(project_id)
        uuid.UUID(session_id)
    except (ValueError, TypeError):
        return None
    prediction = await _structured_prediction(message, project_id, session_id)
    if prediction is not None:
        return prediction
    raw = _unquoted_tokens(message)
    if re.fullmatch(r"(?:show\s+)?(?:current\s+)?(?:workflow|experiment)\s+status[.!? ]*", raw, re.I):
        return await _BoundedLocalWorkflow(None).status(project_id, session_id)
    if _NO_ACTION.search(raw):
        return None
    demo = _demo_request(message)
    local = _ACTION.search(raw) and (
        _LOCAL.search(raw) or re.search(r"\bdataset\s+[\x60\"]", message, re.I)
    )
    resolved = {}
    if not demo and (not local or _OUTSIDE.search(raw)):
        # A one-word answer to our own last question is sufficient; no need for
        # the user to retype the entire training command.
        try:
            pending = await _clarification(project_id, session_id) if len(message) <= 150 else None
        except Exception:
            # An unavailable local database must not break ordinary provider chat.
            return None
        if not isinstance(pending, dict):
            return None
        if re.fullmatch(r"(?:cancel|no)[.! ]*", message.strip(), re.I):
            await _clarification(project_id, session_id, None)
            return "Cancelled. No training started."
        selected = _choice(message, pending["options"])
        if not selected:
            return None
        resolved = {**pending.get("resolved", {}), pending["kind"]: selected["value"]}
        message, raw = pending["message"], _unquoted_tokens(pending["message"])
        local = True
    # The shortcut currently uses automatic features and random/stratified splits
    # only; don't silently ignore group/time/feature/model-specific instructions.
    if not demo and re.search(r"\b(?:multi[\s-]?label|group(?:ed)? split|chronological|time series|time split|"
                             r"exclude|drop column|include only|using only|input features?|feature columns?|"
                             r"logistic regression|linear svc|random forest|ridge)\b", raw, re.I):
        return ("This local shortcut compares supported models using automatic inputs and random/stratified splits. "
                "For your special split, model or feature constraint, use the research workflow with a configured provider. No training started.")

    if wf._lock(session_id).locked():
        return "A workflow is already running in this session. No duplicate run started."
    request_id = str(uuid.uuid4())
    runner = _BoundedLocalWorkflow(None)
    async with wf._lock(session_id):
        try:
            state = await wf._state(project_id, session_id)
        except ValueError:
            return "The selected session does not belong to this project. No training started."
        if state.get("status") == "running":
            return "The previous workflow is marked running. Ask for workflow status to reconcile it before a new run."
        if state.get("status") == "awaiting_approval":
            state.update(status="cancelled", message="Superseded by the latest explicit local action.")
            await wf._state(project_id, session_id, state)
        await _clarification(project_id, session_id, None)

        async def ask(kind, options, question):
            await _clarification(project_id, session_id, {
                "kind": kind, "options": options, "message": message, "resolved": resolved,
            })
            return question + "\n\n" + _display_options(options) + "\n\nReply with a number or exact name. No training started."

        try:
            if progress:
                await progress("Validating the local dataset and the requested target...")
            dataset_id = None
            if demo:
                path, frame = await asyncio.to_thread(_make_demo, Path(settings.upload_dir) / project_id / "synthetic" / request_id)
                name = "Synthetic classification demo"
                target = "label"
                task, metric, threshold = "classification", "macro_f1", None
                summary = {"name": name, "source": "generated synthetic fixture",
                           "license": "Locally generated synthetic demo; no external data",
                           "limitations": "This is simulated independent tabular data, not evidence of performance on a real dataset.",
                           "rows": len(frame)}
            else:
                from backend import runlog
                from backend.database import async_session_maker
                async with async_session_maker() as db:
                    session = await db.get(Session, uuid.UUID(session_id))
                    if not session or str(session.project_id) != project_id:
                        return "The session does not belong to this project. No training started."
                    rows = list((await db.scalars(select(Dataset).where(
                        Dataset.project_id == uuid.UUID(project_id), Dataset.status == DatasetStatus.READY
                    ).order_by(Dataset.created_at.desc()).limit(100))).all())
                # If a name is explicitly quoted, match it within this project only.
                named = re.findall(r"\bdataset\s+[\x60\"]([^\x60\"]+)[\x60\"]", message, re.I)
                if resolved.get("dataset_id"):
                    rows = [row for row in rows if str(row.id) == resolved["dataset_id"]]
                elif named:
                    rows = [row for row in rows if row.name.casefold() == named[0].casefold()]
                else:
                    current = [row for row in rows if str(row.session_id) == session_id]
                    rows = current or rows
                from backend.research.dataset_sample import is_discovery_sample
                discovery_only = [row for row in rows if is_discovery_sample(row.profile)]
                rows = [row for row in rows if not is_discovery_sample(row.profile)]
                if not rows and discovery_only:
                    return "The matching public sample is for inspection only, not a representative training dataset. Acquire and validate a full dataset before training. No training started."
                if not rows:
                    return "No matching ready dataset is attached in this project. Attach a CSV in chat, then ask me to train it."
                if len(rows) != 1:
                    options = [{"label": row.name, "value": str(row.id)} for row in rows[:20]]
                    return await ask("dataset_id", options, "Which dataset should I train?")
                row = rows[0]
                dataset_id, name, path = str(row.id), row.name, row.file_path
                resolved["dataset_id"] = dataset_id
                if not Path(path).is_file():
                    return f"The file for {name} is missing. Attach it again before training."
                frame = await asyncio.to_thread(wf._load_path, path)
                if len(frame) < 50:
                    raise ValueError(f"{name} has {len(frame)} rows; at least 50 distinct usable rows are required.")
                saved = runlog.get_memory(project_id)
                target = resolved.get("target") or _target(message, list(frame.columns), saved.get("target") if isinstance(saved, dict) else None)
                if target not in frame.columns:
                    options = [{"label": c, "value": c} for c in frame.columns[:80] if _supported_column(c)]
                    if not options:
                        raise ValueError("No eligible target column was found.")
                    return await ask("target", options, f"Which target column should I predict in {name}?")
                resolved["target"] = target
                if not _supported_column(target):
                    raise ValueError("An identifier is not a suitable automatic target.")
                try:
                    task, metric, threshold = _task_metric(message + (" " + resolved["task"] if resolved.get("task") else ""), frame[target])
                except ValueError as exc:
                    if str(exc).startswith("Is this numeric"):
                        return await ask("task", [{"label": x, "value": x} for x in ("classification", "regression")],
                                         "Is this target a class label or a regression value?")
                    raise
                source = (row.profile or {}).get("source")
                summary = {**(source if isinstance(source, dict) else {}), "name": name,
                           "source": "project dataset", "rows": len(frame)}
            features = [c for c in frame.columns if c != target and _supported_column(c) and
                        not frame[c].equals(frame[target])]
            if not features:
                raise ValueError("No usable non-target columns remain after checking identifiers and exact target copies.")
            # Repeated entities or time-series require a leakage-aware split. Do
            # not silently market this shortcut as a safe split for such data.
            repeated_ids = [c for c in frame.columns if c != target and not _supported_column(c)
                            and frame[c].nunique(dropna=True) < frame[c].count()]
            time_columns = [c for c in features if re.search(r"(?i)^(?:timestamp|date|datetime|event[_ -]?time)$", c)]
            if repeated_ids or time_columns:
                raise ValueError("Possible repeated entity or chronological index detected. Use the research workflow with an explicit group/time split; no automatic random-split training.")
            if task == "regression":
                numeric = pd.to_numeric(frame[target].dropna(), errors="coerce")
                if not np.isfinite(numeric).all() or numeric.nunique() < 2:
                    raise ValueError("Regression requires a varying numeric target.")
            classes = wf._class_names(frame[target], "single") if task == "classification" else []
            if task == "classification" and not 2 <= len(classes) <= 100:
                raise ValueError("The shortcut requires 2–100 distinct classes. Check the target column.")
            plan = wf.ResearchPlan(objective=f"Predict {target} from {name}", task=task, metric=metric,
                                   threshold=threshold, search_queries=["local dataset"], paper_query="local dataset",
                                   min_rows=50, use_existing=not demo, search_public=False,
                                   rationale="Explicit local execution; no remote inference or research required.")
            spec = wf.ExperimentPlan(target=target, features=features, metric=metric,
                                     model=wf.MODELS[task][0],
                                     rationale="Exclude identifiers and exact target duplicates; compare against validation baseline.")
            # Check cleaned splits before any Experiment/Run is registered.
            await asyncio.to_thread(wf._split, frame, target, task, spec.model_dump())
            state = {"status": "awaiting_approval", "request_id": request_id, "plan": plan.model_dump(),
                     "dataset": summary, "path": path, "dataset_id": dataset_id,
                     "experiment": spec.model_dump(), "papers": [], "rows": len(frame),
                     "selection_reason": "Explicit local action using the selected dataset.",
                     "research_transport": "local only", "rejected": [], "queries": [],
                     "classes": classes[:50], "class_count": len(classes),
                     "fingerprint": await asyncio.to_thread(wf._fingerprint, path)}
            await wf._state(project_id, session_id, state)
        except (ValueError, TypeError) as exc:
            return f"Dataset validation stopped: {str(exc)[:300]} No training started."
        except Exception as exc:
            return f"Dataset validation stopped ({type(exc).__name__}). No training started."
    if progress:
        await progress("Inputs validated. Running requested model comparison locally...")
    result = await runner.decide("confirm", project_id, session_id, progress, request_id=request_id)
    if result and "**Experiment completed**" in result:
        receipt = ("**Action executed locally** (no LLM or external search required)\n\n" + result
                   + "\n\nInput columns: " + ", ".join(spec.features) + ". Split: random"
                   + (" (stratified)." if plan.task == "classification" else "."))
        match = re.search(r"/runs/(run-[0-9a-f]{12})", result)
        if match:
            import json
            # This is deliberately *not* valid JSON until the user supplies
            # the values. A single UI click drafts an exact-run command,
            # never submits a guessed prediction or leaks training rows.
            fields = ", ".join(f"{json.dumps(c, ensure_ascii=False)}: <value>" for c in spec.features)
            receipt += ("\n\nDraft a prediction in chat. Replace each <value> with a JSON value, then send.\n"
                        f"Prediction draft: Predict with run {match[1]}: {{{fields}}}")
        if demo:
            receipt += "\n\nSynthetic sample: temperature 26, load 0.8. " + (
                await _structured_prediction('Predict with saved model: {"temperature": 26, "load": 0.8}',
                                             project_id, session_id, run_id=match[1])
                if match else "The completed run could not be linked to a sample prediction."
            )
        else:
            receipt += ("\n\nAutomatic checks exclude identifiers and exact target copies; this alone does not prove absence "
                        "of semantic leakage. Data files were not changed.")
        return receipt
    return result or "The local plan changed before execution. No new run was started."
