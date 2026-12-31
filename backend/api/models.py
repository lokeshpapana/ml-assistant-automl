import asyncio
from pathlib import Path
from uuid import UUID

from pydantic import BaseModel, Field

from backend.api.schemas import (
    ModelCreate,
    ModelResponse,
    PaginatedResponse,
)
from backend.database import get_async_session
from backend.database.models import Experiment, Model, ModelType
from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi.responses import FileResponse
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

router = APIRouter(prefix="/models", tags=["models"])


class PredictionRequest(BaseModel):
    rows: list[dict] = Field(min_length=1, max_length=100)


def _predict_saved(path: str, rows: list[dict] | str) -> dict:
    import joblib
    import numpy as np
    import pandas as pd

    saved = joblib.load(path)
    pipeline = saved.get("pipeline") if isinstance(saved, dict) else saved
    classes = saved.get("classes") if isinstance(saved, dict) else None
    if not hasattr(pipeline, "predict") or not hasattr(pipeline, "feature_names_in_"):
        raise ValueError("This artifact does not expose a supported input pipeline.")
    columns = list(pipeline.feature_names_in_)
    if isinstance(rows, str):
        if len(columns) != 1:
            raise ValueError("Use the Predictions tab to supply all input columns.")
        rows = [{columns[0]: rows}]
    for row in rows:
        if set(row) != set(columns):
            raise ValueError("Each row must contain exactly these inputs: " + ", ".join(columns))
    # The workflow's saved ColumnTransformer records the input types used at fit.
    # Explicitly reject a JSON string passed for a numeric feature (sklearn
    # otherwise silently coerces it), and preserve the training missing-value convention.
    preprocessor = getattr(pipeline, "named_steps", {}).get("features")
    transformers = getattr(preprocessor, "transformers_", ())
    numeric = set()
    text = set()
    for name, _, selected in transformers:
        if name == "numeric":
            numeric.update(selected)
        elif name == "categorical":
            text.update(selected)
        elif name.startswith("text") and isinstance(selected, str):
            text.add(selected)
    import math
    from numbers import Real

    clean_rows = []
    for row in rows:
        clean = dict(row)
        for col in numeric:
            value = row[col]
            if value is None:
                continue  # explicit JSON null is imputed as in training
            try:
                valid = isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)
            except (ValueError, OverflowError, TypeError):
                valid = False
            if not valid:
                raise ValueError(f"Input {col} must be a finite JSON number or null, not text or a boolean.")
        for col in text:
            value = row[col]
            if value is None:
                clean[col] = ""  # training fills missing non-numeric values with empty text
            elif not isinstance(value, str):
                raise ValueError(f"Input {col} must be JSON text or null.")
        clean_rows.append(clean)
    predictions = np.asarray(pipeline.predict(pd.DataFrame(clean_rows, columns=columns)))
    if classes and predictions.ndim == 2:
        values = [[name for name, flag in zip(classes, row) if flag] for row in predictions]
    else:
        values = predictions.tolist()
    return {"inputs": columns, "predictions": values, "source": "saved_model"}


@router.post("/{model_id}/predict")
async def predict_model(
    model_id: UUID,
    request: PredictionRequest,
    db: AsyncSession = Depends(get_async_session),
) -> dict:
    model = await db.get(Model, model_id)
    if not model:
        raise HTTPException(status_code=404, detail="Model not found")
    if not model.model_path or not Path(model.model_path).is_file():
        raise HTTPException(status_code=404, detail="This model has no available saved artifact")
    try:
        result = await asyncio.to_thread(_predict_saved, model.model_path, request.rows)
    except (ValueError, TypeError, KeyError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail="The saved model could not be loaded or used") from exc
    return {"model_id": str(model.id), "model": model.name, **result}


@router.get("/{model_id}/artifact")
async def download_model_artifact(
    model_id: UUID, db: AsyncSession = Depends(get_async_session),
) -> FileResponse:
    model = await db.get(Model, model_id)
    if not model or not model.model_path or not Path(model.model_path).is_file():
        raise HTTPException(status_code=404, detail="Saved model artifact not found")
    path = Path(model.model_path)
    return FileResponse(path, filename=f"model-{model_id}{path.suffix}", media_type="application/octet-stream")


async def predict_project_text(project_id: str, message: str, session_id: str | None = None) -> str | None:
    """Handle an explicit saved-model prediction using the actual artifact."""
    import re
    from backend.database import async_session_maker

    if not re.search(r"\b(predict|classify)\b", message, re.I):
        return None
    quoted = re.search(r'["“]([^"”]+)["”]|(?<!\w)‘([^’]+)’|(?<!\w)\'(.+)\'(?!\w)', message, re.S)
    prefix = message[:quoted.start()] if quoted else message.partition(":")[0]
    if re.search(r"\b(how|explain|train|build|create|don['’]t|do not|without)\b", prefix, re.I):
        return None
    sample = next(filter(None, quoted.groups())) if quoted else message.partition(":")[2]
    if not sample.strip():
        if re.search(r"\b(saved|trained|linear[_ -]svc)\b", prefix, re.I):
            return 'Provide a sentence in quotes, or use the Predictions tab for structured inputs.'
        return None
    names = [name for name in ("linear_svc", "logistic_regression", "random_forest", "ridge")
             if re.search(r"\b" + name.replace("_", "[_ -]") + r"\b", prefix, re.I)]
    async with async_session_maker() as db:
        query = (select(Model).join(Experiment, Model.experiment_id == Experiment.id)
                 .where(Experiment.project_id == UUID(project_id), Model.model_path.is_not(None)))
        if session_id:
            from sqlalchemy import case
            query = query.order_by(case((Experiment.session_id == UUID(session_id), 0), else_=1))
        query = query.order_by(Experiment.completed_at.desc(), Model.created_at.desc())
        if names:
            query = query.where(Model.name.in_(names))
        model = (await db.execute(query)).scalars().first()
        if not model or not model.model_path or not Path(model.model_path).is_file():
            return "No available saved model artifact matches this request in the current project. No prediction was made."
        path, model_id, name = model.model_path, str(model.id), model.name
    try:
        result = await asyncio.to_thread(_predict_saved, path, sample.strip())
    except ValueError:
        return "This model could not use the sentence. Check the input columns in the Predictions tab."
    except Exception:
        return "The saved model could not be used for this input. No prediction was made."
    return (f"Saved model **{name}** predicted **{result['predictions'][0]}**. "
            f"Prediction executed from model artifact `{model_id}` in this project.")


@router.post("", response_model=ModelResponse, status_code=status.HTTP_201_CREATED)
async def create_model(
    model_in: ModelCreate,
    experiment_id: UUID = Query(...),
    db: AsyncSession = Depends(get_async_session),
) -> ModelResponse:
    experiment = await db.get(Experiment, experiment_id)
    if not experiment:
        raise HTTPException(status_code=404, detail="Experiment not found")

    try:
        model_type = ModelType(model_in.model_type)
    except ValueError as err:
        raise HTTPException(
            status_code=400, detail=f"Invalid model type: {model_in.model_type}"
        ) from err

    model = Model(
        experiment_id=experiment_id,
        name=model_in.name,
        model_type=model_type,
        hyperparameters=model_in.hyperparameters,
    )
    db.add(model)
    await db.commit()
    await db.refresh(model)
    return model


@router.get("", response_model=PaginatedResponse)
async def list_models(
    experiment_id: UUID = Query(...),
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    model_type: ModelType | None = None,
    db: AsyncSession = Depends(get_async_session),
) -> PaginatedResponse:
    experiment = await db.get(Experiment, experiment_id)
    if not experiment:
        raise HTTPException(status_code=404, detail="Experiment not found")

    query = select(Model).where(Model.experiment_id == experiment_id)
    if model_type:
        query = query.where(Model.model_type == model_type)

    count_query = select(func.count()).select_from(query.subquery())
    total = await db.scalar(count_query)

    query = query.order_by(Model.created_at.desc()).offset((page - 1) * page_size).limit(page_size)
    result = await db.execute(query)
    models = result.scalars().all()

    return PaginatedResponse(
        items=[ModelResponse.model_validate(m) for m in models],
        total=total,
        page=page,
        page_size=page_size,
        total_pages=(total + page_size - 1) // page_size,
    )


@router.get("/{model_id}", response_model=ModelResponse)
async def get_model(
    model_id: UUID,
    db: AsyncSession = Depends(get_async_session),
) -> ModelResponse:
    model = await db.get(Model, model_id)
    if not model:
        raise HTTPException(status_code=404, detail="Model not found")
    return model


@router.get("/experiment/{experiment_id}/comparison")
async def compare_models(
    experiment_id: UUID,
    db: AsyncSession = Depends(get_async_session),
) -> dict:
    experiment = await db.get(Experiment, experiment_id)
    if not experiment:
        raise HTTPException(status_code=404, detail="Experiment not found")

    query = select(Model).where(Model.experiment_id == experiment_id)
    result = await db.execute(query)
    models = result.scalars().all()

    if not models:
        return {"models": [], "ranking": []}

    comparison = []
    for m in models:
        comparison.append(
            {
                "id": str(m.id),
                "name": m.name,
                "model_type": m.model_type.value,
                "hyperparameters": m.hyperparameters,
                "metrics": m.metrics,
                "training_time_seconds": m.training_time_seconds,
                "feature_importance": m.feature_importance,
            }
        )

    def sort_key(model):
        metrics = model["metrics"]
        return metrics.get("f1", metrics.get("accuracy", metrics.get("roc_auc", 0)))

    ranked = sorted(comparison, key=sort_key, reverse=True)

    return {
        "experiment_id": str(experiment_id),
        "models": comparison,
        "ranking": ranked,
    }


@router.delete("/{model_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_model(
    model_id: UUID,
    db: AsyncSession = Depends(get_async_session),
) -> None:
    model = await db.get(Model, model_id)
    if not model:
        raise HTTPException(status_code=404, detail="Model not found")
    await db.delete(model)
    await db.commit()
