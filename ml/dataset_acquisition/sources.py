from __future__ import annotations

import json
import re
import shutil
import tempfile
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import pandas as pd

warnings.filterwarnings("ignore")

MAX_DOWNLOAD_ROWS = 200_000


@dataclass
class CandidateDataset:
    name: str
    source: str
    url: str | None = None
    author: str | None = None
    description: str | None = None
    n_rows: int | None = None
    n_columns: int | None = None
    target_suggestion: str | None = None
    license: str | None = None
    format: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)
    # loader returns (DataFrame, metadata_dict)
    loader: Callable[[], tuple[pd.DataFrame, dict[str, Any]]] | None = None

    def to_summary(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "source": self.source,
            "url": self.url,
            "author": self.author,
            "description": self.description,
            "n_rows": self.n_rows,
            "n_columns": self.n_columns,
            "target_suggestion": self.target_suggestion,
            "license": self.license,
            "format": self.format,
            "extra": self.extra,
        }


def candidate_from_summary(summary: dict[str, Any]) -> CandidateDataset:
    """Restore a public candidate returned by the research gateway."""
    source = summary.get("source")
    name = str(summary.get("name") or "")
    url = str(summary.get("url") or "")
    if source == "huggingface" and re.fullmatch(r"[\w.-]+(?:/[\w.-]+)?", name):
        loader = lambda: _load_huggingface(name)
    elif source == "openml" and re.fullmatch(r"https://www\.openml\.org/d/\d+", url):
        loader = lambda: _load_openml(int(url.rsplit("/", 1)[-1]))
    else:
        raise ValueError("Unsupported public dataset reference.")
    fields = {key: summary.get(key) for key in ("name", "source", "url", "author", "description", "n_rows",
              "n_columns", "target_suggestion", "license", "format")}
    return CandidateDataset(**fields, extra=summary.get("extra") or {}, loader=loader)


def _load_openml(ds_id: int) -> tuple[pd.DataFrame, dict[str, Any]]:
    import openml

    dataset = openml.datasets.get_dataset(ds_id)
    data, target, _, _ = dataset.get_data(target=None)
    if target is not None:
        data = data.copy()
        data[target.name] = target.values
    if len(data) > MAX_DOWNLOAD_ROWS:
        data = data.sample(MAX_DOWNLOAD_ROWS, random_state=42)
    return data, {"openml_id": ds_id, "format": "arff/csv", "n_rows_actual": len(data),
                  "license": getattr(dataset, "licence", None),
                  "target_suggestion": getattr(dataset, "default_target_attribute", None),
                  "n_columns_actual": len(data.columns)}


def _load_huggingface(ds_id: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    from datasets import get_dataset_config_names, load_dataset

    config = None
    try:
        ds = load_dataset(ds_id, split=f"train[:{MAX_DOWNLOAD_ROWS}]", token=False)
    except ValueError as exc:
        if "Config name is missing" not in str(exc):
            raise
        configs = get_dataset_config_names(ds_id, token=False)
        config = next((name for name in ("split", "default", "simplified", "en") if name in configs), None)
        if config is None:
            raise ValueError("This dataset requires an explicit configuration.") from exc
        ds = load_dataset(ds_id, name=config, split=f"train[:{MAX_DOWNLOAD_ROWS}]", token=False)
    df = ds.to_pandas()
    for column, feature in ds.features.items():
        names = getattr(feature, "names", None)
        if names and column in df:
            df[column] = df[column].map(lambda value: names[int(value)] if pd.notna(value) and int(value) >= 0 else None)
        nested_names = getattr(getattr(feature, "feature", None), "names", None)
        if nested_names and column in df:
            df[column] = df[column].map(
                lambda values: [nested_names[int(v)] for v in values if int(v) >= 0]
                if isinstance(values, (list, tuple)) or hasattr(values, "tolist") else values)
    return df, {"hf_id": ds_id, "config": config, "format": "hf_dataset", "n_rows_actual": len(df),
                "n_columns_actual": len(df.columns)}


def _read_any(path: Path, nrows: int | None = None) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path, nrows=nrows)
    if suffix in (".parquet", ".pq"):
        return pd.read_parquet(path)
    if suffix in (".xlsx", ".xls"):
        return pd.read_excel(path, nrows=nrows)
    if suffix == ".json":
        return pd.read_json(path)
    if suffix == ".jsonl":
        return pd.read_json(path, lines=True)
    raise ValueError(f"Unsupported file format: {suffix}")


def ingest_local_file(path: str | Path, name: str | None = None) -> CandidateDataset:
    """Wrap a user-provided local file as a candidate dataset."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Local dataset not found: {path}")

    def loader() -> tuple[pd.DataFrame, dict[str, Any]]:
        df = _read_any(p)
        meta = {
            "file_path": str(p),
            "format": p.suffix.lstrip("."),
            "n_rows_actual": int(df.shape[0]),
            "n_columns_actual": int(df.shape[1]),
        }
        return df, meta

    df_preview, _ = loader()
    return CandidateDataset(
        name=name or p.stem,
        source="user_provided_local",
        url=str(p),
        description="User-provided dataset file",
        n_rows=int(df_preview.shape[0]),
        n_columns=int(df_preview.shape[1]),
        license="user_provided",
        format=p.suffix.lstrip("."),
        loader=loader,
    )


def search_openml(query: str, max_results: int = 10, task_hint: str | None = None) -> list[CandidateDataset]:
    """Search OpenML datasets (no auth required for listing/download).

    Filters by name substring and (when available) by instance/feature counts so
    that results are close to typical tabular ML needs.
    """
    try:
        import openml
    except ImportError:
        return []

    results: list[CandidateDataset] = []
    # OpenML's data_name filter is an exact lookup, and a miss can be a
    # DataFrame with no columns. Try common catalog spellings of a phrase.
    words = re.findall(r"[a-z0-9]+", query.lower())
    variants = [query]
    if len(words) > 1:
        variants.extend(["_".join(words), "-".join(words)])
    for name in dict.fromkeys(variants):
        try:
            sub = openml.datasets.list_datasets(
                size=max(20, max_results * 3), status="active", output_format="dataframe",
                **({"data_name": name} if name else {}),
            )
        except Exception:
            continue
        if not sub.empty and {"name", "did"}.issubset(sub.columns):
            if name:
                sub = sub[sub["name"].str.lower().str.contains(name.lower(), na=False, regex=False)]
            if not sub.empty:
                break
    else:
        return []

    # Prefer datasets with a reasonable number of features/rows when columns exist
    if "NumberOfFeatures" in sub.columns and "NumberOfInstances" in sub.columns:
        sub = sub[
            (sub["NumberOfFeatures"].between(2, 1000))
            & (sub["NumberOfInstances"].between(50, MAX_DOWNLOAD_ROWS))
        ]
    sub = sub.head(max_results * 3)

    for _, row in sub.iterrows():
        did = int(row["did"])

        target = getattr(row, "default_target_attribute", None)
        results.append(
            CandidateDataset(
                name=str(row["name"]),
                source="openml",
                url=f"https://www.openml.org/d/{did}",
                author=None,
                description=None,
                n_rows=int(row["NumberOfInstances"]) if "NumberOfInstances" in row else None,
                n_columns=int(row["NumberOfFeatures"]) if "NumberOfFeatures" in row else None,
                target_suggestion=target,
                license=str(row["License"]) if pd.notna(row.get("License")) else None,
                format="arff",
                loader=lambda ds_id=did: _load_openml(ds_id),
            )
        )
    return results[:max_results]


def search_huggingface(query: str, max_results: int = 10) -> list[CandidateDataset]:
    """Search HuggingFace datasets (tabular ones). Requires `datasets` lib."""
    try:
        from datasets import get_dataset_config_names, load_dataset
        from huggingface_hub import HfApi
    except ImportError:
        return []

    # Hub search matches repository names, so descriptive phrases often return
    # nothing. Retry with meaningful individual terms from the same query.
    generic = {"a", "an", "the", "for", "and", "english", "public", "labeled", "labelled",
               "text", "dataset", "datasets", "data", "classification", "regression", "prediction"}
    terms = [w for w in re.findall(r"[a-zA-Z0-9_-]+", query.lower()) if w not in generic]
    searches = list(dict.fromkeys([query, *terms[:3]]))
    items = []
    api = HfApi()
    for term in searches:
        try:
            items = list(api.list_datasets(search=term, sort="downloads", limit=max_results * 2,
                                           full=True, token=False))
            if any(not getattr(item, "gated", False) and not getattr(item, "private", False) for item in items):
                break
        except Exception as e:
            warnings.warn(f"HuggingFace search failed: {e}")
            break

    results: list[CandidateDataset] = []
    for item in items:
        ds_id = getattr(item, "id", None)
        if not ds_id or getattr(item, "gated", False) or getattr(item, "private", False):
            continue

        card = getattr(item, "card_data", None)
        license_name = getattr(card, "license", None)
        if isinstance(license_name, list):
            license_name = ", ".join(str(v) for v in license_name)
        results.append(
            CandidateDataset(
                name=ds_id,
                source="huggingface",
                url=f"https://huggingface.co/datasets/{ds_id}",
                description=getattr(item, "description", None),
                license=license_name,
                format="hf_dataset",
                extra={"downloads": getattr(item, "downloads", None),
                       "tags": list(getattr(item, "tags", None) or [])[:16]},
                loader=lambda ds_id=ds_id: _load_huggingface(ds_id),
            )
        )
        if len(results) >= max_results:
            break
    return results


def public_huggingface_candidate(dataset_id: str) -> CandidateDataset | None:
    """Resolve a specific public dataset through the Hub before offering it."""
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", dataset_id):
        return None
    try:
        from huggingface_hub import HfApi

        item = HfApi().dataset_info(dataset_id, token=False, timeout=15)
        if getattr(item, "private", False) or getattr(item, "gated", False):
            return None
        license_name = getattr(getattr(item, "card_data", None), "license", None)
        if isinstance(license_name, list):
            license_name = ", ".join(license_name)
        if item.id.lower() == "dair-ai/emotion":
            license_name = "Educational and research purposes only (dataset card)"
        return CandidateDataset(name=item.id, source="huggingface",
                                url=f"https://huggingface.co/datasets/{item.id}",
                                license=license_name, format="hf_dataset",
                                description=getattr(item, "description", None),
                                loader=lambda: _load_huggingface(item.id))
    except Exception:
        return None


def search_all_sources(
    query: str, spec_task: str | None = None, max_per_source: int = 8
) -> list[CandidateDataset]:
    """Aggregate candidates from every available source."""
    candidates: list[CandidateDataset] = []
    candidates += search_openml(query, max_results=max_per_source, task_hint=spec_task)
    candidates += search_huggingface(query, max_results=max_per_source)
    return candidates


def load_candidate(candidate: CandidateDataset) -> tuple[pd.DataFrame, dict[str, Any]]:
    if candidate.loader is None:
        raise ValueError(f"Candidate '{candidate.name}' has no loader")
    return candidate.loader()
