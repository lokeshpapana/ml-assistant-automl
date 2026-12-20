"""Build a project-scoped ZIP containing its records, data, and run artifacts."""

from __future__ import annotations

import json
import tempfile
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from backend.config import settings


def create_project_archive(
    project_id: str,
    project: dict[str, Any],
    sessions: list[dict[str, Any]],
    datasets: list[dict[str, Any]],
    experiments: list[dict[str, Any]],
    imports: list[dict[str, Any]],
    memory: dict[str, Any],
    runs: list[dict[str, Any]],
    chats: list[dict[str, Any]],
) -> Path:
    """Create a temporary ZIP with only files inside configured project storage."""
    roots = [
        Path(settings.upload_dir).resolve(),
        Path(settings.automl_output_dir).resolve(),
    ]
    included: list[dict[str, Any]] = []
    omitted: list[dict[str, str]] = []
    archive_path: Path | None = None

    def add_json(archive: zipfile.ZipFile, name: str, data: Any) -> None:
        archive.writestr(
            name,
            json.dumps(data, ensure_ascii=False, indent=2, default=str).encode("utf-8"),
        )

    def add_file(
        archive: zipfile.ZipFile, source: str | Path | None, archive_name: str, kind: str
    ) -> None:
        if not source:
            return
        path = Path(source).resolve()
        if not any(path == root or root in path.parents for root in roots):
            omitted.append({"path": Path(source).name, "reason": "outside configured storage"})
            return
        if not path.is_file():
            omitted.append({"path": Path(source).name, "reason": "file is missing"})
            return
        archive.write(path, archive_name)
        included.append(
            {"archive_path": archive_name, "kind": kind, "size_bytes": path.stat().st_size}
        )

    try:
        with tempfile.NamedTemporaryFile(prefix=f"project-{project_id}-", suffix=".zip", delete=False) as tmp:
            archive_path = Path(tmp.name)

        with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            add_json(archive, "project.json", project)
            add_json(archive, "sessions.json", sessions)
            add_json(
                archive,
                "datasets.json",
                [{key: value for key, value in item.items() if key != "file_path"} for item in datasets],
            )
            add_json(archive, "experiments.json", experiments)
            add_json(archive, "imports.json", imports)
            add_json(archive, "project_memory.json", memory)
            add_json(archive, "project_brief.json", memory.get("project_brief") or {})
            add_json(archive, "chat_history.json", chats)

            for dataset in datasets:
                add_file(
                    archive,
                    dataset.get("file_path"),
                    f"datasets/{dataset['id']}/{Path(dataset.get('original_filename') or dataset['name']).name}",
                    "dataset",
                )

            active_dataset = (memory.get("dataset") or {}).get("path")
            add_file(
                archive,
                active_dataset,
                f"datasets/working/{Path(active_dataset).name}" if active_dataset else "",
                "working_dataset",
            )

            for run in runs:
                run_id = str(run.get("run_id") or "unknown-run")
                add_json(archive, f"runs/{run_id}/run.json", run)
                add_json(
                    archive,
                    f"runs/{run_id}/events.json",
                    run.get("events") or [],
                )
                best = run.get("best") or {}
                for key, kind in (("model_path", "trained_model"), ("dataset_snapshot", "dataset_snapshot")):
                    source = best.get(key)
                    if source:
                        add_file(
                            archive,
                            source,
                            f"runs/{run_id}/artifacts/{kind}{Path(source).suffix}",
                            kind,
                        )

            add_json(
                archive,
                "manifest.json",
                {
                    "project_id": project_id,
                    "exported_at": datetime.now(UTC).isoformat(),
                    "included_files": included,
                    "omitted_files": omitted,
                },
            )
        return archive_path
    except Exception:
        if archive_path and archive_path.exists():
            archive_path.unlink()
        raise
