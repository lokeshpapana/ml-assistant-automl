import json
import zipfile

from backend.agents.common import Requirements
from backend.agents.interviewer import InterviewerAgent
from backend.config import settings
from backend.project_export import create_project_archive
from backend.project_planning import build_project_brief, can_start_project


def test_project_brief_requires_discussion_and_final_approval():
    req = Requirements(goal="Predict customer churn")
    brief = build_project_brief(req)

    assert brief["ready"] is False
    assert brief["approved"] is False
    assert brief["missing"] == [
        "success metric (or approval to choose automatically)",
        "data source",
        "prediction target (or approval to detect it)",
        "data size / row limit",
    ]
    assert can_start_project({"project_brief": brief})[0] is False


def test_project_brief_approval_is_invalidated_by_changes():
    req = Requirements(goal="Predict customer churn")
    req.meta.update(
        {
            "metric_explicit": True,
            "source_explicit": True,
            "target_explicit": True,
            "rows_explicit": True,
        }
    )
    reviewed = build_project_brief(req)
    assert reviewed["ready"] is True
    assert can_start_project({"project_brief": reviewed})[0] is False

    req.confirm = True
    approved = build_project_brief(req, reviewed)
    assert approved["approved"] is True
    assert approved["approved_revision"] == approved["revision"]
    assert can_start_project({"project_brief": approved}) == (True, [])

    req.confirm = False
    req.goal = "Predict customer churn next month"
    changed = build_project_brief(req, approved)
    assert changed["revision"] == approved["revision"] + 1
    assert can_start_project({"project_brief": changed})[0] is False


def test_interviewer_does_not_accept_early_yes_as_project_approval():
    interviewer = InterviewerAgent()

    reply, advanced = interviewer.ingest_chat("yes")

    assert not advanced
    assert not interviewer.is_confirmed()
    assert "What ML task" in reply


def test_interviewer_collects_required_brief_before_approval():
    interviewer = InterviewerAgent()

    interviewer.ingest_chat("Predict customer churn")
    assert not interviewer.is_confirmed()
    interviewer.ingest_chat("auto")
    interviewer.ingest_chat("synthetic")
    interviewer.ingest_chat("auto")
    reply, advanced = interviewer.ingest_chat("auto")

    assert not advanced
    assert "Reply 'start'" in reply
    assert not interviewer.is_confirmed()

    _, advanced = interviewer.ingest_chat("start")
    assert advanced
    assert interviewer.is_confirmed()


def test_project_export_contains_project_data_and_available_artifacts(tmp_path, monkeypatch):
    uploads = tmp_path / "uploads"
    outputs = tmp_path / "outputs"
    uploads.mkdir()
    outputs.mkdir()
    dataset = uploads / "churn.csv"
    dataset.write_text("age,churn\n31,0\n", encoding="utf-8")
    model = outputs / "model.pkl"
    model.write_bytes(b"model-binary")
    monkeypatch.setattr(settings, "upload_dir", str(uploads))
    monkeypatch.setattr(settings, "automl_output_dir", str(outputs))

    archive_path = create_project_archive(
        "project-1",
        {"id": "project-1", "name": "Churn"},
        [],
        [{"id": "dataset-1", "name": "churn.csv", "original_filename": "churn.csv", "file_path": str(dataset)}],
        [],
        [],
        {"project_brief": {"ready": True}},
        [
            {
                "run_id": "run-123",
                "best": {"model_path": str(model)},
                "events": [{"event_type": "run_completed"}],
            }
        ],
        [{"role": "user", "text": "Predict churn"}],
    )
    try:
        with zipfile.ZipFile(archive_path) as archive:
            names = set(archive.namelist())
            assert "project.json" in names
            assert "project_brief.json" in names
            assert "chat_history.json" in names
            assert "datasets/dataset-1/churn.csv" in names
            assert "runs/run-123/artifacts/trained_model.pkl" in names
            manifest = json.loads(archive.read("manifest.json"))
            assert len(manifest["included_files"]) == 2
            assert manifest["omitted_files"] == []
    finally:
        archive_path.unlink(missing_ok=True)
