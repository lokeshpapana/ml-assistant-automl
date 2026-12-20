from backend.agents.project_evaluator import ProjectEvaluatorAgent

_APPROVED_MEMORY = {
    "project_brief": {
        "fields": {},
        "missing": [],
        "ready": True,
        "approved": True,
        "revision": 1,
        "approved_revision": 1,
    }
}


def test_evaluator_asks_for_missing_project_details():
    report = ProjectEvaluatorAgent().evaluate({}, [])

    assert report["status"] == "needs_input"
    assert report["findings"][0]["title"] == "Project details are missing"
    assert report["questions"]
    assert "does not edit datasets" in report["autonomy_note"]


def test_evaluator_suggests_start_without_starting_it():
    report = ProjectEvaluatorAgent().evaluate(_APPROVED_MEMORY, [])

    assert report["status"] == "ready"
    assert report["questions"] == ["Would you like to start the approved experiment?"]
    assert "start/resume training" in report["autonomy_note"]


def test_evaluator_uses_failure_evidence_and_requests_review():
    report = ProjectEvaluatorAgent().evaluate(
        _APPROVED_MEMORY,
        [{"run_id": "run-failed", "status": "failed", "error": None}],
        [{"event_type": "run_failed", "message": "Column target is missing"}],
    )

    assert report["status"] == "attention"
    assert report["run_id"] == "run-failed"
    assert "Column target is missing" in report["findings"][0]["detail"]
    assert report["questions"]


def test_evaluator_suggests_a_data_fix_for_too_few_labeled_rows():
    report = ProjectEvaluatorAgent().evaluate(
        _APPROVED_MEMORY,
        [
            {
                "run_id": "run-small",
                "status": "failed",
                "error": "ValueError: Dataset too small after dropping missing targets",
            }
        ],
    )

    assert "larger labeled dataset" in report["suggestions"][0]
    assert "upload a larger" in report["questions"][0]


def test_evaluator_compares_completed_metric_to_the_approved_target():
    run = {
        "run_id": "run-done",
        "status": "done",
        "config": {"metric": "accuracy", "target_value": 0.9, "direction": "maximize"},
        "best": {"target_metric": 0.91},
    }

    report = ProjectEvaluatorAgent().evaluate(_APPROVED_MEMORY, [run])

    assert report["status"] == "healthy"
    assert "met the approved success target" in report["summary"]

    run["best"]["target_metric"] = 0.72
    report = ProjectEvaluatorAgent().evaluate(_APPROVED_MEMORY, [run])
    assert report["status"] == "attention"
    assert report["questions"]
