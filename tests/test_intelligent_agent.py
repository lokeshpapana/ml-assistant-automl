import json

from backend.agents import intelligent_agent as intelligent_agent_module
from backend.agents.intelligent_agent import IntelligentAgent


def test_assignment_understanding_validates_structured_response(monkeypatch):
    payload = {
        "objective": "Predict renewal",
        "task_type": "classification",
        "target_column": "renewed",
        "success_metric": "recall",
        "target_value": 0.9,
        "strategy": "Compare a baseline and tuned classifiers.",
        "reasoning": "The target is categorical.",
        "warnings": [],
        "questions": [],
    }
    monkeypatch.setattr(
        intelligent_agent_module,
        "get_llm_response",
        lambda **_: json.dumps(payload),
    )

    result = IntelligentAgent().understand_assignment("Predict renewal", {})

    assert result["task_type"] == "classification"
    assert result["target_column"] == "renewed"
    assert result["target_value"] == 0.9


def test_assignment_understanding_uses_clarification_on_malformed_output(monkeypatch):
    monkeypatch.setattr(
        intelligent_agent_module,
        "get_llm_response",
        lambda **_: "not valid JSON",
    )

    result = IntelligentAgent().understand_assignment("Predict renewal", {})

    assert result["objective"] == "Predict renewal"
    assert result["needs_clarification"] is True
    assert result["questions"]


def test_model_suggestion_rejects_model_outside_allowlist(monkeypatch):
    monkeypatch.setattr(
        intelligent_agent_module,
        "get_llm_response",
        lambda **_: json.dumps(
            {
                "recommended_model": "unknown-model",
                "reasoning": "The model suggested this.",
                "hyperparameters": {},
            }
        ),
    )

    result = IntelligentAgent().suggest_next_model([], ["logistic_regression"], {})

    assert result["recommended_model"] == "logistic_regression"
    assert "validated" in result["reasoning"]


def test_feature_suggestions_drop_unknown_dataset_columns(monkeypatch):
    monkeypatch.setattr(
        intelligent_agent_module,
        "get_llm_response",
        lambda **_: json.dumps(
            [
                {
                    "name": "safe_ratio",
                    "operation": "ratio",
                    "columns": ["income", "debt"],
                    "reasoning": "Both columns exist.",
                },
                {
                    "name": "invented_feature",
                    "operation": "ratio",
                    "columns": ["private_unknown_field"],
                    "reasoning": "This column was not supplied.",
                },
            ]
        ),
    )

    result = IntelligentAgent().suggest_feature_engineering(
        {"rows": 100, "columns": ["income", "debt"]}, 0.7, 0.9
    )

    assert result["count"] == 1
    assert result["suggestions"][0]["name"] == "safe_ratio"
