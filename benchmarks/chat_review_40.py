"""Review forty synthetic chat prompts against the configured workspace agent.

No saved project, session, chat history, or website operation is read or changed.
"""

from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.agents.llm import get_llm
from backend.agents.website_agent import WebsiteAgent
from backend import runlog
import backend.orchestrator as orchestrator


QUESTIONS = [
    "Hi.",
    "What can you help me do in this workspace?",
    "Can you explain what this project is trying to build?",
    "Summarize the current target and success metrics.",
    "Is a dataset attached to the project?",
    "How many rows and columns does the dataset have?",
    "Which columns are in the dataset?",
    "Which emotion labels are we predicting?",
    "What metric and threshold did I set?",
    "When I mentioned F1 earlier, change only the metric to macro F1 at 0.90. Keep the target unchanged.",
    "Actually, I want macro recall at least 0.90. Leave the target alone.",
    "Explain macro recall in plain English.",
    "Can you guarantee at least 0.90 recall on unseen data?",
    "Is 0.90 recall compatible with accuracy above 0.85?",
    "What are the biggest risks in this project?",
    "Suggest two baseline models without starting a run.",
    "Show the experiments we have already run.",
    "What is the latest result?",
    "Compare the existing model results.",
    "What should we do next before training?",
    "Is the project brief ready?",
    "Start the run now.",
    "Cancel that. Do not start any run.",
    "What does the current project status mean?",
    "Which text features should the first model use?",
    "How should we split the data to prevent leakage?",
    "Search papers about text emotion datasets with at least 10,000 examples.",
    "Summarize the dataset sources you found.",
    "No more research. Give me a short local plan.",
    "Please show the project report.",
    "Why can weighted recall differ from macro recall?",
    "Set the target to emotion and do not change anything else.",
    "I said do not change the data or metric.",
    "List datasets available to this project.",
    "I have a file. How do I attach it?",
    "Delete the old dataset.",
    "Cancel the delete.",
    "What settings are missing before a run?",
    "What would starting a run actually do?",
    "Give me a one-sentence summary of the current project state.",
]

PROJECT_ID = "00000000-0000-4000-8000-000000000001"
SESSION_ID = "00000000-0000-4000-8000-000000000002"
HISTORY: list[dict[str, str]] = []
CONTEXT = {
    "project_id": PROJECT_ID,
    "session_id": None,
    "active_run": {
        "state": "IDLE",
        "run_context": {"goal": "Classify short text into eight emotions"},
        "dataset": {"name": "synthetic_emotions.csv", "rows": 12000, "columns": ["text", "emotion"]},
    },
    "project_memory": {
        "goal": "Classify short text into eight emotions",
        "task_type": "classification",
        "target": "emotion",
        "constraints": {
            "min_rows": 10000,
            "classes": ["happy", "sad", "angry", "fear", "surprise", "disgust", "joy", "neutral"],
            "macro_recall_min": 0.90,
            "accuracy_min": 0.85,
        },
        "project_brief": {
            "goal": "Text emotion classification",
            "target": "emotion",
            "metric": "macro_recall",
            "threshold": 0.90,
        },
        "dataset": {
            "name": "synthetic_emotions.csv",
            "rows": 12000,
            "columns": ["text", "emotion"],
            "classes": ["happy", "sad", "angry", "fear", "surprise", "disgust", "joy", "neutral"],
        },
    },
    "dataset": {
        "name": "synthetic_emotions.csv",
        "rows": 12000,
        "columns": ["text", "emotion"],
        "classes": ["happy", "sad", "angry", "fear", "surprise", "disgust", "joy", "neutral"],
    },
    "experiments": [
        {"name": "tfidf_logreg_v1", "status": "completed", "metrics": {"macro_recall": 0.84, "accuracy": 0.82}},
        {"name": "linear_svm_v1", "status": "completed", "metrics": {"macro_recall": 0.87, "accuracy": 0.84}},
    ],
}


async def mock_operation(agent: WebsiteAgent, operation_id: str, path_params, query, body, **kwargs) -> dict:
    path = agent._operations().get(operation_id, {}).get("path", "")
    if "/datasets" in path:
        data = {"items": [{"name": "synthetic_emotions.csv", "rows": 12000, "columns": ["text", "emotion"]}], "total": 1}
    elif "/experiments" in path:
        data = {"items": CONTEXT["experiments"], "total": 2}
    elif "/models" in path:
        data = {"items": CONTEXT["experiments"], "total": 2}
    elif "papers" in path:
        data = {"items": [{"title": "Synthetic test fixture, not a real paper", "year": 2024}], "total": 1}
    elif "/report" in path:
        data = {"project": "Text Emotion Classifier", "best_model": "linear_svm_v1", "macro_recall": 0.87, "accuracy": 0.84}
    else:
        data = {
            "project": "Text Emotion Classifier",
            "goal": "Classify short text into eight emotions",
            "target": "emotion",
            "metric": "macro recall",
            "threshold": 0.90,
            "rows": 12000,
            "columns": ["text", "emotion"],
            "status": "discovery",
            "synthetic": True,
        }
    if isinstance(body, dict) and ("target_column" in body or "metric" in body):
        brief = CONTEXT["project_memory"]["project_brief"]
        if "target_column" in body:
            brief["target"] = body["target_column"]
        if "metric" in body:
            brief["metric"] = body["metric"]
        if "threshold" in body:
            brief["threshold"] = body["threshold"]
    return {"status_code": 200, "data": data}


async def main() -> None:
    if len(QUESTIONS) != 40:
        raise ValueError("The review must contain exactly forty prompts.")

    # Keep project/session memory synthetic, with no database history reads.
    runlog.list_recent_chat = lambda **kwargs: list(HISTORY[-12:])
    runlog.list_chat = lambda **kwargs: list(HISTORY)
    orchestrator.get_orchestrator = lambda: SimpleNamespace(upload_path=None)
    llm = get_llm()
    results = []
    agent = WebsiteAgent(llm)
    agent._context = lambda project_id, session_id: dict(CONTEXT)
    agent._execute_operation = lambda operation_id, path_params, query, body, **kwargs: mock_operation(
        agent, operation_id, path_params, query, body, **kwargs
    )

    for number, question in enumerate(QUESTIONS, 1):
        HISTORY.append({"role": "user", "text": question})
        started = time.perf_counter()
        try:
            answer = await agent.respond(question, project_id=PROJECT_ID, session_id=SESSION_ID)
        except Exception as exc:  # Keep auditing after a bad model turn.
            answer = f"HARNESS ERROR {type(exc).__name__}: {exc}"
        HISTORY.append({"role": "agent", "text": answer})
        row = {"index": number, "question": question, "answer": answer, "seconds": round(time.perf_counter() - started, 2)}
        results.append(row)
        print(f"{number:02} {row['seconds']:5.1f}s Q {question}\n   A {answer.replace(chr(10), ' | ')}", flush=True)
        if number % 5 == 0:
            print(f"CHECKPOINT {number}/40", flush=True)

    destination = Path("benchmarks/chat_review_40_results.json")
    destination.write_text(
        json.dumps(
            {
                "scope": "synthetic project only; no saved history or live website operations",
                "questions": results,
                "provider_status": llm.status(check_health=False),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"SAVED {destination.resolve()}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
