import asyncio
import uuid
from pathlib import Path

import pandas as pd
import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from backend.agents import ml_workflow as workflow
from backend.database import Base
from backend.database.models import Dataset, Experiment, ExperimentStatus, Model, Project, Session
from ml.dataset_acquisition.sources import CandidateDataset


class DecisionModel:
    def chat_json(self, messages, schema, **kwargs):
        if schema is workflow.ResearchPlan:
            return schema(objective="Classify text sentiment", task="classification", metric="macro_f1",
                          threshold=0.9, search_queries=["sentiment"], paper_query="sentiment classification",
                          min_rows=50, use_existing=False, rationale="Find labeled text.")
        if schema is workflow.CandidateChoice:
            return schema(index=0, rationale="The dataset has labeled text.")
        if schema is workflow.PaperSelection:
            return schema(indices=[0], rationale="The paper matches the task.")
        if schema is workflow.ExperimentPlan:
            return schema(target="label", features=["text"], metric="macro_f1", model="logistic_regression",
                          rationale="Use a linear text baseline.")
        if schema is workflow.Review:
            return schema(next_model="linear_svc" if '"linear_svc"' not in messages[-1]["content"].split('"trials"')[-1].split('"models"')[0] else None,
                          rationale="Compare another linear model.")
        raise AssertionError(schema)


@pytest.mark.parametrize("transport", ["direct", "mcp"])
def test_research_approval_runs_real_trials_and_saves_results(tmp_path, monkeypatch, transport):
    async def scenario():
        engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'test.db'}")
        factory = async_sessionmaker(engine, expire_on_commit=False)
        monkeypatch.setattr(workflow, "async_session_maker", factory)
        monkeypatch.setattr(workflow.settings, "upload_dir", str(tmp_path / "uploads"))
        monkeypatch.setattr(workflow.settings, "automl_output_dir", str(tmp_path / "outputs"))
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        project_id, session_id = uuid.uuid4(), uuid.uuid4()
        async with factory() as db:
            db.add(Project(id=project_id, name="Test"))
            await db.flush()
            db.add(Session(id=session_id, project_id=project_id, name="Chat"))
            await db.commit()
        frame = pd.DataFrame({"text": [f"{'excellent happy' if i % 2 else 'terrible sad'} sample number {i} with enough words for text" for i in range(120)],
                              "label": ["positive" if i % 2 else "negative" for i in range(120)]})
        candidate = CandidateDataset(name="Public sentiment", source="fixture", url="https://example.org/data",
                                     loader=lambda: (frame, {}))
        async def search(*args):
            return [candidate]
        async def no_mcp(*args):
            return None
        async def mcp_bundle(*args):
            return {"papers": [{"title": "Paper", "url": "https://example.org/paper"}],
                    "datasets": [[candidate.to_summary()]]}
        monkeypatch.setattr(workflow, "research_bundle", mcp_bundle if transport == "mcp" else no_mcp)
        monkeypatch.setattr(workflow, "candidate_from_summary", lambda summary: candidate)
        monkeypatch.setattr(workflow, "_search", search)
        monkeypatch.setattr(workflow, "search_papers", lambda *args: [{"title": "Paper", "url": "https://example.org/paper"}])
        from backend import runlog
        monkeypatch.setattr(runlog, "list_recent_chat", lambda **kwargs: [])
        monkeypatch.setattr(runlog, "get_memory", lambda project_id: {})
        agent = workflow.MLWorkflow(DecisionModel())
        pid, sid = str(project_id), str(session_id)
        proposal = await agent.plan("Classify sentiment with macro F1 >= 0.9", pid, sid)
        assert "confirm" in proposal and "macro_f1" in proposal
        assert ("Research access MCP" if transport == "mcp" else "Research access direct APIs") in proposal
        async with factory() as db:
            assert not (await db.execute(select(Experiment))).scalars().all()
            assert not (await db.execute(select(Dataset))).scalars().all()
        assert await agent.decide("yes but wait", pid, sid) is None
        report = await agent.decide("confirm", pid, sid)
        assert "held-out" in report and "Experiment completed" in report
        assert await agent.decide("confirm", pid, sid) is None
        async with factory() as db:
            experiment = (await db.execute(select(Experiment))).scalar_one()
            assert experiment.status == ExperimentStatus.COMPLETED
            assert len(experiment.metrics["trials"]) == 2
            assert len((await db.execute(select(Model))).scalars().all()) == 2
            assert Path(experiment.config["artifact"]).is_file()
        await engine.dispose()
    asyncio.run(scenario())


def test_changed_dataset_is_not_run(tmp_path, monkeypatch):
    async def scenario():
        engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'test.db'}")
        factory = async_sessionmaker(engine, expire_on_commit=False)
        monkeypatch.setattr(workflow, "async_session_maker", factory)
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        pid, sid = uuid.uuid4(), uuid.uuid4()
        async with factory() as db:
            db.add(Project(id=pid, name="Test"))
            await db.flush()
            db.add(Session(id=sid, project_id=pid, name="Chat"))
            await db.commit()
        path = tmp_path / "data.csv"
        path.write_text("x,y\n1,2\n", encoding="utf-8")
        await workflow._state(str(pid), str(sid), {"status": "awaiting_approval", "path": str(path), "fingerprint": "old"})
        result = await workflow.MLWorkflow(DecisionModel()).decide("confirm", str(pid), str(sid))
        assert "changed" in result
        async with factory() as db:
            assert not (await db.execute(select(Experiment))).scalars().all()
        await engine.dispose()
    asyncio.run(scenario())


def test_chat_routes_autonomous_request_to_workflow(monkeypatch):
    from backend.agents.website_agent import WebsiteAgent
    from backend import runlog

    class ChatModel:
        name = "test"

        async def chat_with_tools_async(self, messages, tools, **kwargs):
            assert any(t["function"]["name"] == "manage_ml_workflow" for t in tools)
            return {"content": "", "tool_calls": [{"id": "1", "name": "manage_ml_workflow",
                    "arguments": {"action": "plan", "objective": "Classify text emotions"}}]}

    async def execute_goal(self, goal, project_id, session_id, progress=None):
        assert "Find data and train a model" in goal
        return "Experiment completed."

    monkeypatch.setattr(workflow.MLWorkflow, "execute_goal", execute_goal)
    monkeypatch.setattr(runlog, "list_recent_chat", lambda **kwargs: [])
    agent = WebsiteAgent(ChatModel())
    monkeypatch.setattr(agent, "_operations", lambda: {})
    monkeypatch.setattr(agent, "_context", lambda *args: {})
    result = asyncio.run(agent.respond("Find data and train a model", project_id=str(uuid.uuid4()),
                                       session_id=str(uuid.uuid4())))
    assert "completed" in result


def test_advice_does_not_trigger_execution():
    from backend.agents.website_agent import _requests_ml_workflow

    assert not _requests_ml_workflow("How do I find a dataset and train a model?")
    assert not _requests_ml_workflow("Explain how to build a model")
    assert not _requests_ml_workflow("Find a dataset without training a model")
    assert not _requests_ml_workflow("Please explain how to research and train a model")
    assert _requests_ml_workflow("My goal is to predict the energy usage of a building")
    assert _requests_ml_workflow("Research and train for this project")
    assert _requests_ml_workflow("I plan to make a text based expression detection model trained on "
                                 "10000 lines, do some research and get recall above 0.9")


def test_multilabel_text_evaluation_and_artifact(tmp_path):
    import joblib

    rows = [{"text": f"{'happy joyful' if i % 2 else 'sad unhappy'} sample {i}",
             "labels": str(["joy", "surprise"] if i % 3 else ["sadness"])} for i in range(120)]
    path = tmp_path / "multi.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    spec = {"features": ["text"], "label_mode": "multilabel", "split": "random"}
    result = workflow._train(str(path), "labels", "classification", "linear_svc", spec=spec)
    assert 0 <= result["metrics"]["macro_f1"] <= 1
    artifact = tmp_path / "model.joblib"
    workflow._train(str(path), "labels", "classification", "linear_svc", str(artifact), spec)
    saved = joblib.load(artifact)
    assert saved["classes"] == ["joy", "sadness", "surprise"]
    assert saved["pipeline"].predict(pd.DataFrame({"text": ["happy joyful"]})).shape == (1, 3)


def test_group_and_time_splits_keep_boundaries(tmp_path):
    frame = pd.DataFrame({"value": range(120), "group": [i // 3 for i in range(120)],
                          "date": pd.date_range("2024-01-01", periods=120), "label": [i % 2 for i in range(120)]})
    path = tmp_path / "boundaries.csv"
    frame.to_csv(path, index=False)
    for split, column in (("group", "group"), ("time", "date")):
        train, val, test, *_ = workflow._split(str(path), "label", "classification",
            {"features": ["value"], "split": split, "split_column": column})
        a, b, c = (set(frame.loc[x.index, column]) for x in (train, val, test))
        assert not (a & b or a & c or b & c)
        if split == "time":
            assert max(a) < min(b) and max(b) < min(c)


def test_mcp_gateway_roundtrip_and_public_reference():
    from backend.research.mcp_client import research_bundle
    from ml.dataset_acquisition.sources import candidate_from_summary

    assert asyncio.run(research_bundle([], "", "classification")) == {"papers": [], "datasets": []}
    candidate = candidate_from_summary({"name": "dair-ai/emotion", "source": "huggingface",
                                        "url": "https://huggingface.co/datasets/dair-ai/emotion"})
    assert candidate.loader and candidate.name == "dair-ai/emotion"
