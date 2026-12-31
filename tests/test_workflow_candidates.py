"""Simulated public discovery and planner, real local regression and persistence."""
import asyncio
import uuid

import pandas as pd
import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

import backend.database as database
from backend import runlog
from backend.agents import ml_workflow as wf
from backend.agents.website_agent import WebsiteAgent
from backend.database.models import Dataset, Experiment, Project, Run, Session
from ml.dataset_acquisition.sources import CandidateDataset, search_openml


def test_catalog_empty_frame_and_name_variants(monkeypatch):
    import openml

    def listing(**kw):
        if kw["data_name"] == "energy_demand":
            return pd.DataFrame([{"did": 17, "name": "energy_demand", "License": None}])
        return pd.DataFrame()

    monkeypatch.setattr(openml.datasets, "list_datasets", listing)
    assert search_openml("missing") == []
    found = search_openml("energy demand")
    assert len(found) == 1 and found[0].license is None


@pytest.mark.parametrize("mode", ["next", "retry", "exhausted"])
def test_unsuitable_data_is_not_a_question_for_the_user(tmp_path, monkeypatch, mode):
    async def scenario():
        engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'test.db'}")
        factory = async_sessionmaker(engine, expire_on_commit=False)
        monkeypatch.setattr(database, "async_session_maker", factory)
        monkeypatch.setattr(wf, "async_session_maker", factory)
        monkeypatch.setattr(wf.settings, "upload_dir", str(tmp_path / "uploads"))
        monkeypatch.setattr(wf.settings, "automl_output_dir", str(tmp_path / "outputs"))
        monkeypatch.setattr(runlog, "list_recent_chat", lambda **kwargs: [])
        monkeypatch.setattr(runlog, "get_memory", lambda pid: {})
        async with engine.begin() as conn:
            await conn.run_sync(database.Base.metadata.create_all)
        pid, sid = uuid.uuid4(), uuid.uuid4()
        async with factory() as db:
            db.add(Project(id=pid, name="Demand", description="Predict energy demand from temperature using MAE."))
            await db.flush()
            db.add(Session(id=sid, project_id=pid, name="Test"))
            await db.commit()
        frame = pd.DataFrame({"temperature": range(120), "demand": [i * 2 for i in range(120)]})
        bad = CandidateDataset(name="Unrelated", source="fixture",
                               loader=lambda: (frame.rename(columns={"demand": "wind"}), {}))
        good = CandidateDataset(name="Meter", source="fixture", url="https://example.org/meter",
                                loader=lambda: (frame, {"license": "Fixture only"}))
        queries = []

        async def search(query, task):
            queries.append(query)
            if query == "energy":
                return [bad, good] if mode == "next" else [bad]
            return [bad] if mode == "exhausted" else [bad, good]

        async def no_gateway(*args):
            return None

        monkeypatch.setattr(wf, "research_bundle", no_gateway)
        monkeypatch.setattr(wf, "_search", search)
        monkeypatch.setattr(wf, "search_papers", lambda *args: [])

        class Planner:
            def chat_json(self, messages, schema, **kwargs):
                if schema is wf.ResearchPlan:
                    assert "Predict energy demand" in messages[-1]["content"]
                    return schema(objective="Demand", task="regression", metric="mae",
                                  search_queries=["energy"], paper_query="energy", rationale="Measured data")
                if schema is wf.SearchRetry:
                    return schema(queries=["meter"], rationale="Try a catalog synonym")
                if schema is wf.CandidateChoice:
                    return schema(index=0, rationale="Check the columns")
                if schema is wf.ExperimentPlan:
                    missing = '"wind"' in messages[-1]["content"]
                    return schema(target=None if missing else "demand", features=["temperature"],
                                  metric="mae", model="ridge", rationale="Linear baseline",
                                  question="Which target?" if missing else None)
                if schema is wf.Review:
                    return schema(rationale="Enough trials")
                raise AssertionError(schema)

        result = await WebsiteAgent(Planner()).respond("Research and train for this project",
                                                       project_id=str(pid), session_id=str(sid))
        state = await wf._state(str(pid), str(sid))
        assert "Which target?" not in result
        assert queries == (["energy"] if mode == "next" else ["energy", "meter"])
        async with factory() as db:
            if mode == "exhausted":
                assert "No training was started" in result and state["status"] == "failed"
                assert not await db.scalar(select(Experiment))
                assert not await db.scalar(select(Dataset))
            else:
                assert state["status"] == "completed" and len(state["rejected"]) == 1
                assert "Fixture only" in result and "https://example.org/meter" in result
                assert "No relevant literature" in result
                assert (await db.execute(select(Dataset))).scalar_one().name == "Meter"
                run = (await db.execute(select(Run))).scalar_one()
                assert run.status == "done" and run.best["metrics"]["mae"] >= 0
        await engine.dispose()

    asyncio.run(scenario())
