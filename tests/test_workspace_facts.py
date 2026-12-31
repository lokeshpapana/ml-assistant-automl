"""Local regression tests for the two read-only follow-ups in project chat."""
import asyncio
from uuid import uuid4

from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

import backend.database as database
from backend.agents.website_agent import WebsiteAgent
from backend.database.models import Dataset, Experiment, ExperimentStatus, Project, Run, Session
from backend.workflow_runs import reconcile_workflow_runs


def test_unregistered_proposal_and_completed_run_need_no_network(tmp_path, monkeypatch):
    async def scenario():
        engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'facts.db'}")
        factory = async_sessionmaker(engine, expire_on_commit=False)
        monkeypatch.setattr(database, "async_session_maker", factory)
        async with engine.begin() as conn:
            await conn.run_sync(database.Base.metadata.create_all)
        pid, sid = uuid4(), uuid4()
        proposal = {"status": "awaiting_approval", "rows": 16000,
                    "dataset": {"name": "dair-ai/emotion", "license": "other"}}
        async with factory() as db:
            db.add(Project(id=pid, name="Sentence Expression Type"))
            await db.flush()
            db.add(Session(id=sid, project_id=pid, name="Chat", metadata_={"ml_workflow": proposal}))
            await db.commit()

        agent = WebsiteAgent(object())
        def unexpected(*args, **kwargs):
            raise AssertionError("A recorded fact should not require tool selection")
        monkeypatch.setattr(agent, "_operations", unexpected)

        async def ask(text):
            return await agent.respond(text, project_id=str(pid), session_id=str(sid))

        facts = await ask("Before I confirm, does this dataset include neutral? List the splits and license.")
        assert "awaiting approval" in await ask("Explain my project")
        assert "Educational and research purposes only" in facts and "No neutral class" in facts
        assert "16,000 train, 2,000 validation and 2,000 test" in facts
        async with factory() as db:
            assert await db.scalar(select(Dataset)) is None
            session = await db.get(Session, sid)
            assert session.metadata_["ml_workflow"] == proposal
            session.metadata_ = {}
            data = Dataset(project_id=pid, session_id=sid, name="Other dataset", rows=123,
                           original_filename="other.csv", file_path="other.csv", file_size_bytes=123,
                           mime_type="text/csv", profile={"source": {"license": "Fixture only"}})
            db.add(data)
            await db.flush()
            db.add(Experiment(project_id=pid, session_id=sid, dataset_id=data.id, name="Fixture",
                              status=ExperimentStatus.COMPLETED,
                              config={"plan": {}, "experiment": {}, "metric": "mae"},
                              metrics={"final": {"model": "ridge", "metrics": {"mae": 1.25}}}))
            await db.commit()
        saved = await ask("What is the license and row count?")
        assert "123" in saved and "Fixture only" in saved and "emotion" not in saved
        assert "no linked run" in await ask("Where is my saved experiment?")
        async with factory() as db:
            assert await db.scalar(select(Run)) is None
            assert await reconcile_workflow_runs(db, pid) == 1
            assert await reconcile_workflow_runs(db, pid) == 0
        answer = await ask("Experiments and Compare are empty. Can you reconcile that with the saved run?")
        assert "mae 1.2500" in answer and f"#/projects/{pid}/runs/run-" in answer
        summary = await ask("hi explain me th e project")
        assert "Sentence Expression Type" in summary and "Other dataset" in summary
        assert "mae 1.2500" in summary and "ridge" in summary
        assert "No neutral class" not in summary
        await engine.dispose()

    asyncio.run(scenario())
