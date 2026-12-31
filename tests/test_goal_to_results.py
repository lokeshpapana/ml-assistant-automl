import asyncio
import uuid
from pathlib import Path

import httpx
import pandas as pd
from fastapi import FastAPI
from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from backend.agents import ml_workflow as workflow
from backend.agents.website_agent import WebsiteAgent
from backend.api import models, projects, runs
from backend.database import Base, get_async_session
from backend.database.models import Experiment, Model, Project, Run, RunEvent, Session
from ml.dataset_acquisition.sources import CandidateDataset


def test_sentence_expression_goal_to_saved_prediction_and_reconciliation(tmp_path, monkeypatch):
    """Synthetic data and mocked search/LLM; real local training, storage and HTTP routes."""
    async def scenario():
        engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'workflow.db'}")
        factory = async_sessionmaker(engine, expire_on_commit=False)
        monkeypatch.setattr(workflow, "async_session_maker", factory)
        import backend.database
        monkeypatch.setattr(backend.database, "async_session_maker", factory)
        monkeypatch.setattr(workflow.settings, "upload_dir", str(tmp_path / "uploads"))
        monkeypatch.setattr(workflow.settings, "automl_output_dir", str(tmp_path / "outputs"))
        from backend import runlog
        monkeypatch.setattr(runlog, "list_recent_chat", lambda **kwargs: [])
        monkeypatch.setattr(runlog, "get_memory", lambda project_id: {})
        monkeypatch.setattr(runlog, "log_event", lambda *args, **kwargs: None)
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        pid, sid = uuid.uuid4(), uuid.uuid4()
        async with factory() as db:
            db.add(Project(id=pid, name="Sentence Expression Type"))
            await db.flush()
            db.add(Session(id=sid, project_id=pid, name="Regression"))
            await db.commit()
        labels = ["sadness", "joy", "love", "anger", "fear", "surprise"]
        words = ["sad hopeless", "happy joyful", "loving dear", "furious angry", "scared afraid", "shocked amazed"]
        frame = pd.DataFrame({"text": [f"{words[i % 6]} message {i}" for i in range(180)],
                              "label": [labels[i % 6] for i in range(180)]})
        candidate = CandidateDataset(name="dair-ai/emotion", source="huggingface",
            url="https://huggingface.co/datasets/dair-ai/emotion", loader=lambda: (frame, {}))
        monkeypatch.setattr(workflow, "public_huggingface_candidate", lambda _: candidate)

        async def no_bundle(*args):
            return {"datasets": [[], []], "papers": [{"title": "Emotion classification fixture",
                    "url": "https://example.org/paper", "source": "fixture"}]}

        monkeypatch.setattr(workflow, "research_bundle", no_bundle)

        class Offline:
            name = "local"

            def chat_json(self, *args, **kwargs):
                raise AssertionError("This bounded regression should not require an LLM call")

        agent = WebsiteAgent(Offline())
        async def ask(message):
            return await agent.respond(message, project_id=str(pid), session_id=str(sid))

        goal = "Build a Sentence Expression Type emotion classifier, optimize recall above 0.85"
        proposal = await workflow.MLWorkflow(Offline()).plan(goal, str(pid), str(sid))
        assert "Educational and research purposes only" in proposal
        pending = await workflow._state(str(pid), str(sid))
        for question in [
            "Before I confirm, does this dataset include a neutral class? What are the six labels, "
            "how many rows are in each split, and what is the license?",
            "I mean the dair-ai/emotion dataset you just proposed. Does it include neutral? "
            "What are its labels, row counts per split, and license? Please don't run anything yet.",
        ]:
            facts = await ask(question)
            assert "No neutral class" in facts and all(label in facts for label in labels)
            assert "Educational and research purposes only" in facts
            assert "16,000 train, 2,000 validation and 2,000 test" in facts
        assert await workflow._state(str(pid), str(sid)) == pending
        async with factory() as db:
            assert not await db.scalar(select(Experiment))
        assert "Cancelled" in await ask("cancel")
        report = await ask(goal)
        assert "Experiment completed" in report
        assert "Educational and research purposes only" in report
        assert "No neutral class" in report
        assert "sadness, joy, love, anger, fear and surprise" in report
        assert "16,000 train, 2,000 validation and 2,000 test" in report
        assert "https://huggingface.co/datasets/dair-ai/emotion#licensing-information" in report
        assert "https://example.org/paper" in report
        async with factory() as db:
            exp = (await db.execute(select(Experiment))).scalar_one()
            assert exp.status.value == "completed"
            assert len(exp.metrics["trials"]) >= 2
            model = (await db.execute(select(Model).where(Model.model_path.is_not(None)))).scalar_one()
            assert Path(model.model_path).is_file()
            model_id = str(model.id)
            rid = (await db.execute(select(Run))).scalar_one().id

        app = FastAPI()
        app.include_router(models.router)
        app.include_router(runs.router)
        app.include_router(projects.router)

        async def dependency():
            async with factory() as db:
                yield db

        app.dependency_overrides[get_async_session] = dependency
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            listing = (await client.get("/runs", params={"project_id": str(pid)})).json()["runs"]
            assert len(listing) == 1 and listing[0]["run_id"] == rid
            assert listing[0]["best"]["model_id"] == model_id
            assert listing[0]["best"]["metrics"]["macro_recall"] >= 0
            detail = (await client.get(f"/runs/{rid}")).json()
            assert detail["event_count"] >= 2
            diagnostic = (await client.get(f"/runs/{rid}/diagnostics")).json()
            assert diagnostic["evidence_scope"] == "recorded_holdout"
            assert "metrics_recomputed" not in diagnostic
            assert diagnostic["stored_metrics"] == listing[0]["best"]["metrics"]
            research = (await client.get(f"/runs/{rid}/research")).json()["research"]
            assert research[0]["url"] == "https://example.org/paper"
            project_report = (await client.get(f"/projects/{pid}/report")).json()
            assert project_report["dataset"]["license"] == "Educational and research purposes only"
            assert len(project_report["experiments"]) >= 2
            answer = await ask("I checked this project with All statuses and no search filter; Experiments "
                               "and Compare are empty. Can you reconcile that with the run you reported, "
                               "using the actual stored records rather than guessing? Please do not run a new experiment.")
            assert rid in answer and "macro_recall" in answer
            assert "Educational and research purposes only" in await ask("What is the license?")
            prediction = await client.post(f"/models/{model_id}/predict", json={"rows": [{"text": "furious angry"}]})
            assert prediction.status_code == 200
            assert prediction.json()["source"] == "saved_model"
            assert prediction.json()["predictions"][0] in labels
            artifact = await client.get(f"/models/{model_id}/artifact")
            assert artifact.status_code == 200 and len(artifact.content) > 0
            assert (await client.post(f"/models/{model_id}/predict", json={"rows": [{"wrong": "x"}]})).status_code == 422
            answer = await models.predict_project_text(str(pid), 'Use saved linear_svc model to predict "furious angry"')
            assert "Prediction executed" in answer
            assert model_id in await ask('Predict "furious angry"')
            assert model_id in await ask("Use saved linear SVC to classify: furious angry")
            assert "No prediction was made" in await ask('Use saved ridge to predict "furious angry"')
            async with factory() as db:
                assert len((await db.scalars(select(Experiment))).all()) == 1
            await workflow._state(str(pid), str(sid), {})
            assert "No neutral class" in await ask("Which labels did this dataset include?")

            # Simulate an older stored experiment without a run, in this temporary database only.
            async with factory() as db:
                await db.execute(delete(RunEvent).where(RunEvent.run_id == rid))
                await db.execute(delete(Run).where(Run.id == rid))
                await db.commit()
            overview = (await client.get(f"/projects/{pid}/context")).json()
            assert overview["experiments"][0]["run_id"] == rid
            assert overview["best_model"]["model_id"] == model_id
            assert overview["dataset"]["rows"] == 180
            restored = (await client.get("/runs", params={"project_id": str(pid)})).json()["runs"]
            assert restored[0]["best"]["trials"] == exp.metrics["trials"]
            assert len(restored) == 1 and restored[0]["run_id"] == rid
            assert restored[0]["best"]["model_id"] == model_id
            assert len((await client.get("/runs", params={"project_id": str(pid)})).json()["runs"]) == 1
        await engine.dispose()

    asyncio.run(scenario())
