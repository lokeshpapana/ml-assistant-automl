"""Fast offline chat reads and action receipts."""
import asyncio
from uuid import uuid4

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

import backend.database as database
from backend.agents.chat_commands import _command, answer_command
from backend.agents.website_agent import WebsiteAgent, _confirmation
from backend.database.models import Dataset, DatasetStatus, Experiment, ExperimentStatus, Project, Run, Session


def test_commands_are_exact_and_do_not_absorb_training_or_public_research():
    assert _command("Can you list my datasets?") == "datasets"
    assert _command("Show saved run metrics") == "metrics"
    assert _command("Check run status") == "status"
    assert _command("Show dataset profile") == "profile"
    assert _command("Find datasets for: crop disease") is None
    assert _command("Train my uploaded dataset to predict target") is None
    assert _command("List datasets and train a model") is None
    assert _command("How do I upload a dataset?") == "upload"


def test_only_unqualified_affirmations_confirm_stale_action():
    assert _confirmation("yes please") is True
    assert _confirmation("Confirm.") is True
    assert _confirmation("yes but change the target") is None
    assert _confirmation("start another experiment") is None
    assert _confirmation("ok change the metric") is None
    assert _confirmation("Cancel the delete.") is False


def test_project_and_session_scope_without_any_provider(tmp_path, monkeypatch):
    async def scenario():
        engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'db.sqlite'}")
        factory = async_sessionmaker(engine, expire_on_commit=False)
        monkeypatch.setattr(database, "async_session_maker", factory)
        async with engine.begin() as conn:
            await conn.run_sync(database.Base.metadata.create_all)
        pid, sid, other_pid, other_sid = (uuid4() for _ in range(4))
        async with factory() as db:
            db.add_all([Project(id=pid, name="Selected"), Project(id=other_pid, name="Other")])
            await db.flush()
            db.add_all([Session(id=sid, name="Chat", project_id=pid),
                        Session(id=other_sid, name="Other chat", project_id=other_pid)])
            await db.flush()
            data = Dataset(project_id=pid, session_id=sid, name="Fixture.csv", rows=100, columns=2,
                           status=DatasetStatus.READY, original_filename="fixture.csv", file_path="private/path.csv",
                           file_size_bytes=1000, mime_type="text/csv", column_info={"columns":["x","target"]})
            db.add(data)
            db.add(Dataset(project_id=other_pid, session_id=other_sid, name="Not selected.csv", rows=999,
                           columns=7, status=DatasetStatus.READY, original_filename="unrelated.csv",
                           file_path="unrelated.csv", file_size_bytes=1, mime_type="text/csv"))
            await db.flush()
            exp = Experiment(project_id=pid, session_id=sid, dataset_id=data.id, name="Fictional",
                             status=ExperimentStatus.COMPLETED,
                             metrics={"final":{"model":"ridge","metrics":{"mae":1.25,"r2":0.9}}})
            db.add(exp)
            await db.flush()
            db.add(Run(id="run-000000000001", project_id=pid, session_id=sid, status="done",
                       stage="COMPLETED", progress=100, config={"experiment_id":str(exp.id)}))
            await db.commit()

        class NoModel:
            name = "local"
            def __getattr__(self, key):
                raise AssertionError(f"Unexpected provider call {key}")

        agent = WebsiteAgent(NoModel())
        async def ask(message):
            return await agent.respond(message, project_id=str(pid), session_id=str(sid))

        assert "Fixture.csv" in await ask("List datasets")
        assert "Not selected" not in await ask("List datasets")
        profile = await ask("Show dataset profile")
        assert "100 rows" in profile and "x, target" in profile and "private/path" not in profile
        assert "mae: 1.25" in await ask("Show saved run metrics")
        assert "recorded held-out metrics" in (await ask("Show saved run metrics")).lower()
        assert "completed" in (await ask("show run status")).lower()
        assert "Find datasets for" in await ask("help")
        assert "Attach dataset" in await ask("How do I upload a dataset?")
        assert "not available" in await answer_command("List datasets", str(pid), str(other_sid))
        async with factory() as db:
            unrelated = await db.scalar(select(Dataset).where(Dataset.project_id == other_pid))
            unrelated_id = str(unrelated.id)
        monkeypatch.setattr(agent, "_operations", lambda: {
            "dataset": {"method":"GET","path":"/datasets/{dataset_id}","parameters":[]},
            "acquire": {"method":"POST","path":"/ml/dataset-acquisition/acquire","parameters":[]}
        })
        refused = await agent._execute_operation("dataset", {"dataset_id":unrelated_id}, {}, None,
                                                 project_id=str(pid), session_id=str(sid))
        assert "not in the selected project" in refused["error"]
        refused = await agent._execute_operation("acquire", {}, {}, {"local_file_path":"private/path.csv"},
                                                 project_id=str(pid), session_id=str(sid))
        assert "arbitrary filesystem paths" in refused["error"]
        async with factory() as db:
            assert await db.scalar(select(func.count()).select_from(Run)) == 1
            assert await db.scalar(select(func.count()).select_from(Dataset)) == 2
            db.add(Dataset(project_id=pid, session_id=sid, name="PUBLIC SAMPLE ONLY — fixture",
                           rows=100, columns=2, status=DatasetStatus.READY, original_filename="sample.json",
                           file_path="must-not-read.json", file_size_bytes=42, mime_type="application/json",
                           profile={"acquisition":{"sample_only":True,"scope":"partial_nonrandom_sample"}}))
            await db.commit()
        from backend.agents import ml_workflow
        monkeypatch.setattr(ml_workflow, "async_session_maker", factory)
        result = await ask('Train dataset "PUBLIC SAMPLE ONLY — fixture" to predict target using MAE')
        assert "inspection only" in result and "No training started" in result
        async with factory() as db:
            assert await db.scalar(select(func.count()).select_from(Run)) == 1
        await engine.dispose()

    asyncio.run(scenario())


def test_provider_cannot_execute_an_unselected_operation_or_claim_it_succeeded(monkeypatch):
    class WrongModel:
        name = "test"
        calls = 0

        async def chat_with_tools_async(self, messages, tools, **kwargs):
            self.calls += 1
            if self.calls == 1:
                return {"content": "", "tool_calls": [{"name":"call_website_api","id":"1",
                    "arguments":{"operation_id":"delete_project","path_params":{"project_id":"bad"}}}]}
            return {"content": "I deleted the project successfully.", "tool_calls": []}

    agent = WebsiteAgent(WrongModel())
    operations = {
        "rename_model": {"method":"PATCH","path":"/models/{model_id}","summary":"Rename model",
                         "parameters":[],"request_schema":{"properties":{"name":{"type":"string"}}}},
        "delete_project": {"method":"DELETE","path":"/projects/{project_id}","summary":"Delete project",
                           "parameters":[]},
    }
    monkeypatch.setattr(agent, "_operations", lambda: operations)
    monkeypatch.setattr(agent, "_context", lambda *args: {})
    monkeypatch.setattr(agent, "_select_operations", lambda *args: {"rename_model":operations["rename_model"]})

    async def unexpected(*args, **kwargs):
        raise AssertionError("Unsupported operation actually executed")
    monkeypatch.setattr(agent, "_execute_operation", unexpected)
    answer = asyncio.run(agent.respond("Update the model name", project_id=None, session_id=None))
    assert "unselected tool call" in answer
    assert "successfully" not in answer


def test_explicit_project_id_cannot_be_replaced_by_provider(monkeypatch):
    agent = WebsiteAgent(object())
    monkeypatch.setattr(agent, "_operations", lambda: {
        "project": {"method":"GET","path":"/projects/{project_id}","parameters":[]}
    })
    answer = asyncio.run(agent._execute_operation("project", {"project_id":"another"}, {}, None,
                                                 project_id="selected"))
    assert "does not match" in answer["error"]
