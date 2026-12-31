"""Test isolation.

The dev server, the DuckDB central store and ``./mlruns`` are all shared, cwd
relative artifacts. Tests therefore run against throwaway locations so they
never touch developer data and never contend for locks with a running server.
Environment is set BEFORE any backend module is imported, because settings are
read at import time.
"""

import os
import tempfile
from pathlib import Path

_TMP = Path(tempfile.mkdtemp(prefix="mlassist-tests-"))
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
os.environ["DATABASE_URL"] = f"sqlite+aiosqlite:///{_TMP / 'test.db'}"
os.environ["AUTOML_OUTPUT_DIR"] = str(_TMP / "automl_outputs")
os.environ["CENTRAL_STORE_PATH"] = str(_TMP / "central_store.duckdb")
os.environ["CENTRAL_STORE_IN_MEMORY"] = "true"
os.environ["MLFLOW_TRACKING_URI"] = str(_TMP / "mlruns")
os.environ["UPLOAD_DIR"] = str(_TMP / "uploads")
os.environ["LLM_PROVIDER"] = "local"
os.environ["INTELLIGENT_MODE"] = "false"
os.environ["ENABLE_OFFLINE_PAPER_BANK"] = "true"

Path(os.environ["UPLOAD_DIR"]).mkdir(parents=True, exist_ok=True)
Path(os.environ["AUTOML_OUTPUT_DIR"]).mkdir(parents=True, exist_ok=True)

# Create the schema for the throwaway DB up front. ASGITransport does not run
# the app lifespan, so `init_db()` would otherwise only happen when a test
# happens to exercise it (and any single-test run would fail on missing tables).
# Importing the app first is required: Base.metadata is only populated once the
# model modules are imported.
import asyncio  # noqa: E402

import backend.main  # noqa: E402,F401  (registers every model on Base.metadata)
from backend.database import close_db, init_db  # noqa: E402


async def _create_schema() -> None:
    await init_db()
    await close_db()


asyncio.run(_create_schema())


import time  # noqa: E402

import pytest  # noqa: E402


def approve_project_brief_for_test(project_id, config):
    from backend import runlog
    from backend.agents.common import Requirements, parse_target_spec
    from backend.project_planning import build_project_brief

    metric_text = config.get("metric", "accuracy >= 0.85")
    spec = parse_target_spec(metric_text)
    req = Requirements(
        goal=config["goal"],
        target_column=config.get("target_column"),
        task_type=config.get("task_type", "auto"),
        metric_expr=metric_text,
        metric=spec.metric,
        target_value=spec.value,
        direction=spec.direction,
        max_rows=config.get("max_rows", 50_000),
        dataset_source=config.get("dataset_source", "synthetic"),
        dataset_path=config.get("dataset_path", ""),
        dataset_query=config.get("dataset_query", ""),
        max_iterations=config.get("max_iterations", 12),
        feature_engineering_every_n=config.get("feature_engineering_every_n", 2),
    )
    req.confirm = True
    req.meta.update(
        {
            "metric_explicit": True,
            "source_explicit": True,
            "target_explicit": bool(req.target_column),
            "rows_explicit": True,
        }
    )
    brief = build_project_brief(req)
    runlog.remember(project_id, "project_brief", brief)
    runlog.remember(
        project_id,
        "interview_state",
        {"fields": req.to_dict(), "meta": req.meta, "awaiting": "confirm"},
    )


@pytest.fixture(autouse=True)
def _quiesce_orchestrator():
    """Leave the singleton orchestrator idle between tests.

    The orchestrator is process-wide with one worker thread, so a test that
    leaves a run in flight makes the next test observe a ``busy`` engine and a
    stale interview (the classic source of order-dependent test failures).
    """
    from backend.orchestrator import get_orchestrator

    orch = get_orchestrator()
    if orch.state in ("TRAINING", "RESEARCH", "DATA_FETCH", "STARTING"):
        orch.request_stop("test-teardown")
        deadline = time.time() + 120
        while time.time() < deadline:
            if orch.state not in ("TRAINING", "RESEARCH", "DATA_FETCH", "STARTING"):
                break
            time.sleep(0.2)
    orch.interviewer.reset()
    orch._interview_project_id = None
    yield


# HTTP regression clients use a real, disposable owner login rather than bypassing auth.
import secrets
from contextlib import asynccontextmanager, contextmanager
from backend.auth import write_credential
from fastapi.testclient import TestClient
from httpx import ASGITransport, AsyncClient

TEST_ORIGIN = "http://127.0.0.1"
TEST_PASSWORD = secrets.token_urlsafe(24)
os.environ["AUTOML_AUTH_FILE"] = str(_TMP / "owner-auth.json")
write_credential(Path(os.environ["AUTOML_AUTH_FILE"]), TEST_PASSWORD)


@asynccontextmanager
async def authenticated_async_client(app):
    async with AsyncClient(transport=ASGITransport(app=app, client=("127.0.0.1", 50000)),
                           base_url=TEST_ORIGIN, headers={"origin": TEST_ORIGIN}) as client:
        response = await client.post("/auth/login", data={"password": TEST_PASSWORD})
        assert response.status_code == 303
        yield client


@contextmanager
def authenticated_test_client(app):
    with TestClient(app, base_url=TEST_ORIGIN, client=("127.0.0.1", 50000),
                    headers={"origin": TEST_ORIGIN}) as client:
        response = client.post("/auth/login", data={"password": TEST_PASSWORD}, follow_redirects=False)
        assert response.status_code == 303
        yield client
