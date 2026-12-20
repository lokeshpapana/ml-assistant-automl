from contextlib import asynccontextmanager
from pathlib import Path

from backend.api import (
    automl,
    dataset_acquisition,
    datasets,
    experiments,
    imports,
    ml,
    models,
    projects,
    runs,
    sessions,
)
from backend.config import settings
from backend.database import close_db, init_db
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles


@asynccontextmanager
async def lifespan(app: FastAPI):
    await init_db()
    try:
        # Build the live API catalog before the first chat turn, so its first
        # request does not pay OpenAPI generation and operation-index costs.
        agent = automl._get_website_agent()
        agent._operations()
    except Exception as exc:  # noqa: BLE001
        print(f"[WARN] Workspace API catalog warm-up failed: {type(exc).__name__}")
    yield
    from backend.agents.llm import close_llm_clients

    await close_llm_clients()
    await close_db()


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(projects.router)
app.include_router(sessions.router)
app.include_router(datasets.router)
app.include_router(experiments.router)
app.include_router(models.router)
app.include_router(ml.router)
app.include_router(dataset_acquisition.router)
app.include_router(automl.router)
app.include_router(runs.router)
app.include_router(imports.router)

app.mount(
    "/static",
    StaticFiles(directory=Path(__file__).parent / "static"),
    name="static",
)


@app.get("/health")
async def health_check():
    return {"status": "healthy", "version": settings.app_version}


@app.get("/")
async def root():
    """Redirect to the workspace UI."""
    return RedirectResponse(url="/static/workspace.html", status_code=307)
