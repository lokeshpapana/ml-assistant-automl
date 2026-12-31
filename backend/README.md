# ML Assistant Backend

FastAPI-based backend for the ML Assistant platform.

## Quick Start

The authenticated interactive workspace starts in deterministic Local mode. Local
training and saved-model prediction need no provider key. For optional cloud
research and chat, configure credentials only on the backend, then select the
provider using the AI status pill and confirm cloud sharing/free-only access.

Use the following server-side configuration names (never put real values in
source, chat, UI fields, or a public repository):

| Provider | Server settings |
| --- | --- |
| Cloudflare | CLOUDFLARE_ACCOUNT_ID, CLOUDFLARE_API_TOKEN, CLOUDFLARE_MODEL |
| Groq | GROQ_API_KEY, GROQ_MODEL (choose a listed free chat model in the UI) |
| NVIDIA NIM | NVIDIA_API_KEY, NVIDIA_MODEL (exactly one of the IDs below) |
| Ollama | OLLAMA_BASE_URL, OLLAMA_MODEL |

NVIDIA model options from the official developer catalog:
- `nvidia/nemotron-3.5-super-vl-120b-a12b` ([advanced research](https://build.nvidia.com/nvidia/nemotron-3.5-super-vl-120b-a12b))
- `nvidia/nemotron-3.5-lightning-30b-a3b` ([lighter](https://build.nvidia.com/nvidia/nemotron-3.5-lightning-30b-a3b))

NVIDIA requests use a fixed HTTPS endpoint, no retries, bounded inputs/output and
no automatic cloud fallback. Provider selection and status alone do not call
hosted providers. The app cannot verify current account quota or prevent billing
if the account is not free-only; confirm that separately before enabling hosted
AI. Prompts, conversation and relevant workspace context may leave the device.
The workspace returns to Local on restart; click Use Local anytime.

### Start the workspace on Windows

Use the existing owner-authenticated loopback launcher, or from a prepared
source directory and environment:

```powershell
$env:HOST = "127.0.0.1"
$env:LLM_PROVIDER = "local"
$env:LLM_FALLBACK_PROVIDER = "none"
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/workspace`. Credentials may come from server-side
environment variables or an untracked `backend/.env`. Do not expose the
loopback-only workspace publicly.

### Prerequisites
- Python 3.11+
- PostgreSQL 16+ with pgvector
- Redis 7+
- Docker (optional, for containerized setup)

### Local Development

1. **Start PostgreSQL and Redis**
   ```bash
   docker-compose up -d
   ```

2. **Create virtual environment and install dependencies**
   ```bash
   cd backend
   python -m venv .venv
   source .venv/bin/activate
   pip install -e ".[dev]"
   ```

3. **Configure environment**
   ```bash
   cp .env.example .env
   # Edit .env with your settings
   ```

4. **Run migrations**
   ```bash
   alembic upgrade head
   ```

5. **Start the server**
   ```bash
   uvicorn main:app --reload --host 0.0.0.0 --port 8000
   ```

6. **Start Celery worker (for async experiments)**
   ```bash
   celery -A backend.tasks worker --loglevel=info --concurrency=2
   ```

7. **Access API docs**
   - Swagger UI: http://localhost:8000/docs
   - ReDoc: http://localhost:8000/redoc

### Docker Compose (Full Stack)
```bash
docker-compose up -d
```
This starts PostgreSQL, Redis, Backend API, and Celery worker.

## Project Structure

```
backend/
├── alembic/           # Database migrations
├── api/               # API routes
│   ├── projects.py    # Project CRUD
│   ├── sessions.py    # Session management
│   ├── datasets.py    # Dataset upload/management
│   ├── experiments.py # Experiment orchestration
│   ├── models.py      # Model registry & comparison
│   └── ml.py          # ML pipeline (profiling, experiments)
├── config/            # Configuration management
├── database/          # Database models & connection
├── tasks/             # Celery tasks for async processing
├── main.py            # FastAPI application entry point
└── pyproject.toml     # Dependencies & tool config
```

## API Endpoints

### Projects
- `POST /projects` - Create project
- `GET /projects` - List projects (paginated)
- `GET /projects/{id}` - Get project
- `GET /projects/{id}/brief` - Read project discovery/readiness status
- `GET /projects/{id}/evaluation` - Read the latest persisted evaluator report
- `POST /projects/{id}/evaluate` - Evaluate the approved brief and latest run
- `GET /projects/{id}/export.zip` - Download project records, datasets, and available run artifacts
- `PATCH /projects/{id}` - Update project
- `DELETE /projects/{id}` - Archive project

Project runs require a chat-based discovery brief covering the goal, data source,
target selection, metric choice, and row limit. The interviewer presents the brief
for confirmation; project-scoped REST and WebSocket starts are rejected until
the current brief revision has been approved. The workspace home page shows any
remaining details, a project evaluator, and the ZIP export. The evaluator runs
after project experiments and on request; it records findings, evidence-based
suggestions, and questions in project memory. It never edits datasets or starts
or resumes training without an explicit user instruction.

The repository also includes the persistent `Project Maintainer` Copilot agent
in `.github/agents/project-maintainer.agent.md`. It handles verified code
defects and asks before consequential or ambiguous changes.

### Sessions
- `POST /sessions?project_id=` - Create session
- `GET /sessions?project_id=` - List sessions
- `GET /sessions/{id}` - Get session
- `PATCH /sessions/{id}` - Update session
- `DELETE /sessions/{id}` - Delete session

### Datasets
- `POST /datasets?project_id=&session_id=` - Upload dataset
- `GET /datasets?project_id=` - List datasets
- `GET /datasets/{id}` - Get dataset
- `DELETE /datasets/{id}` - Delete dataset
- `POST /ml/datasets/{id}/profile` - Profile dataset (async with `async_mode=true`)

### ML Pipeline
- `POST /ml/experiments?project_id=` - Create experiment
- `POST /ml/experiments/{id}/run` - Run experiment (async with `async_mode=true`)
- `GET /ml/experiments/{id}/results` - Get experiment results with model ranking
- `GET /ml/experiments/{id}/best-model` - Get best model from experiment
- `GET /ml/tasks/{task_id}/status` - Check async task status
- `GET /ml/tasks/{task_id}/result` - Get async task result

### Models
- `POST /models?experiment_id=` - Register model
- `GET /models?experiment_id=` - List models
- `GET /models/{id}` - Get model
- `GET /models/experiment/{experiment_id}/comparison` - Compare models
- `DELETE /models/{id}` - Delete model

## Database Schema

- **projects** - Top-level containers for ML work
- **sessions** - Chat/work sessions within a project
- **datasets** - Uploaded data files with profiling info
- **experiments** - ML experiment runs with config & metrics
- **models** - Trained models with hyperparameters & performance

## ML Pipeline Features

- **Dataset Profiling**: Automatic data quality analysis, correlation detection, target analysis
- **Feature Engineering**: Automated preprocessing pipelines (imputation, encoding, scaling, outlier handling)
- **Model Training**: Multiple algorithms (Logistic/Linear Regression, Random Forest, XGBoost, LightGBM, SVM, Neural Networks)
- **Cross-Validation**: Built-in CV for robust model evaluation
- **Model Ranking**: Automatic ranking by primary metric (F1 for classification, R2 for regression)
- **Async Processing**: Celery-based background jobs for long-running experiments

## Testing

```bash
cd backend
pytest tests/ -v
```

From the repository root, the configured test command is
`python -m pytest -q tests`.

## Code Quality

```bash
# Format
ruff format .

# Lint
ruff check .

# Type check
mypy .
```
