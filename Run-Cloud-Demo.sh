#!/bin/sh
set -eu
cd "$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
if [ ! -x .venv/bin/python ]; then
    echo "Create the local cloud venv and install dependencies first (CLOUD_HANDOFF.md)." >&2
    exit 1
fi
if [ "${1:-}" = "--check" ]; then
    .venv/bin/python -B -c 'import fastapi, uvicorn, sqlalchemy, sklearn, xgboost, lightgbm; print("Cloud demo Python dependencies ready")'
    exit
fi
if [ "${1:-}" = "--setup-auth" ]; then
    exec .venv/bin/python -B -m backend.auth --setup
fi
.venv/bin/python -B -m backend.auth --check
demo_dir="${AUTOML_CLOUD_DEMO_DIR:-$PWD/.cloud_demo_data}"
mkdir -p "$demo_dir"
export DATABASE_URL="sqlite+aiosqlite:///$demo_dir/demo.db"
export UPLOAD_DIR="$demo_dir/uploads"
export AUTOML_OUTPUT_DIR="$demo_dir/outputs"
export CENTRAL_STORE_PATH="$demo_dir/central.duckdb"
export CENTRAL_STORE_IN_MEMORY=true
export MLFLOW_TRACKING_URI="$demo_dir/mlruns"
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export MKL_NUM_THREADS=2
export LLM_PROVIDER=local
export LLM_FALLBACK_PROVIDER=none
export INTELLIGENT_MODE=false
export DEBUG=false
export PYTHONDONTWRITEBYTECODE=1
port="${AUTOML_CLOUD_PORT:-8765}"
echo "Private synthetic demo: http://127.0.0.1:$port/static/workspace.html"
echo "Only loopback access is allowed; no API credentials and no public deployment."
exec .venv/bin/python -B -m uvicorn backend.main:app --host 127.0.0.1 --port "$port"
