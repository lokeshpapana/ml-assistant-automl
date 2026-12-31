#!/bin/sh
# Explicit isolated named-Cloudflare-Access profile; no tunnel or paid plan is created here.
set -eu
cd "$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
: "${AUTOML_CF_PUBLIC_ORIGIN:?Set exact HTTPS hostname of your Cloudflare Access app}"
: "${AUTOML_CF_ACCESS_ISSUER:?Set your Access team issuer HTTPS URL}"
: "${AUTOML_CF_ACCESS_AUD:?Set the application AUD tag}"
: "${AUTOML_CF_OWNER_EMAIL:?Set the one approved owner email}"
: "${AUTOML_CF_DATA_DIR:?Set a dedicated, isolated absolute data directory outside this repository}"
python_bin="${AUTOML_PYTHON:-.venv/bin/python}"
# The environment must be dedicated to this deployment. Do not read a backend .env.
if [ -e backend/.env ] || [ -L backend/.env ]; then
    echo "Refusing deployment checkout containing backend/.env." >&2
    exit 1
fi
export PYTHONDONTWRITEBYTECODE=1
"$python_bin" -B - <<'PY'
from pathlib import Path
import os
from backend.cloudflare_access import access_config
root = Path.cwd().resolve()
raw = Path(os.environ["AUTOML_CF_DATA_DIR"])
if not raw.is_absolute() or raw.is_symlink():
    raise SystemExit("Use a dedicated absolute data directory, not a symlink.")
data = raw.resolve()
if data == root or root in data.parents or data in root.parents:
    raise SystemExit("Data directory must be outside and separate from the source checkout.")
if access_config() is None:
    raise SystemExit("Cloudflare Access configuration not set.")
if data.exists() and (not data.is_dir() or data.stat().st_mode & 0o077):
    raise SystemExit("Data directory must be private (0700).")
PY
umask 077
mkdir -p "$AUTOML_CF_DATA_DIR"
export AUTOML_AUTH_FILE="$AUTOML_CF_DATA_DIR/owner.json"
if [ "${1:-}" = "--setup-auth" ]; then
    exec "$python_bin" -B -m backend.auth --setup
fi
"$python_bin" -B -m backend.auth --check
if [ "${1:-}" = "--check" ]; then
    "$python_bin" -B -c 'import jwt, fastapi, uvicorn, sklearn; print("Cloudflare Access owner profile and dependencies ready")'
    exit
fi
# Don't copy local DB or provider credentials to cloud; consent/provisioning is separate.
export DATABASE_URL="sqlite+aiosqlite:///$AUTOML_CF_DATA_DIR/workspace.db"
export UPLOAD_DIR="$AUTOML_CF_DATA_DIR/uploads"
export AUTOML_OUTPUT_DIR="$AUTOML_CF_DATA_DIR/outputs"
export CENTRAL_STORE_PATH="$AUTOML_CF_DATA_DIR/central.duckdb"
export CENTRAL_STORE_IN_MEMORY=true
export MLFLOW_TRACKING_URI="$AUTOML_CF_DATA_DIR/mlruns"
export LLM_PROVIDER=local LLM_FALLBACK_PROVIDER=none INTELLIGENT_MODE=false DEBUG=false
export CLOUDFLARE_API_TOKEN="" CLOUDFLARE_ACCOUNT_ID="" CLOUDFLARE_MODEL=""
export GROQ_API_KEY="" GROQ_MODEL="" NVIDIA_API_KEY="" NVIDIA_MODEL=""
export GEMINI_API_KEY="" OPENAI_API_KEY="" ANTHROPIC_API_KEY=""
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
port="${AUTOML_CF_PORT:-8876}"
case "$port" in ''|*[!0-9]*) echo "Invalid port" >&2; exit 1;; esac
echo "Owner-only origin on loopback: $port; signed Access assertion and password both required."
exec "$python_bin" -B -m uvicorn backend.main:app --host 127.0.0.1 --port "$port" --workers 1 --no-proxy-headers --no-access-log
