# Deployment

## Local development

1. Install Python dependencies from the repository's dependency file.
2. Copy `backend/.env.example` to `backend/.env`; select a free Cloudflare/Groq model or local Ollama model using [LLM_PROVIDER_SETUP.md](LLM_PROVIDER_SETUP.md). Keep `HOST=127.0.0.1` for a local-only server.
3. In PowerShell, start the backend with `$env:HOST = "127.0.0.1"; python run_server.py` or `python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000` from the repository root.
4. Open `http://127.0.0.1:8000/workspace`.

## Hosted backend

Run the FastAPI app behind HTTPS and set the provider credentials as server-side environment secrets. Deploy the existing database and upload/artifact storage to durable services before using multiple replicas. Set the frontend origin in `CORS_ORIGINS`; do not expose provider keys to the browser.

The API currently has no user authentication. The process-local chat rate limiter is useful for a single trusted local instance but is not an identity or a durable public-service quota. Before exposing the API to the public internet, add authentication and a shared rate limiter at the gateway or app layer, restrict CORS to the actual frontend origin, and apply provider spending/quota controls. Do not rely on browser CORS to protect an unauthenticated API.

Cloudflare/Groq free quotas and model access can change. Keep the provider account on a free plan, choose a currently free model, and monitor the provider console. If the account is changed to a paid plan, usage above that plan's included allocation can be billable.
