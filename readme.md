# AutoML Workspace

An interactive FastAPI and JavaScript workspace for dataset discovery, AutoML experiments, model results, and project reports. Python owns dataset handling, feature transformations, training, evaluation, and persisted results. The LLM helps interpret requests, select allowlisted website operations, and explain recorded evidence.

## LLM providers

The backend supports free-tier Cloudflare Workers AI and Groq APIs, plus local Ollama and a deterministic offline provider. The app keeps provider credentials on the backend. Cloud models are selected with environment variables so you can verify that a model is free for your account before using it. Local inference stays optional.

See [LLM_PROVIDER_SETUP.md](LLM_PROVIDER_SETUP.md) for provider setup, model catalog links, quota notes, and the exact environment settings. Cloud free tiers have changing quotas; keep the account on a free plan and check the provider console.

## Run locally on Windows

```powershell
Copy-Item backend/.env.example backend/.env
# Edit backend/.env: configure Cloudflare/Groq and a current free model,
# or select the installed local Ollama model.
$env:HOST = "127.0.0.1"
python run_server.py
```

Open [http://127.0.0.1:8000/workspace](http://127.0.0.1:8000/workspace). For direct API startup without the local Ollama warm-up helper:

```powershell
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

The server reads `backend/.env`. Keep keys out of browser code and Git. To use the legacy setup script for Ollama, the Ollama app must be installed separately.

## Tests and latency

```powershell
python -m pytest -q tests
```

Provider tests use mocked responses and make no real cloud requests. For one explicit live latency sample after configuring a provider:

```powershell
python benchmarks/llm_latency.py
```

The benchmark uses the configured account's quota. It reports measured latency; no cloud-versus-local result is claimed until both providers are configured and measured on this computer.

The current local-only sample is recorded in [benchmarks/LLM_LATENCY_RESULTS.md](benchmarks/LLM_LATENCY_RESULTS.md); Cloudflare and Groq were unconfigured during that measurement.

## Deployment

For local settings and current public deployment requirements, see [DEPLOYMENT.md](DEPLOYMENT.md). The API has no authentication yet, so the single-process IP/session limiter is only basic abuse protection and is not sufficient by itself for a public service.
