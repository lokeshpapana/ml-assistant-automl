# LLM Provider and Agent Audit

Audit date: 2026-12-18
Repository: `ml-assistant-automl-project`

## Existing application path

- The browser UI is a static HTML/CSS/JavaScript workspace served by FastAPI. Its project chat sends messages through `/api/chat` (HTTP fallback) or `/ws/automl` (progress, streaming deltas, and final answer).
- Both chat routes call `WebsiteAgent`. It builds a bounded conversation from the session log, selects a small allowlisted subset of website API operations, performs backend operations, and asks the configured LLM to explain results. Destructive changes, project approval, and training retain deterministic confirmation gates.
- The central `get_llm()` factory chooses one configured provider and optional fallback. `BaseLLM` exposes sync/async text and tool chat, schema-validated JSON, availability/status, token/temperature/timeout controls, and a normalized tool-result shape.
- AutoML dataset acquisition, validation, feature execution, training, evaluation, checkpoints, model files, and reports remain Python-owned. Run paths include the in-memory orchestrator and the persistent Celery path; neither training path is replaced with LLM output.
- The backend has no user authentication. The chat limiter is process-local and currently keys by client IP (with project/session scope when no IP is available); it does not replace authentication or a shared limiter on a public multi-worker service.

## Provider state

| Provider | Status | Configuration / behavior |
| --- | --- | --- |
| Cloudflare Workers AI | Implemented | Account-scoped OpenAI-compatible Chat Completions, backend bearer token, env-selected model, async requests, SSE callback, request/usage latency metadata, health status, capped retry and capacity fast-fail. |
| Groq | Implemented | OpenAI-compatible Chat Completions, backend API key, env-selected model, async requests, SSE callback, usage/latency metadata, cached health status and provider rate-limit handling. |
| Ollama | Preserved | Existing local HTTP chat and local model; async-compatible interface, cached reachability and streaming callback. |
| Local placeholder | Preserved | Deterministic offline response for explicit testing; never claims that a language-model inference occurred. |
| OpenAI / Anthropic / Gemini | Disabled in app factory | The application accepts only Cloudflare, Groq, Ollama, and local provider names. Paid cloud credentials are not part of the app configuration or frontend. |

Model IDs are deliberately not defaulted for Cloudflare or Groq. The selected account must choose a model from the live free catalog. Cloudflare documents a Free allocation of 10,000 Neurons per day; model availability and whether an account plan can incur charges must be checked in its console. Groq model availability and rate limits vary by model/account.

## Agent-by-agent execution audit

| Agent / component | Actual responsibility | LLM integration decision |
| --- | --- | --- |
| `WebsiteAgent` | User-facing project chat, allowlisted website operations, tool approval, result explanations | Uses `get_llm()` async text/tool calls; can forward deltas; does not re-run generated actions after a provider fallback. |
| `IntelligentInterviewerAgent` | Conversational requirement gathering in intelligent mode | Uses shared `get_llm()`; deterministic extraction and requirements validation remain authoritative; rule fallback handles provider errors. |
| `InterviewerAgent` | Normal project requirements state machine and confirmation gate | Intentionally deterministic; no hidden provider call. It parses user input, dataset facts, and consent. Assistant phrasing is a separate shared-provider call. |
| `AssistantAgent` | Conversational phrasing of deterministic requirement/plan facts | Uses shared `get_llm()` and reattaches required questions/briefing if the model drops them. Falls back to deterministic prose. |
| `FreeIntelligentAgent` | Intelligent-mode goal/result interpretation and advice | Uses shared `get_llm()`; assignment/result structures are validated; unverified result numbers fall back to recorded facts/rules. |
| `IntelligentAgent` | Optional analysis, recommendations, explanations, feature advice | Uses shared `get_llm_response()` factory; validates assignment/model/feature JSON with Pydantic, rejects unavailable model names and unknown dataset columns, and keeps feature advice non-executable. Free-form analysis remains advisory. |
| `DataFetcherAgent` | Load, validate, sample, and profile data | Intentionally Python/pandas only; raw dataset rows do not go to the LLM by default. |
| `ResearchAgent` | Retrieve paper recommendations and apply citation-backed deterministic features | Intentionally uses paper retrieval and the central table, not a free-form LLM to invent citations or transformations. |
| `TrainerAgent` | Candidate selection, preprocessing, model fit, metrics, checkpoint and artifact writes | Intentionally scikit-learn/Python only; model results remain measured facts. |
| `ProjectEvaluatorAgent` | Readiness assessment from saved brief and run evidence | Intentionally deterministic so it does not fabricate metrics or autonomously start work. |

The former direct Ollama call paths in `IntelligentInterviewerAgent` and `FreeIntelligentAgent` now route through the shared provider factory. Direct provider HTTP clients exist only in `backend/agents/llm.py`.

## Performance and prompt controls

- Cloud providers use async HTTP on the FastAPI request path and persistent HTTP clients reused across turns; clients close with the app lifespan.
- The workspace sends bounded conversation history (up to ten recent turns, each clipped), compact selected operation catalogs, and a small project/session context. Pasted table-shaped rows are replaced before durable chat logging. Full datasets are handled by Python; LLM calls receive only relevant compact context.
- Plain-answer calls can stream SSE deltas through the existing WebSocket protocol to the frontend. Tool-selection calls stay non-streaming; result explanations can stream after tool completion.
- Timeout, bounded retries, output-token maximum, input character cap, and chat request throttles are configurable. `Retry-After` above the local wait cap causes immediate fallback instead of a long wait.
- User-facing AI badge polls `/llm/status?check_health=true` on a 90-second interval and on click; it displays provider/model reachability and fallback/setup status without credentials.

## Security and deployment limits

- Cloud credentials are read from `backend/.env` or server environment and excluded from status responses.
- The request limit is process-local. Behind proxies, configure trusted client-IP forwarding; do not trust spoofable forwarding headers by default. Multiple workers need a shared limiter and real user authentication.
- Public deployment remains unverified. No hosting provider is configured. See [DEPLOYMENT.md](DEPLOYMENT.md) before exposing the API; this work does not claim production security.
- Do not commit `backend/.env`; both sample files contain empty cloud credential fields.

## Verification record

- Final full suite: **128 passed, 0 failed in 174.40 seconds** after adding four `IntelligentAgent` schema tests. The test harness pins `INTELLIGENT_MODE=false` to isolate the suite from the developer `.env`; the root route test follows the app's actual 307 redirect to the workspace page.
- The 37 test warnings are upstream/runtime warnings from AnyIO, NumPy correlation on constant features, and scikit-learn deprecations; none were test failures.
- Provider tests use mocked responses for missing configuration, success, timeouts, auth/rate/quota failures, bounded retries, fallback, malformed payloads, status responses, and streamed WebSocket deltas.
- Local runtime smoke check: `/health` returned HTTP 200; `/llm/status?check_health=true` reported Ollama `llama3.2:3b` reachable and streaming enabled. Chrome loaded `http://127.0.0.1:8000/workspace`; the AI status badge changed from checking to `AI · Ollama`, and the project list rendered. No project was created or changed during this check.
- Actual local Ollama sample is recorded in [`benchmarks/LLM_LATENCY_RESULTS.md`](benchmarks/LLM_LATENCY_RESULTS.md): TTFT 1.082 s, total 1.352 s, 3 completion tokens, 0.109 CPU seconds for the Ollama server process, and 104.7 MB server-process RSS. This is one short sample, not a representative distribution.
- Cloudflare Workers AI and Groq credentials/model IDs are not configured. Their provider paths are mocked in tests; there was no live cloud call and no local-vs-cloud performance comparison. A real comparison still requires a currently free model and valid credentials for at least one provider.
- Local development instructions bind to `127.0.0.1`. Public deployment is documented but not deployed or penetration-tested; authentication and a shared multi-worker limiter remain necessary before public exposure.

## References

- [Cloudflare OpenAI-compatible API](https://developers.cloudflare.com/workers-ai/configuration/open-ai-compatibility/)
- [Cloudflare Workers AI pricing](https://developers.cloudflare.com/workers-ai/platform/pricing/)
- [Cloudflare Workers AI errors](https://developers.cloudflare.com/workers-ai/platform/errors/)
- [Groq API reference](https://console.groq.com/docs/api-reference)
- [Groq model catalog](https://console.groq.com/docs/models)
- [Groq rate limits](https://console.groq.com/docs/rate-limits)
