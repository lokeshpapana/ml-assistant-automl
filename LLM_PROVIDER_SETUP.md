# Free LLM provider setup

The website supports **Cloudflare Workers AI**, **Groq**, and local **Ollama**. The app factory does not route requests to paid model APIs. Cloudflare and Groq model IDs are left blank on purpose: check each provider's current catalog and choose a model your account marks as free.

## Cloudflare Workers AI

1. Use a Cloudflare account on its Free plan and choose a Workers AI model that the current catalog allows on that plan. Cloudflare currently documents 10,000 Neurons per day on the Free plan; requests beyond the quota fail. Models that require paid billing and usage on a Workers Paid plan can incur charges.
2. Create an API token with Workers AI Read and Edit permissions and copy the Account ID.
3. Edit `backend/.env` (copy the example first only if the file does not exist) and set:

   ```dotenv
   LLM_PROVIDER=cloudflare
   CLOUDFLARE_ACCOUNT_ID=your-account-id
   CLOUDFLARE_API_TOKEN=your-token
   CLOUDFLARE_MODEL=the-current-free-model-id
   LLM_FALLBACK_PROVIDER=ollama
   ```

Cloudflare's OpenAI-compatible Chat Completions API is used at the account-scoped `/ai/v1/chat/completions` endpoint.

The model `@cf/meta/llama-3.3-70b-instruct-fp8-fast` is listed in the Workers AI pricing table and supports function calling. It is a starting choice for the workspace agent. Check [Cloudflare pricing](https://developers.cloudflare.com/workers-ai/platform/pricing/) and the account plan before use. The Free plan stops requests after its daily allocation is exhausted.

When Cloudflare is primary and Ollama is the configured fallback, `run_server.py` starts the local Ollama service without warming the model. The model loads only if Cloudflare cannot serve a request and the fallback is used.

## Groq

1. Create a Groq API key in the Groq console.
2. Check the current Groq model catalog and account rate-limit page. Pick a model that is currently available on the Free plan; limits vary by model and account and may change.
3. Set:

   ```dotenv
   LLM_PROVIDER=groq
   GROQ_API_KEY=your-key
   GROQ_MODEL=the-current-free-model-id
   LLM_FALLBACK_PROVIDER=ollama
   ```

The app calls Groq's OpenAI-compatible Chat Completions endpoint. If Groq returns a quota or rate-limit response, the app uses the configured fallback when possible.

## Local Ollama

Install Ollama from its official site, download a model you can run locally, then set:

```dotenv
LLM_PROVIDER=ollama
LOCAL_LLM_BASE_URL=http://127.0.0.1:11436
LOCAL_LLM_MODEL=your-installed-model
LLM_FALLBACK_PROVIDER=none
```

Ollama has no hosted inference charge. Speed and memory use depend on the computer and model. The `run_server.py` helper can start Ollama on its configured local port if it is installed.

## Limits, keys, and status

- Set only one Cloudflare or Groq provider as primary. `LLM_FALLBACK_PROVIDER` accepts `cloudflare`, `groq`, `ollama`, `local`, or `none`.
- Keep the provider keys in `backend/.env` on the server. Never put them in browser JavaScript, an HTML file, a public repository, or a benchmark prompt. The `.env` file is gitignored.
- The chat endpoint caps a message at `LLM_MAX_INPUT_CHARS` and uses process-local per-client request limits. These limits reset when the backend restarts and are not shared across multiple workers.
- The header's AI status badge checks provider reachability without sending a chat prompt. The `GET /llm/status?check_health=true` response contains provider/model/usage health but no credentials.
- Provider free tiers are not a guarantee against charges after an account plan or model selection changes. Keep the account on the Free plan and choose models marked free in the provider's current console.

## Current official references

- [Cloudflare Workers AI OpenAI-compatible API](https://developers.cloudflare.com/workers-ai/configuration/open-ai-compatibility/)
- [Cloudflare Workers AI REST setup](https://developers.cloudflare.com/workers-ai/get-started/rest-api/)
- [Cloudflare Workers AI pricing and Free plan quota](https://developers.cloudflare.com/workers-ai/platform/pricing/)
- [Groq model catalog](https://console.groq.com/docs/models)
- [Groq rate limits](https://console.groq.com/docs/rate-limits)
