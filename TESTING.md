# Testing and latency checks

## Automated tests

Run the project test suite with:

```powershell
python -m pytest -q tests
```

Provider tests use mocked HTTP responses and do not contact Cloudflare, Groq, or Ollama. The suite also covers the existing website and AutoML behavior; compare any failures with the repository's previously recorded baseline before attributing them to provider changes.

Latest full run: **128 passed, 0 failed in 174.40 seconds**. The 37 warnings came from upstream/runtime compatibility and NumPy/scikit-learn behavior; no tests were skipped.

## Optional live latency sample

After configuring a provider, run:

```powershell
python benchmarks/llm_latency.py
```

This sends one short, non-sensitive prompt to the configured provider and reports time to first token (when streaming is available) and total response time. It skips without an active configured provider. The live request uses that account's current free-tier quota.

The website uses one LLM call for a direct answer. A request that needs website data or changes may require a tool call plus a result explanation, so its latency also includes each backend operation. The provider's configured timeout, bounded retry, free-tier capacity, and model speed determine the remaining wait.

The current measured local sample is recorded in [benchmarks/LLM_LATENCY_RESULTS.md](benchmarks/LLM_LATENCY_RESULTS.md). Cloudflare/Groq comparison data will only be available after those free providers have valid credentials and selected models.
