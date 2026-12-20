# LLM Latency Sample

Measured: 2026-12-18, on the configured local Ollama provider. The benchmark sent one generic greeting prompt and generated three completion tokens.

| Provider | Model | Time to first token | Total | Completion tokens | Provider process CPU during request | Provider process RSS after request |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Ollama | `llama3.2:3b` | 1.082 s | 1.352 s | 3 | 0.109 s | 104.7 MB |

The benchmark Python process used 0.688 CPU seconds during the request and had 224.5 MB RSS afterward. Ollama process accounting found `llama-server.exe`, `ollama.exe`, and `ollama app.exe`; shared GPU memory may not be included in process RSS.

Cloudflare Workers AI and Groq were skipped because no credentials or model IDs are configured. This is a real local measurement, **not** a cloud-versus-local comparison, and it does not establish that cloud inference will be faster on this machine.

Reproduce from the repository root with:

```powershell
python -m benchmarks.llm_latency
```
