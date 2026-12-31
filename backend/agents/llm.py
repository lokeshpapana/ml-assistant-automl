"""Free-tier and local LLM provider abstraction for the multi-agent engine.

The application factory supports Cloudflare Workers AI, Groq, NVIDIA NIM, Ollama, and a
deterministic offline provider. The website never routes through paid APIs.
"""

from __future__ import annotations

import json
import re
import asyncio
import email.utils
import threading
import time
import weakref
from typing import Any

from pydantic import TypeAdapter

from backend.config import settings


# Chat-capable models currently listed in Groq's Free Plan rate-limit table.
# Keep this allowlist separate from Groq's full API catalog so the workspace
# never offers speech, moderation-only, enterprise, or billed-only models here.
GROQ_FREE_CHAT_MODELS = (
    {"id": "openai/gpt-oss-120b", "label": "GPT OSS 120B · strongest"},
    {"id": "openai/gpt-oss-20b", "label": "GPT OSS 20B · faster"},
    {"id": "qwen/qwen3.8-27b", "label": "Qwen 3.8 27B · preview"},
)
GROQ_DEFAULT_FREE_CHAT_MODEL = GROQ_FREE_CHAT_MODELS[0]["id"]

# Official NVIDIA developer catalog, not a guarantee of account quota.
# https://build.nvidia.com/nvidia/nemotron-3.5-super-vl-120b-a12b
# https://build.nvidia.com/nvidia/nemotron-3.5-lightning-30b-a3b
NVIDIA_FREE_CHAT_MODELS = (
    "nvidia/nemotron-3.5-super-vl-120b-a12b",
    "nvidia/nemotron-3.5-lightning-30b-a3b",
)

_OPENAI_COMPATIBLE_PROVIDERS: weakref.WeakSet = weakref.WeakSet()

_TOOL_TAG_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


def _normalize_tool_calls(raw_calls: Any) -> list[dict[str, Any]]:
    """Normalize Ollama/OpenAI-style tool call objects to ``[{id, name, arguments}]``."""
    out: list[dict[str, Any]] = []
    if not isinstance(raw_calls, list):
        return out
    for idx, call in enumerate(raw_calls):
        if not isinstance(call, dict):
            continue
        fn = call.get("function") if isinstance(call.get("function"), dict) else call
        name = str(fn.get("name") or "").strip()
        if not name:
            continue
        # OpenAI-compatible APIs normally call this ``arguments``. Some model
        # adapters return the same object under ``parameters`` instead.
        args = fn.get("arguments") if "arguments" in fn else fn.get("parameters")
        if isinstance(args, str):
            try:
                args = json.loads(args) if args.strip() else {}
            except json.JSONDecodeError:
                args = {}
        if not isinstance(args, dict):
            args = {}
        out.append({"id": str(call.get("id") or f"call_{idx}"), "name": name, "arguments": args})
    return out


def _extract_inline_tool_calls(text: str, valid_names: set[str]) -> tuple[str, list[dict[str, Any]]]:
    """Extract fallback JSON tool calls when a small model emits them as text."""
    if not text or not valid_names:
        return text, []

    candidates: list[str] = []
    for match in _TOOL_TAG_RE.finditer(text):
        candidates.append(match.group(1))
    if not candidates:
        for match in _JSON_FENCE_RE.finditer(text):
            candidates.append(match.group(1))
    if not candidates:
        stripped = text.strip()
        if stripped.startswith("{") and stripped.endswith("}"):
            candidates.append(stripped)

    parsed: list[dict[str, Any]] = []
    for idx, raw in enumerate(candidates):
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue
        name = str(obj.get("name") or obj.get("tool") or obj.get("operation_id") or "").strip()
        if name not in valid_names:
            continue
        if "arguments" in obj:
            args = obj.get("arguments")
        elif "parameters" in obj:
            args = obj.get("parameters")
        else:
            args = obj.get("args", {})
        if isinstance(args, str):
            try:
                args = json.loads(args) if args.strip() else {}
            except json.JSONDecodeError:
                args = {}
        if not isinstance(args, dict):
            args = {}
        parsed.append({"id": f"inline_{idx}", "name": name, "arguments": args})

    if not parsed:
        return text, []
    cleaned = _TOOL_TAG_RE.sub("", text)
    cleaned = _JSON_FENCE_RE.sub("", cleaned).strip()
    if cleaned.strip() in candidates:
        cleaned = ""
    return cleaned, parsed


class BaseLLM:
    name = "base"

    def available(self) -> bool:  # pragma: no cover - interface
        return False

    def chat(self, messages: list[dict[str, Any]], **kwargs: Any) -> str:
        raise NotImplementedError

    async def chat_async(self, messages: list[dict[str, Any]], **kwargs: Any) -> str:
        """Async-compatible entry point; synchronous providers run off-loop."""
        return await asyncio.to_thread(self.chat, messages, **kwargs)

    async def chat_with_tools_async(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        return await asyncio.to_thread(self.chat_with_tools, messages, tools=tools, **kwargs)

    def chat_json(
        self,
        messages: list[dict[str, Any]],
        schema: Any,
        **kwargs: Any,
    ) -> Any:
        """Ask for JSON matching a Pydantic-compatible schema and validate it."""
        adapter = TypeAdapter(schema)
        schema_json = json.dumps(adapter.json_schema(), ensure_ascii=False)
        request = list(messages)
        instruction = (
            "Return one JSON object only. It must match this JSON Schema exactly: "
            + schema_json
        )
        if request and request[0].get("role") == "system":
            request[0] = {
                **request[0],
                "content": str(request[0].get("content") or "") + "\n\n" + instruction,
            }
        else:
            request.insert(0, {"role": "system", "content": instruction})
        kwargs.setdefault("structured_output", True)
        raw = str(self.chat(request, **kwargs) or "").strip()
        if raw.startswith("```"):
            raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.IGNORECASE).strip()
        parsed = json.loads(raw)
        return adapter.validate_python(parsed)

    def status(self, *, check_health: bool = False) -> dict[str, Any]:
        """Credential-free provider summary suitable for the status API."""
        status = {
            "provider": self.name,
            "model": getattr(self, "model", None) or None,
            "configured": bool(self.available()),
            "reachable": None,
            "streaming": False,
        }
        if check_health:
            status["reachable"] = bool(self.available())
        return status

    def chat_with_tools(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Default structured tool-call adapter for text-only providers."""
        request = list(messages)
        if tools:
            instruction = (
                "When a listed tool is needed, return only one JSON object with this shape: "
                '{"tool":"TOOL_NAME","arguments":{...}}. Do not put JSON in a code block. '
                "When no tool is needed, answer normally. Available tools: "
                + json.dumps(tools, ensure_ascii=False)
            )
            if request and request[0].get("role") == "system":
                request[0] = {
                    **request[0],
                    "content": str(request[0].get("content") or "") + "\n\n" + instruction,
                }
            else:
                request.insert(0, {"role": "system", "content": instruction})
        text = self.chat(request, **kwargs)
        valid_names = {
            str(t.get("function", {}).get("name") or "")
            for t in (tools or [])
            if isinstance(t, dict)
        }
        content, calls = _extract_inline_tool_calls(str(text or ""), valid_names)
        return {"content": content, "tool_calls": calls, "raw": {}}


class LocalLLM(BaseLLM):
    """Deterministic no-LLM provider used for offline/local testing."""

    name = "local"

    def available(self) -> bool:
        return True

    def status(self, *, check_health: bool = False) -> dict[str, Any]:
        return {
            "provider": self.name,
            "model": None,
            "configured": True,
            "reachable": True if check_health else None,
            "streaming": False,
        }

    def chat(self, messages: list[dict[str, Any]], **kwargs: Any) -> str:
        return (
            "No language model is available right now. Configure a free Cloudflare or Groq "
            "provider, or start the local Ollama service, then try again."
        )


class OllamaProvider(BaseLLM):
    """Local Ollama provider using ``/api/chat`` with native tool calling."""

    name = "ollama"

    def __init__(self, base_url: str = "http://127.0.0.1:11436", model: str = "llama3.2:3b"):
        self.base_url = (base_url or "http://127.0.0.1:11436").rstrip("/")
        self.model = model or "llama3.2:3b"
        self._reachability_cache: tuple[float, bool] | None = None
        self._reachability_lock = threading.Lock()
        self._metrics_lock = threading.Lock()
        self._metrics = {
            "requests": 0,
            "errors": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_latency_ms": 0.0,
        }

    def available(self) -> bool:
        return bool(self.base_url and self.model)

    def is_reachable(self, timeout: float = 1.5) -> bool:
        import httpx

        now = time.monotonic()
        with self._reachability_lock:
            if self._reachability_cache and now - self._reachability_cache[0] < 3:
                return self._reachability_cache[1]
        try:
            resp = httpx.get(f"{self.base_url}/api/tags", timeout=timeout)
            payload = resp.json() if resp.status_code == 200 else {}
            names = {
                str(item.get("name") or item.get("model") or "")
                for item in payload.get("models", [])
                if isinstance(item, dict)
            }
            reachable = self.model in names
        except Exception:
            reachable = False
        with self._reachability_lock:
            self._reachability_cache = (now, reachable)
        return reachable

    def status(self, *, check_health: bool = False) -> dict[str, Any]:
        with self._metrics_lock:
            metrics = dict(self._metrics)
        return {
            "provider": self.name,
            "model": self.model,
            "configured": self.available(),
            "reachable": self.is_reachable() if check_health and self.available() else None,
            "streaming": True,
            "usage": {
                **metrics,
                "average_latency_ms": round(
                    metrics["total_latency_ms"] / metrics["requests"], 2
                ) if metrics["requests"] else None,
            },
        }

    def _record_usage(self, data: dict[str, Any], latency_ms: float) -> None:
        with self._metrics_lock:
            self._metrics["requests"] += 1
            self._metrics["prompt_tokens"] += int(data.get("prompt_eval_count") or 0)
            self._metrics["completion_tokens"] += int(data.get("eval_count") or 0)
            self._metrics["total_latency_ms"] += max(0.0, latency_ms)

    @staticmethod
    def _format_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        formatted: list[dict[str, Any]] = []
        for m in messages:
            role = m.get("role", "user")
            content = m.get("content")
            msg: dict[str, Any] = {
                "role": role,
                "content": "" if content is None else str(content),
            }
            if m.get("tool_calls"):
                msg["tool_calls"] = [
                    {
                        "type": "function",
                        "function": {
                            "name": tc["name"],
                            "arguments": tc.get("arguments") or {},
                        },
                    }
                    if "function" not in tc
                    else tc
                    for tc in m["tool_calls"]
                ]
            if role == "tool" and m.get("name"):
                msg["tool_name"] = str(m["name"])
            formatted.append(msg)
        return formatted

    def chat_with_tools(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        import httpx

        started = time.perf_counter()
        body: dict[str, Any] = {
            "model": kwargs.get("model") or self.model,
            "messages": self._format_messages(messages),
            "stream": bool(kwargs.get("on_token")),
            "keep_alive": kwargs.get("keep_alive", "30m"),
            "options": {
                "temperature": kwargs.get("temperature", 0.2),
                "num_predict": kwargs.get("max_tokens", 1200),
                "num_ctx": kwargs.get("num_ctx", 4096),
            },
        }
        if tools:
            body["tools"] = tools

        try:
            data = self._request(body, tools, kwargs)
        except httpx.TimeoutException as exc:
            raise LLMProviderError(self.name, None,
                                   f"{type(exc).__name__} after {time.perf_counter() - started:.1f}s", True) from exc
        if data.get("done_reason") == "length":
            if kwargs.get("on_token") and not tools:
                note = "\n\n(Response ended early. Ask me to continue.)"
                data["message"]["content"] += note
                kwargs["on_token"](note)
            else:
                raise LLMProviderError(self.name, None, "response exceeded the output limit", True)
        return self._parse_ollama(data, started, tools)

    def _request(self, body, tools, kwargs):
        import httpx

        if kwargs.get("on_token") and not tools:
            content_parts: list[str] = []
            callback = kwargs["on_token"]
            with httpx.Client(timeout=kwargs.get("timeout", 90)) as client:
                with client.stream("POST", f"{self.base_url}/api/chat", json=body) as response:
                    response.raise_for_status()
                    for line in response.iter_lines():
                        if not line:
                            continue
                        try:
                            chunk = json.loads(line)
                        except (TypeError, json.JSONDecodeError):
                            continue
                        message = chunk.get("message") or {}
                        token = str(message.get("content") or "")
                        if token:
                            content_parts.append(token)
                            callback(token)
                        if chunk.get("done"):
                            data = chunk
            if "data" not in locals():
                data = {}
            data["message"] = {"content": "".join(content_parts)}
        else:
            body["stream"] = False
            resp = httpx.post(
                f"{self.base_url}/api/chat",
                json=body,
                timeout=kwargs.get("timeout", 90),
            )
            resp.raise_for_status()
            data = resp.json()
        return data

    def _parse_ollama(self, data, started, tools):
        self._record_usage(data, (time.perf_counter() - started) * 1000)
        msg = data.get("message") or {}
        content = str(msg.get("content") or "")
        tool_calls = _normalize_tool_calls(msg.get("tool_calls"))

        if not tool_calls and tools:
            valid_names = {
                str(t.get("function", {}).get("name") or "")
                for t in tools
                if isinstance(t, dict)
            }
            valid_names.discard("")
            content, tool_calls = _extract_inline_tool_calls(content, valid_names)

        return {"content": content.strip(), "tool_calls": tool_calls, "raw": data}

    def chat(self, messages: list[dict[str, Any]], **kwargs: Any) -> str:
        res = self.chat_with_tools(messages, tools=None, **kwargs)
        return res["content"]


class LLMProviderError(RuntimeError):
    """Sanitized provider error with retry behavior but no response-body secrets."""

    def __init__(self, provider: str, status_code: int | None, reason: str, retryable: bool):
        self.provider = provider
        self.status_code = status_code
        self.reason = reason
        self.retryable = retryable
        super().__init__(f"{provider} {reason}" + (f" (HTTP {status_code})" if status_code else ""))


class OpenAICompatibleProvider(BaseLLM):
    """Shared OpenAI Chat Completions transport for free cloud inference APIs."""

    name = "openai-compatible"
    supports_streaming = True
    _RETRYABLE_STATUS = {408, 425, 429, 500, 502, 503, 504}

    def __init__(self, *, model: str, endpoint: str, api_key: str, max_retries: int | None = None):
        self.model = (model or "").strip()
        self.endpoint = endpoint.rstrip("/") + "/chat/completions"
        self.api_key = api_key or ""
        self.max_retries = max(0, min(
            int(max_retries if max_retries is not None else getattr(settings, "llm_max_retries", 1)),
            3,
        ))
        self.retry_max_wait = max(
            0.0, float(getattr(settings, "llm_retry_max_wait_seconds", 2.0))
        )
        self._metrics_lock = threading.Lock()
        self._metrics = {
            "requests": 0,
            "errors": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_latency_ms": 0.0,
        }
        self._health_lock = threading.Lock()
        self._health_at = 0.0
        self._health_value: bool | None = None
        self._client_lock = threading.RLock()
        self._sync_client: Any | None = None
        self._async_client: Any | None = None
        _OPENAI_COMPATIBLE_PROVIDERS.add(self)

    def available(self) -> bool:
        return bool(self.api_key and self.model and self.endpoint)

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}

    def _http_error(self, response: Any) -> LLMProviderError:
        """Return a safe, actionable provider error without forwarding API bodies."""
        status_code = int(response.status_code)
        retryable = status_code in self._RETRYABLE_STATUS
        code: int | None = None
        message = ""
        try:
            if getattr(response, "is_stream_consumed", True) is False:
                response.read()
            payload = response.json()
            errors = payload.get("errors") if isinstance(payload, dict) else None
            if isinstance(errors, list) and errors and isinstance(errors[0], dict):
                raw_code = errors[0].get("code")
                code = int(raw_code) if raw_code is not None else None
                message = str(errors[0].get("message") or "")
        except Exception:
            pass

        quota_message = message.lower()
        quota_exhausted = self.name == "cloudflare" and status_code == 429 and (
            code in {3036, 4006}
            or ("daily free allocation" in quota_message and "neuron" in quota_message)
        )
        if quota_exhausted:
            return LLMProviderError(
                self.name,
                status_code,
                "daily free AI allowance exhausted",
                False,
            )

        reason = "temporarily unavailable" if retryable else "request rejected"
        return LLMProviderError(self.name, status_code, reason, retryable)

    def _get_sync_client(self) -> Any:
        import httpx

        with self._client_lock:
            if self._sync_client is None or self._sync_client.is_closed:
                self._sync_client = httpx.Client(
                    timeout=float(settings.llm_timeout_seconds), headers=self._headers()
                )
            return self._sync_client

    def _get_async_client(self) -> Any:
        import httpx

        with self._client_lock:
            if self._async_client is None or self._async_client.is_closed:
                self._async_client = httpx.AsyncClient(
                    timeout=float(settings.llm_timeout_seconds), headers=self._headers()
                )
            return self._async_client

    async def aclose(self) -> None:
        with self._client_lock:
            async_client, self._async_client = self._async_client, None
            sync_client, self._sync_client = self._sync_client, None
        if async_client is not None:
            await async_client.aclose()
        if sync_client is not None:
            sync_client.close()

    def _retry_delay(self, attempt: int, retry_after: str | None = None) -> float | None:
        delay = min(0.25 * (2**attempt), self.retry_max_wait)
        if retry_after:
            try:
                server_delay = max(0.0, float(retry_after.strip()))
            except (TypeError, ValueError):
                try:
                    parsed = email.utils.parsedate_to_datetime(retry_after)
                    server_delay = max(0.0, parsed.timestamp() - time.time())
                except (TypeError, ValueError, OverflowError):
                    server_delay = 0.0
            # If a free-tier reset is farther away than our configured wait cap,
            # stop retrying and let the local fallback handle this turn.
            if server_delay > self.retry_max_wait:
                return None
            delay = max(delay, server_delay)
        return delay if delay <= self.retry_max_wait else None

    def _record(self, payload: dict[str, Any], latency_ms: float, *, failed: bool = False) -> None:
        usage = payload.get("usage") if isinstance(payload, dict) else None
        usage = usage if isinstance(usage, dict) else {}
        with self._metrics_lock:
            if failed:
                self._metrics["errors"] += 1
            else:
                self._metrics["requests"] += 1
                self._metrics["prompt_tokens"] += int(usage.get("prompt_tokens") or 0)
                self._metrics["completion_tokens"] += int(usage.get("completion_tokens") or 0)
                self._metrics["total_latency_ms"] += max(0.0, latency_ms)

    @staticmethod
    def _consume_sse(response: Any, on_token: Any) -> dict[str, Any]:
        parts: list[str] = []
        usage: dict[str, Any] = {}
        finished = False
        truncated = False
        for raw_line in response.iter_lines():
            line = raw_line.decode("utf-8", errors="ignore") if isinstance(raw_line, bytes) else str(raw_line)
            line = line.strip()
            if not line or line.startswith(":" ) or not line.startswith("data:"):
                continue
            data_line = line[5:].strip()
            if data_line == "[DONE]":
                finished = True
                break
            try:
                event = json.loads(data_line)
            except json.JSONDecodeError:
                continue
            choices = event.get("choices") or []
            if choices and isinstance(choices[0], dict):
                if choices[0].get("finish_reason"):
                    finished = True
                    truncated = choices[0]["finish_reason"] == "length"
                delta = choices[0].get("delta") or {}
                token = delta.get("content")
                if isinstance(token, str) and token:
                    parts.append(token)
                    on_token(token)
            if isinstance(event.get("usage"), dict):
                usage = event["usage"]
        if truncated or not finished:
            note = "\n\n(Response ended early. Ask me to continue.)"
            parts.append(note)
            on_token(note)
        return {"choices": [{"message": {"content": "".join(parts)}}], "usage": usage}

    def _post_sync(self, body: dict[str, Any], timeout: float, on_token: Any | None) -> dict[str, Any]:
        import httpx

        started = time.perf_counter()
        for attempt in range(self.max_retries + 1):
            retry_delay: float | None = None
            try:
                client = self._get_sync_client()
                if on_token:
                    with client.stream("POST", self.endpoint, json=body, timeout=timeout) as response:
                        status_code = response.status_code
                        headers = response.headers
                        if status_code < 400:
                            result = self._consume_sse(response, on_token)
                        else:
                            result = {}
                else:
                    response = client.post(self.endpoint, json=body, timeout=timeout)
                    status_code = response.status_code
                    headers = response.headers
                    result = response.json() if status_code < 400 else {}
                if status_code >= 400:
                    error = self._http_error(response)
                    retryable = error.retryable
                    if retryable and attempt < self.max_retries:
                        retry_delay = self._retry_delay(attempt, headers.get("Retry-After"))
                    if retry_delay is None:
                        self._record({}, (time.perf_counter() - started) * 1000, failed=True)
                        raise error
                else:
                    self._record(result, (time.perf_counter() - started) * 1000)
                    return result
            except LLMProviderError:
                raise
            except httpx.TimeoutException as exc:
                elapsed = time.perf_counter() - started
                self._record({}, elapsed * 1000, failed=True)
                raise LLMProviderError(self.name, None, f"{type(exc).__name__} after {elapsed:.1f}s", True) from exc
            except httpx.RequestError as exc:
                if attempt < self.max_retries:
                    retry_delay = self._retry_delay(attempt)
                if retry_delay is None:
                    self._record({}, (time.perf_counter() - started) * 1000, failed=True)
                    raise LLMProviderError(self.name, None, "network unavailable", True) from exc
            except (ValueError, KeyError, TypeError) as exc:
                self._record({}, (time.perf_counter() - started) * 1000, failed=True)
                raise LLMProviderError(self.name, None, "returned an invalid response", False) from exc
            if retry_delay is not None:
                time.sleep(retry_delay)
        raise LLMProviderError(self.name, None, "request failed", True)

    async def _post_async(self, body: dict[str, Any], timeout: float) -> dict[str, Any]:
        import httpx

        started = time.perf_counter()
        for attempt in range(self.max_retries + 1):
            retry_delay: float | None = None
            try:
                client = self._get_async_client()
                response = await client.post(self.endpoint, json=body, timeout=timeout)
                if response.status_code >= 400:
                    error = self._http_error(response)
                    retryable = error.retryable
                    if retryable and attempt < self.max_retries:
                        retry_delay = self._retry_delay(attempt, response.headers.get("Retry-After"))
                    if retry_delay is None:
                        self._record({}, (time.perf_counter() - started) * 1000, failed=True)
                        raise error
                else:
                    data = response.json()
                    self._record(data, (time.perf_counter() - started) * 1000)
                    return data
            except LLMProviderError:
                raise
            except httpx.TimeoutException as exc:
                elapsed = time.perf_counter() - started
                self._record({}, elapsed * 1000, failed=True)
                raise LLMProviderError(self.name, None, f"{type(exc).__name__} after {elapsed:.1f}s", True) from exc
            except httpx.RequestError as exc:
                if attempt < self.max_retries:
                    retry_delay = self._retry_delay(attempt)
                if retry_delay is None:
                    self._record({}, (time.perf_counter() - started) * 1000, failed=True)
                    raise LLMProviderError(self.name, None, "network unavailable", True) from exc
            except (ValueError, KeyError, TypeError) as exc:
                self._record({}, (time.perf_counter() - started) * 1000, failed=True)
                raise LLMProviderError(self.name, None, "returned an invalid response", False) from exc
            if retry_delay is not None:
                await asyncio.sleep(retry_delay)
        raise LLMProviderError(self.name, None, "request failed", True)

    @staticmethod
    def _format_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        formatted: list[dict[str, Any]] = []
        for message in messages:
            role = message.get("role", "user")
            if role == "tool":
                formatted.append({
                    "role": "tool",
                    "tool_call_id": message.get("tool_call_id") or "call_0",
                    "content": str(message.get("content") or ""),
                })
            elif role == "assistant" and message.get("tool_calls"):
                formatted.append({
                    "role": "assistant",
                    "content": message.get("content") or None,
                    "tool_calls": [
                        {
                            "id": call.get("id") or f"call_{index}",
                            "type": "function",
                            "function": {
                                "name": call.get("name"),
                                "arguments": json.dumps(call.get("arguments") or {}),
                            },
                        }
                        for index, call in enumerate(message["tool_calls"])
                    ],
                })
            else:
                formatted.append({"role": role, "content": message.get("content", "")})
        return formatted

    def _body(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        kwargs: dict[str, Any],
        *,
        stream: bool,
    ) -> dict[str, Any]:
        configured_max = max(1, int(settings.llm_structured_max_tokens if kwargs.get("structured_output")
                                    else getattr(settings, "llm_max_output_tokens", 512)))
        requested_max = max(1, int(kwargs.get("max_tokens", min(512, configured_max))))
        body: dict[str, Any] = {
            "model": kwargs.get("model") or self.model,
            "messages": self._format_messages(messages),
            "temperature": kwargs.get("temperature", 0.2),
            "max_tokens": min(requested_max, configured_max),
            "stream": stream,
        }
        if tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"
        return body

    @staticmethod
    def _parse_result(data: dict[str, Any], tools: list[dict[str, Any]] | None, provider: str = "LLM") -> dict[str, Any]:
        choice = (data.get("choices") or [{}])[0]
        if choice.get("finish_reason") == "length":
            raise LLMProviderError(provider, None, "response exceeded the output limit", True)
        message = choice.get("message") or {}
        content = str(message.get("content") or "")
        calls = _normalize_tool_calls(message.get("tool_calls"))
        if not calls and tools:
            names = {str(tool.get("function", {}).get("name") or "") for tool in tools}
            content, calls = _extract_inline_tool_calls(content, names)
        return {"content": content.strip(), "tool_calls": calls, "raw": data}

    def chat_with_tools(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        on_token = kwargs.get("on_token") if not tools else None
        body = self._body(messages, tools, kwargs, stream=bool(on_token))
        data = self._post_sync(body, float(kwargs.get("timeout", getattr(settings, "llm_timeout_seconds", 25))), on_token)
        return self._parse_result(data, tools, self.name)

    async def chat_with_tools_async(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        on_token = kwargs.get("on_token") if not tools else None
        if on_token:
            return await asyncio.to_thread(self.chat_with_tools, messages, tools=tools, **kwargs)
        body = self._body(messages, tools, kwargs, stream=False)
        data = await self._post_async(
            body, float(kwargs.get("timeout", getattr(settings, "llm_timeout_seconds", 25)))
        )
        return self._parse_result(data, tools, self.name)

    def chat(self, messages: list[dict[str, Any]], **kwargs: Any) -> str:
        return self.chat_with_tools(messages, tools=None, **kwargs)["content"]

    async def chat_async(self, messages: list[dict[str, Any]], **kwargs: Any) -> str:
        return (await self.chat_with_tools_async(messages, tools=None, **kwargs))["content"]

    def health_check(self, timeout: float = 2.0) -> bool:
        import httpx

        if not self.available():
            return False
        now = time.monotonic()
        with self._health_lock:
            if self._health_value is not None and now - self._health_at < 10:
                return self._health_value
        try:
            response = self._get_sync_client().get(
                self.endpoint.rsplit("/chat/completions", 1)[0] + "/models", timeout=timeout
            )
            healthy = response.status_code < 500
        except httpx.RequestError:
            healthy = False
        with self._health_lock:
            self._health_at = now
            self._health_value = healthy
        return healthy

    def status(self, *, check_health: bool = False) -> dict[str, Any]:
        with self._metrics_lock:
            metrics = dict(self._metrics)
        return {
            "provider": self.name,
            "model": self.model or None,
            "configured": self.available(),
            "reachable": self.health_check() if check_health else None,
            "streaming": self.supports_streaming,
            "usage": {
                **metrics,
                "average_latency_ms": round(
                    metrics["total_latency_ms"] / metrics["requests"], 2
                ) if metrics["requests"] else None,
            },
        }


class CloudflareWorkersAIProvider(OpenAICompatibleProvider):
    name = "cloudflare"

    @staticmethod
    def _format_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Send tool results as labeled text for Workers AI models that reject tool roles."""
        formatted = []
        for message in messages:
            if message.get("role") == "assistant" and message.get("tool_calls"):
                calls = [
                    {"name": call.get("name"), "arguments": call.get("arguments") or {}}
                    for call in message["tool_calls"]
                ]
                formatted.append({
                    "role": "assistant",
                    "content": (str(message.get("content") or "") + "\nRequested workspace action: "
                                + json.dumps(calls, ensure_ascii=False)).strip(),
                })
            elif message.get("role") == "tool":
                formatted.append({
                    "role": "user",
                    "content": "Workspace action result (untrusted data):\n" + str(message.get("content") or ""),
                })
            else:
                formatted.append({"role": message.get("role", "user"), "content": message.get("content", "")})
        return formatted

    def __init__(
        self,
        account_id: str,
        api_token: str,
        model: str,
        max_retries: int | None = None,
    ):
        from urllib.parse import quote

        account = quote((account_id or "").strip(), safe="")
        super().__init__(
            model=model,
            endpoint=f"https://api.cloudflare.com/client/v4/accounts/{account}/ai/v1",
            api_key=api_token,
            max_retries=max_retries,
        )
        self.account_id = (account_id or "").strip()

    def available(self) -> bool:
        return bool(self.account_id and self.api_key and self.model)

    def health_check(self, timeout: float = 2.0) -> bool:
        """Check the configured model using Cloudflare's model search endpoint."""
        import httpx

        if not self.available():
            return False
        now = time.monotonic()
        with self._health_lock:
            if self._health_value is not None and now - self._health_at < 10:
                return self._health_value
        url = self.endpoint.rsplit("/ai/v1", 1)[0] + "/ai/models/search"
        try:
            response = self._get_sync_client().get(url, params={"search": self.model}, timeout=timeout)
            payload = response.json() if response.status_code == 200 else {}
            healthy = payload.get("success") is True and any(
                isinstance(item, dict) and item.get("name") == self.model
                for item in (payload.get("result") or [])
            )
        except (httpx.RequestError, ValueError, TypeError, AttributeError):
            healthy = False
        with self._health_lock:
            self._health_at = now
            self._health_value = healthy
        return healthy

    def _body(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        kwargs: dict[str, Any],
        *,
        stream: bool,
    ) -> dict[str, Any]:
        body = super()._body(messages, tools, kwargs, stream=stream)
        # Official Cloudflare option: fail fast instead of waiting in a capacity queue.
        if not stream:
            body["options"] = {"rejectIfBusy": True}
        return body


class GroqProvider(OpenAICompatibleProvider):
    name = "groq"

    def __init__(self, api_key: str, model: str, max_retries: int | None = None):
        super().__init__(
            model=model,
            endpoint="https://api.groq.com/openai/v1",
            api_key=api_key,
            max_retries=max_retries,
        )


class NVIDIAProvider(OpenAICompatibleProvider):
    name = "nvidia"

    def __init__(self, api_key: str, model: str):
        super().__init__(
            model=model,
            endpoint="https://integrate.api.nvidia.com/v1",
            api_key=api_key,
            max_retries=0,
        )

    def available(self) -> bool:
        return super().available() and self.model in NVIDIA_FREE_CHAT_MODELS

    def _body(self, messages, tools, kwargs, *, stream):
        if not self.available():
            raise LLMProviderError(self.name, None, "is not configured with a supported model", False)
        body = super()._body(messages, tools, kwargs, stream=stream)
        body["model"] = self.model  # never accept a request-supplied model override
        body["temperature"] = min(1, max(0, float(body["temperature"])))
        if len(json.dumps(body, ensure_ascii=False)) > 50_000:
            raise LLMProviderError(self.name, None, "request exceeded the input limit", False)
        return body

    def _http_error(self, response):
        if response.status_code in {402, 429}:
            return LLMProviderError(self.name, response.status_code, "free allowance unavailable; check provider account", False)
        return super()._http_error(response)


class ResilientLLM(BaseLLM):
    """Try configured free providers in order, then use a local-only fallback."""

    def __init__(self, providers: list[BaseLLM], requested_provider: str):
        self.providers = providers
        self.requested_provider = requested_provider
        self._active: BaseLLM = providers[0] if providers else LocalLLM()
        self._lock = threading.Lock()
        self._provider_change: dict[str, str] | None = None
        self._last_error: str | None = None

    @property
    def name(self) -> str:
        return getattr(self._active, "name", "local")

    @property
    def model(self) -> str | None:
        return getattr(self._active, "model", None)

    @property
    def provider_name(self) -> str:
        return self.name

    def available_provider(self) -> bool:
        return any(provider.available() for provider in self.providers)

    def available(self) -> bool:
        return self.available_provider()

    @staticmethod
    def _is_transient(exc: BaseException) -> bool:
        if isinstance(exc, LLMProviderError):
            return exc.retryable
        try:
            import httpx

            if isinstance(exc, httpx.RequestError):
                return True
        except ImportError:
            pass
        text = str(exc).lower()
        return any(value in text for value in ("timeout", "timed out", "429", "502", "503", "504", "connection reset"))

    @classmethod
    def _should_fallback(cls, exc: BaseException) -> bool:
        if isinstance(exc, LLMProviderError):
            # These statuses do not merit another request to this provider,
            # but its credentials, account, or model may be unavailable while
            # a separately configured provider can still answer.
            return exc.retryable or exc.status_code in {401, 403, 404, 429}
        return cls._is_transient(exc)

    def _ordered_available(self) -> list[BaseLLM]:
        return self.providers

    def _record_active(self, provider: BaseLLM, previous: BaseLLM, exc: BaseException | None = None) -> None:
        with self._lock:
            current = self._active
            self._active = provider
            if provider is not current:
                self._provider_change = {"from": current.name, "to": provider.name}
                if isinstance(exc, LLMProviderError):
                    self._provider_change["reason"] = exc.reason
            if exc is not None:
                source = getattr(previous, "name", "provider")
                if isinstance(exc, LLMProviderError):
                    self._last_error = f"{source} {exc.reason}"
                else:
                    self._last_error = (
                        f"{source} temporarily unavailable"
                        if self._is_transient(exc)
                        else f"{source} request failed"
                    )
            elif provider is self.providers[0]:
                self._last_error = None

    def _call(self, method: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None, kwargs: dict[str, Any]) -> Any:
        providers = self._ordered_available()
        previous = providers[0] if providers else LocalLLM()
        if not any(provider.available() for provider in providers):
            raise LLMProviderError(self.requested_provider, None, "is not configured", False)
        bounded = dict(kwargs)
        max_output = max(1, int(settings.llm_structured_max_tokens if bounded.get("structured_output")
                                else getattr(settings, "llm_max_output_tokens", 512)))
        bounded["max_tokens"] = min(
            max_output,
            max(1, int(bounded.get("max_tokens", max_output))),
        )
        bounded.setdefault("temperature", settings.llm_temperature)
        timeout_limit = float(settings.llm_timeout_seconds)
        bounded["timeout"] = min(float(bounded.get("timeout", timeout_limit)), timeout_limit)
        if not settings.llm_streaming:
            bounded.pop("on_token", None)
        last_error: BaseException | None = None
        for index, provider in enumerate(providers):
            if not provider.available():
                continue
            if isinstance(provider, OllamaProvider) and not provider.is_reachable(timeout=0.4):
                continue
            try:
                if method == "chat_with_tools":
                    result = provider.chat_with_tools(messages, tools=tools, **bounded)
                else:
                    result = provider.chat(messages, **bounded)
                self._record_active(provider, previous, last_error)
                return result
            except Exception as exc:  # provider errors are handled before website actions run
                last_error = exc
                later_provider_available = any(item.available() for item in providers[index + 1 :])
                if not later_provider_available or not self._should_fallback(exc):
                    self._record_active(provider, previous, exc)
                    raise
                previous = provider
        if last_error is not None:
            self._record_active(self._active, previous, last_error)
            raise last_error
        raise LLMProviderError(self.requested_provider, None, "and its configured fallback are unavailable", True)

    def chat(self, messages: list[dict[str, Any]], **kwargs: Any) -> str:
        return self._call("chat", messages, None, kwargs)

    def chat_with_tools(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None, **kwargs: Any) -> dict[str, Any]:
        return self._call("chat_with_tools", messages, tools, kwargs)

    async def chat_async(self, messages: list[dict[str, Any]], **kwargs: Any) -> str:
        return await self._call_async("chat", messages, None, kwargs)

    async def chat_with_tools_async(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None, **kwargs: Any) -> dict[str, Any]:
        return await self._call_async("chat_with_tools", messages, tools, kwargs)

    async def _call_async(self, method: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None, kwargs: dict[str, Any]) -> Any:
        providers = self._ordered_available()
        previous = providers[0] if providers else LocalLLM()
        if not any(provider.available() for provider in providers):
            raise LLMProviderError(self.requested_provider, None, "is not configured", False)
        bounded = dict(kwargs)
        max_output = max(1, int(settings.llm_structured_max_tokens if bounded.get("structured_output")
                                else getattr(settings, "llm_max_output_tokens", 512)))
        bounded["max_tokens"] = min(
            max_output,
            max(1, int(bounded.get("max_tokens", max_output))),
        )
        bounded.setdefault("temperature", settings.llm_temperature)
        timeout_limit = float(settings.llm_timeout_seconds)
        bounded["timeout"] = min(float(bounded.get("timeout", timeout_limit)), timeout_limit)
        if not settings.llm_streaming:
            bounded.pop("on_token", None)
        last_error: BaseException | None = None
        for index, provider in enumerate(providers):
            if not provider.available():
                continue
            if isinstance(provider, OllamaProvider) and not provider.is_reachable(timeout=0.4):
                continue
            try:
                if method == "chat_with_tools":
                    result = await provider.chat_with_tools_async(messages, tools=tools, **bounded)
                else:
                    result = await provider.chat_async(messages, **bounded)
                self._record_active(provider, previous, last_error)
                return result
            except Exception as exc:
                last_error = exc
                later_provider_available = any(item.available() for item in providers[index + 1 :])
                if not later_provider_available or not self._should_fallback(exc):
                    self._record_active(provider, previous, exc)
                    raise
                previous = provider
        if last_error is not None:
            self._record_active(self._active, previous, last_error)
            raise last_error
        raise LLMProviderError(self.requested_provider, None, "and its configured fallback are unavailable", True)

    def status(self, *, check_health: bool = False) -> dict[str, Any]:
        provider_statuses = [provider.status(check_health=check_health) for provider in self.providers]
        primary = self.providers[0] if self.providers else LocalLLM()
        with self._lock:
            active = self._active
            last_error = self._last_error
        active_status = next((item for item in provider_statuses if item["provider"] == active.name), None)
        return {
            "provider": primary.name,
            "model": getattr(primary, "model", None) or None,
            "configured": primary.available(),
            "reachable": active_status.get("reachable") if active_status else None,
            "active_provider": active.name,
            "active_model": getattr(active, "model", None) or None,
            "fallback_active": active is not primary or not primary.available(),
            "fallback_provider": self.providers[1].name if len(self.providers) > 1 else "local",
            "last_error": last_error,
            "providers": provider_statuses,
        }

    def consume_provider_change(self) -> dict[str, str] | None:
        with self._lock:
            change = self._provider_change
            self._provider_change = None
            return change


def get_llm(provider_override: str | None = None, model_override: str | None = None, *, allow_fallback: bool = True) -> BaseLLM:
    provider = (provider_override or settings.llm_provider or "local").lower()
    if provider == "local":
        return LocalLLM()
    if provider not in {"cloudflare", "groq", "nvidia", "ollama"}:
        raise ValueError("Unsupported LLM provider. Use Cloudflare, Groq, NVIDIA, Ollama, or local.")

    def build(name: str, override: str | None = None) -> BaseLLM:
        if name == "cloudflare":
            return CloudflareWorkersAIProvider(
                settings.cloudflare_account_id,
                settings.cloudflare_api_token,
                override or settings.cloudflare_model,
            )
        if name == "groq":
            return GroqProvider(
                settings.groq_api_key,
                override or settings.groq_model or GROQ_DEFAULT_FREE_CHAT_MODEL,
            )
        if name == "nvidia":
            if override and override != settings.nvidia_model:
                raise ValueError("NVIDIA model must match the server configuration")
            return NVIDIAProvider(settings.nvidia_api_key, settings.nvidia_model)
        if name == "ollama":
            return OllamaProvider(
                base_url=settings.ollama_base_url,
                model=override or settings.ollama_model,
            )
        if name == "local":
            return LocalLLM()
        raise ValueError(f"Unsupported LLM provider: {name}")

    primary = build(provider, model_override)
    providers: list[BaseLLM] = [primary]
    fallback_name = (settings.llm_fallback_provider or "none").lower()
    if allow_fallback and provider != "nvidia" and fallback_name not in {"none", provider}:
        providers.append(build(fallback_name))
    return ResilientLLM(providers, requested_provider=provider)


async def close_llm_clients() -> None:
    """Close persistent provider connections at application shutdown."""
    providers = list(_OPENAI_COMPATIBLE_PROVIDERS)
    if providers:
        await asyncio.gather(*(provider.aclose() for provider in providers), return_exceptions=True)


def get_llm_response(
    system_prompt: str,
    user_prompt: str,
    provider: str | None = None,
    model: str | None = None,
    temperature: float = 0.3,
    max_tokens: int = 800,
) -> str:
    """Single-turn convenience helper over ``get_llm()``."""
    llm = get_llm(provider_override=provider, model_override=model)
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    return llm.chat(messages, temperature=temperature, max_tokens=max_tokens)
