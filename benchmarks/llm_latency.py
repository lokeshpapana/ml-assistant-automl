"""Compare configured free cloud and local providers using one safe prompt each."""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any

from backend.agents.llm import get_llm


PROVIDERS = ("cloudflare", "groq", "ollama")


def process_resource_snapshot() -> dict[str, Any] | None:
    try:
        import psutil

        python_process = psutil.Process()
        snapshot: dict[str, Any] = {
            "python_cpu_seconds": sum(python_process.cpu_times()[:2]),
            "python_rss_mb": python_process.memory_info().rss / (1024 * 1024),
            "ollama": {},
        }
        for process in psutil.process_iter(["pid", "name", "exe", "cpu_times", "memory_info"]):
            try:
                info = process.info
                name = str(info.get("name") or "")
                executable = str(info.get("exe") or "")
                if "ollama" not in name.lower() and "\\ollama\\" not in executable.lower():
                    continue
                cpu_times = info.get("cpu_times")
                memory_info = info.get("memory_info")
                if cpu_times is None or memory_info is None:
                    continue
                snapshot["ollama"][int(info["pid"])] = {
                    "name": name,
                    "cpu_seconds": sum(cpu_times[:2]),
                    "rss_mb": memory_info.rss / (1024 * 1024),
                }
            except (psutil.AccessDenied, psutil.NoSuchProcess, TypeError, ValueError):
                continue
        return snapshot
    except ImportError:
        return None


async def measure(provider_name: str) -> dict[str, Any]:
    llm = get_llm(provider_override=provider_name)
    initial = llm.status(check_health=False)
    primary = next(
        (
            item
            for item in initial.get("providers", [])
            if item.get("provider") == provider_name
        ),
        initial,
    )
    result: dict[str, Any] = {
        "provider": provider_name,
        "model": primary.get("model"),
        "status": "skipped",
        "reason": None,
        "time_to_first_token_seconds": None,
        "total_seconds": None,
        "completion_tokens": None,
        "active_provider": None,
        "fallback_active": None,
    }
    if not primary.get("configured"):
        result["reason"] = "credentials or model are not configured"
        return result

    health = await asyncio.to_thread(llm.status, check_health=True)
    primary_health = next(
        (
            item
            for item in health.get("providers", [])
            if item.get("provider") == provider_name
        ),
        health,
    )
    if primary_health.get("reachable") is False:
        result["reason"] = "provider health check failed"
        return result

    first_token_at: float | None = None
    started = time.perf_counter()

    def mark_first_token(_token: str) -> None:
        nonlocal first_token_at
        if first_token_at is None:
            first_token_at = time.perf_counter()

    resources_before = process_resource_snapshot()
    try:
        answer = await llm.chat_async(
            [
                {"role": "system", "content": "Answer with one short sentence."},
                {"role": "user", "content": "Reply with a brief greeting."},
            ],
            max_tokens=32,
            on_token=mark_first_token,
        )
    except Exception as exc:  # noqa: BLE001
        result["status"] = "error"
        result["reason"] = type(exc).__name__
        return result

    result["status"] = "measured"
    result["total_seconds"] = round(time.perf_counter() - started, 3)
    if first_token_at is not None:
        result["time_to_first_token_seconds"] = round(first_token_at - started, 3)
    after = llm.status(check_health=False)
    result["active_provider"] = after.get("active_provider", after.get("provider"))
    result["fallback_active"] = after.get("fallback_active", False)
    active_stats = next(
        (
            item
            for item in after.get("providers", [])
            if item.get("provider") == result["active_provider"]
        ),
        {},
    )
    result["completion_tokens"] = (active_stats.get("usage") or {}).get("completion_tokens")
    result["reply"] = str(answer).strip()[:160]

    resources_after = process_resource_snapshot()
    if resources_before is None or resources_after is None:
        result["python_process_cpu_seconds"] = None
        result["python_process_rss_mb"] = None
        result["resource_scope"] = "psutil is not installed; system resource usage was not measured"
    else:
        result["python_process_cpu_seconds_delta"] = round(
            resources_after["python_cpu_seconds"] - resources_before["python_cpu_seconds"], 3
        )
        result["python_process_rss_mb"] = round(resources_after["python_rss_mb"], 1)
        before_ollama = resources_before["ollama"]
        after_ollama = resources_after["ollama"]
        shared_pids = set(before_ollama) & set(after_ollama)
        result["ollama_process_cpu_seconds_delta"] = round(
            sum(after_ollama[pid]["cpu_seconds"] - before_ollama[pid]["cpu_seconds"] for pid in shared_pids),
            3,
        ) if shared_pids else None
        result["ollama_process_rss_mb"] = round(
            sum(info["rss_mb"] for info in after_ollama.values()), 1
        ) if after_ollama else None
        result["ollama_processes"] = sorted({info["name"] for info in after_ollama.values()})
        result["resource_scope"] = (
            "Python and visible Ollama process counters; shared GPU memory may not be included"
        )
    return result


async def main() -> None:
    results = []
    for provider_name in PROVIDERS:
        results.append(await measure(provider_name))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
