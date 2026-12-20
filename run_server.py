"""Start the workspace and prepare its configured local LLM provider."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import urlopen


def _ollama_tags(base_url: str) -> dict | None:
    try:
        with urlopen(f"{base_url.rstrip('/')}/api/tags", timeout=1.5) as response:
            if response.status != 200:
                return None
            payload = json.loads(response.read().decode("utf-8"))
            return payload if isinstance(payload, dict) else None
    except Exception:
        return None


def _model_is_installed(tags: dict | None, model: str) -> bool:
    if not tags:
        return False
    names = {
        str(item.get("name") or item.get("model") or "")
        for item in tags.get("models", [])
        if isinstance(item, dict)
    }
    return model in names


def _start_ollama(base_url: str, project_root: Path) -> tuple[subprocess.Popen | None, dict | None]:
    tags = _ollama_tags(base_url)
    if tags is not None:
        return None, tags

    executable = shutil.which("ollama")
    if not executable:
        local_app_data = os.environ.get("LOCALAPPDATA", "")
        candidate = Path(local_app_data) / "Programs" / "Ollama" / "ollama.exe"
        executable = str(candidate) if candidate.is_file() else None
    if not executable:
        print("Ollama is not installed or is not on PATH; the website will start without its local model.")
        return None, None

    parsed = urlparse(base_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 11436
    child_env = os.environ.copy()
    child_env["OLLAMA_HOST"] = f"{host}:{port}"
    child_env["OLLAMA_IGPU_ENABLE"] = "1"
    child_env["OLLAMA_KEEP_ALIVE"] = "30m"
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    process = subprocess.Popen(
        [executable, "serve"],
        cwd=str(project_root),
        env=child_env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=flags,
    )
    print(f"Starting local Ollama on {host}:{port} with Intel integrated graphics…")
    for _ in range(60):
        if process.poll() is not None:
            print("Ollama exited before its API became ready.")
            return None, None
        tags = _ollama_tags(base_url)
        if tags is not None:
            return process, tags
        time.sleep(0.5)

    print("Ollama did not become ready; check the local model service and try again.")
    process.terminate()
    return None, None


def _warm_model() -> None:
    from backend.agents.llm import get_llm
    from backend.agents.website_agent import _SYSTEM_PROMPT

    prompt = _SYSTEM_PROMPT.format(
        context='{"project_id":null,"session_id":null}',
        catalog="No website operation is needed for this warm-up.",
    )
    llm = get_llm()
    started = time.perf_counter()
    llm.chat(
        [
            {"role": "system", "content": prompt},
            {"role": "user", "content": "Warm up. Reply OK."},
        ],
        temperature=0,
        max_tokens=1,
        timeout=90,
        num_ctx=4096,
        keep_alive="30m",
    )
    print(f"Local model ready; warm-up took {time.perf_counter() - started:.1f}s.")


def _prepare_local_provider(settings, project_root: Path) -> None:
    """Start configured Ollama and warm it only when it is the primary provider."""
    primary = str(settings.llm_provider or "").lower()
    fallback = str(settings.llm_fallback_provider or "").lower()
    if primary != "ollama" and fallback != "ollama":
        return

    _, tags = _start_ollama(settings.ollama_base_url, project_root)
    installed = _model_is_installed(tags, settings.ollama_model)

    if primary == "ollama":
        if installed:
            try:
                print(f"Warming {settings.ollama_model} before opening the website…")
                _warm_model()
            except Exception as exc:
                print(f"Model warm-up failed ({type(exc).__name__}); the website will still start.")
        elif tags is not None:
            print(f"Model {settings.ollama_model} is not installed. Run: ollama pull {settings.ollama_model}")
        return

    if installed:
        print(f"Ollama fallback is ready; {settings.ollama_model} will load only if the primary provider fails.")
    elif tags is not None:
        print(f"Ollama fallback model {settings.ollama_model} is not installed. Run: ollama pull {settings.ollama_model}")


def main() -> int:
    project_root = Path(__file__).resolve().parent
    os.chdir(project_root)
    site_packages = project_root / ".venv" / "Lib" / "site-packages"
    paths = [str(project_root)]
    if site_packages.is_dir():
        paths.append(str(site_packages))
        sys.path.insert(0, str(site_packages))
    sys.path.insert(0, str(project_root))

    env = os.environ.copy()
    existing_pythonpath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = os.pathsep.join(paths + ([existing_pythonpath] if existing_pythonpath else []))
    env.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

    from backend.config.settings import settings

    _prepare_local_provider(settings, project_root)

    command = [
        sys.executable,
        "-m",
        "uvicorn",
        "backend.main:app",
        "--host",
        settings.host,
        "--port",
        str(settings.port),
    ]
    return subprocess.call(command, cwd=str(project_root), env=env)


if __name__ == "__main__":
    raise SystemExit(main())
