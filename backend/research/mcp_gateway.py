"""Local MCP tools for public ML research and dataset discovery."""

from __future__ import annotations

import asyncio
import json
import logging

from mcp.server.fastmcp import FastMCP

from backend.research import search_papers
from ml.dataset_acquisition.sources import search_huggingface, search_openml

mcp = FastMCP("workspace-research", log_level="WARNING")
for logger_name in ("httpx", "openml", "huggingface_hub"):
    logging.getLogger(logger_name).setLevel(logging.WARNING)


async def _bounded(function, *args, timeout=30):
    try:
        return await asyncio.wait_for(asyncio.to_thread(function, *args), timeout)
    except Exception:
        return []


@mcp.tool()
async def find_papers(query: str) -> str:
    """Find up to four public research papers for an ML topic."""
    return json.dumps(await _bounded(search_papers, query, "", 4, timeout=35) if query else [], default=str)


@mcp.tool()
async def find_datasets(query: str, task: str = "classification") -> str:
    """Find public Hugging Face and OpenML dataset metadata."""
    groups = await asyncio.gather(_bounded(search_huggingface, query, 4),
                                  _bounded(search_openml, query, 4, task))
    return json.dumps([item.to_summary() for group in groups for item in group], default=str)


@mcp.tool()
async def research_bundle(queries: list[str], paper_query: str, task: str) -> str:
    """Search papers and up to four dataset queries in one MCP session."""
    tasks = [find_papers(paper_query), *(find_datasets(q, task) for q in queries[:4])]
    results = await asyncio.gather(*tasks)
    return json.dumps({"papers": json.loads(results[0]),
                       "datasets": [json.loads(result) for result in results[1:]]}, default=str)


@mcp.tool()
async def verify_research_evidence(query: str) -> str:
    """Search public literature and verify exact DOI/arXiv identities; no training."""
    from backend.research.evidence import collect_evidence
    try:
        return json.dumps(await collect_evidence(query), default=str)
    except ValueError:
        return json.dumps({"error": "Provide a public topic of 3 to 250 characters."})


if __name__ == "__main__":
    mcp.run(transport="stdio")
