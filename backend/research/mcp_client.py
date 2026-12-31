"""Client for the workspace's local public-research MCP gateway."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path


async def _bundle(queries: list[str], paper_query: str, task: str) -> dict:
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    root = Path(__file__).resolve().parents[2]
    params = StdioServerParameters(command=sys.executable, args=["-m", "backend.research.mcp_gateway"], cwd=str(root))
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            result = await session.call_tool("research_bundle", {
                "queries": queries, "paper_query": paper_query, "task": task})
            if result.isError:
                raise RuntimeError("The research MCP tool failed.")
            text = next((item.text for item in result.content if item.type == "text"), None)
            data = json.loads(text or "")
            if not isinstance(data.get("papers"), list) or not isinstance(data.get("datasets"), list):
                raise ValueError("Invalid research MCP response.")
            return data


async def research_bundle(queries: list[str], paper_query: str, task: str) -> dict | None:
    """Return None when MCP is unavailable so the caller can use direct sources."""
    try:
        return await asyncio.wait_for(_bundle(queries, paper_query, task), timeout=75)
    except Exception:
        return None
