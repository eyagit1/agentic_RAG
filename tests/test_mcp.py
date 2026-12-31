"""Starts the real MCP server as a subprocess and talks to it over stdio."""

import asyncio
import os
import sys
from pathlib import Path

from mcp import Client, StdioServerParameters

ROOT = Path(__file__).resolve().parents[1]


def test_mcp_server_over_stdio():
    async def session():
        params = StdioServerParameters(command=sys.executable, args=["-m", "src.mcp_server"], cwd=str(ROOT), env=dict(os.environ))
        async with Client(params, read_timeout_seconds=100) as client:
            names = {t.name for t in (await client.list_tools()).tools}
            text = {}
            for key, sql in (("read", "SELECT COUNT(*) AS n FROM garments"), ("write", "DELETE FROM garments")):
                text[key] = (await client.call_tool("query_fashion_database", {"sql": sql})).content[0].text
            return names, text

    names, text = asyncio.run(session())
    assert names == {"search_eu_textile_documents", "get_database_schema", "query_fashion_database", "search_web"}
    assert "| 40 |" in text["read"]
    assert "GUARDRAIL_BLOCKED" in text["write"]
