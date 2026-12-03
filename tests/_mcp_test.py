from pathlib import Path

import pytest
from mcp import Client
from mcp_types import TextContent

from semantic_code_search import CodeIndex, create_mcp_server


@pytest.mark.asyncio
async def test_lists_tools(code_index: CodeIndex, repo: Path) -> None:
    async with Client(
        create_mcp_server(code_index, default_repo=repo),
    ) as client:
        tools = {t.name for t in (await client.list_tools()).tools}
    assert tools == {
        "search_code",
        "get_code",
        "find_symbol",
        "index_repository",
    }


@pytest.mark.asyncio
async def test_index_search_and_get_code(
    code_index: CodeIndex,
    repo: Path,
) -> None:
    async with Client(
        create_mcp_server(code_index, default_repo=repo),
    ) as client:
        assert "No results" in await _call(client, "search_code", query="x")

        summary = await _call(client, "index_repository")
        assert "Indexed 2 changed file(s)" in summary

        text = await _call(
            client,
            "search_code",
            query="hash password",
            limit=1,
        )
        assert text.startswith("1. [id=")
        assert "function hash_password (shop/auth.py:6-10)" in text

        entity_id = int(text.split("[id=")[1].split("]")[0])
        code = await _call(client, "get_code", entity_id=entity_id)
        assert "def hash_password" in code

        found = await _call(client, "find_symbol", name="SessionManager.logout")
        assert "method SessionManager.logout" in found


async def _call(client: Client, tool: str, **arguments: object) -> str:
    result = await client.call_tool(tool, arguments)
    assert not result.is_error, result
    [content] = result.content
    assert isinstance(content, TextContent)
    return content.text
