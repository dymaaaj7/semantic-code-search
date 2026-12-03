"""MCP server that lets AI agents search a code index."""

from pathlib import Path
from typing import Literal

import anyio
from mcp.server.mcpserver import MCPServer
from mcp_types import ToolAnnotations

from ._code_index import MAX_SEARCH_LIMIT, CodeIndex
from ._models import EntityKind, StoredEntity
from ._version import __version__

PREVIEW_LINES = 30
"""Lines of code shown per search result; ``get_code`` returns the rest."""

_INSTRUCTIONS = """\
Semantic code search over one indexed repository.

Use `search_code` with a natural-language description ("where are JWT tokens
validated", "retry with exponential backoff") when you do not know the exact
name of what you are looking for. Use `find_symbol` when you know the name.
Results include an id; call `get_code` with it to read the full source.
"""


def create_mcp_server(  # noqa: C901
    code_index: CodeIndex,
    *,
    default_repo: Path | None = None,
) -> MCPServer:
    """Create an MCP server exposing ``code_index`` as tools.

    Parameters
    ----------
    code_index
        Index to search.
    default_repo
        Repository indexed by ``index_repository`` when no path is given.

    Returns
    -------
    MCPServer
        The server.
    """
    server: MCPServer = MCPServer(
        name="code-search",
        title="Semantic Code Search",
        description="Semantic code search over an indexed repository.",
        instructions=_INSTRUCTIONS,
        version=__version__,
    )
    read_only = ToolAnnotations(read_only_hint=True, open_world_hint=False)

    @server.tool(annotations=read_only)
    async def search_code(
        query: str,
        limit: int = 5,
        kind: Literal["function", "method", "class"] | None = None,
        path_prefix: str | None = None,
    ) -> str:
        """Find functions, methods and classes by what they do.

        Parameters
        ----------
        query
            Natural-language description of the code you need.
        limit
            Maximum number of results (1-50).
        kind
            Only return this kind of entity.
        path_prefix
            Only search files under this path, e.g. "src/api/".
        """
        results = await anyio.to_thread.run_sync(
            lambda: code_index.search(
                query,
                max(1, min(limit, MAX_SEARCH_LIMIT)),
                kind=None if kind is None else EntityKind(kind),
                path_prefix=path_prefix,
            ),
        )
        if not results:
            return "No results. Is the repository indexed?"
        blocks = []
        for rank, result in enumerate(results, start=1):
            e = result.entity
            preview = e.code
            lines = e.code.splitlines()
            if len(lines) > PREVIEW_LINES:
                hidden = len(lines) - PREVIEW_LINES
                preview = "\n".join(lines[:PREVIEW_LINES])
                preview += (
                    f"\n# ... {hidden} more lines, use get_code to see all"
                )
            header = f"{rank}. {_summary(e)} score={result.score:.3f}"
            blocks.append(f"{header}\n```python\n{preview}\n```")
        return "\n\n".join(blocks)

    @server.tool(annotations=read_only)
    async def get_code(entity_id: int) -> str:
        """Get the full source code of an entity found by another tool.

        Parameters
        ----------
        entity_id
            The ``id`` shown in search results.
        """
        entity = await anyio.to_thread.run_sync(
            code_index.get_entity,
            entity_id,
        )
        if entity is None:
            return f"No entity with id {entity_id}."
        return f"{_summary(entity)}\n```python\n{entity.code}\n```"

    @server.tool(annotations=read_only)
    async def find_symbol(name: str, file_path: str | None = None) -> str:
        """Look up functions, methods or classes by exact name.

        Parameters
        ----------
        name
            Short name ("save") or qualified name ("Repository.save").
        file_path
            Only look in this file (path relative to the repository).
        """
        entities = await anyio.to_thread.run_sync(
            code_index.find_by_name,
            name,
            file_path,
        )
        if not entities:
            return f"No entity named {name!r}."
        return "\n".join(f"{_summary(e)}\n    {e.signature}" for e in entities)

    @server.tool(
        annotations=ToolAnnotations(
            read_only_hint=False,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=False,
        ),
    )
    async def index_repository(
        path: str | None = None,
        force: bool = False,
    ) -> str:
        """Index the repository so it can be searched.

        Only changed files are processed, so it is cheap to call again after
        editing code.

        Parameters
        ----------
        path
            Repository root. If ``None``, the configured repository is used.
        force
            If ``True``, re-index all files, even unchanged ones.
        """
        repo = path or default_repo or code_index.repo_root
        if repo is None:
            return "No repository configured; pass `path`."
        stats = await anyio.to_thread.run_sync(
            lambda: code_index.index(repo, force=force),
        )
        return (
            f"Indexed {stats.files_indexed} changed file(s), "
            f"{stats.files_unchanged} unchanged, {stats.files_removed} removed, "
            f"{stats.files_failed} failed. "
            f"The index now has {stats.total_entities} entities."
        )

    return server


def _summary(entity: StoredEntity) -> str:
    return (
        f"[id={entity.id}] {entity.kind.value} {entity.qualified_name} "
        f"({entity.file_path}:{entity.start_line}-{entity.end_line})"
    )
