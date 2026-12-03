"""Command-line interface: ``code-search index|search|serve|mcp``."""

import argparse
import logging
import os
import sys
from collections.abc import Sequence
from pathlib import Path

import uvicorn

from ._api import create_app
from ._code_index import MAX_SEARCH_LIMIT, CodeIndex
from ._hashing_embedder import HashingEmbedder
from ._mcp_server import create_mcp_server
from ._models import EntityKind
from ._transformer_embedder import DEFAULT_MODEL, TransformerEmbedder
from ._version import __version__

DEFAULT_DB = "code_search.db"
"""Index file used when neither ``--db`` nor ``CODE_SEARCH_DB`` is given."""

HASHING_MODEL = "hashing"
"""Value of ``--model`` that selects the offline bag-of-words baseline."""


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command-line interface.

    Logs go to stderr, because stdout carries the MCP protocol messages.

    Parameters
    ----------
    argv
        Command-line arguments. If ``None``, ``sys.argv`` is used.

    Returns
    -------
    int
        Exit code: 0 on success, 1 if a search found nothing, 2 on error.
    """
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--db",
        default=os.environ.get("CODE_SEARCH_DB", DEFAULT_DB),
        help="SQLite index file (env: CODE_SEARCH_DB, default: %(default)s)",
    )
    common.add_argument(
        "--model",
        default=os.environ.get("CODE_SEARCH_MODEL", DEFAULT_MODEL),
        help=(
            "embedding model: a Hugging Face id, or 'hashing' for an offline "
            "lexical baseline (env: CODE_SEARCH_MODEL, default: %(default)s)"
        ),
    )
    common.add_argument(
        "--log-level",
        default=os.environ.get("CODE_SEARCH_LOG_LEVEL", "WARNING"),
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )

    parser = argparse.ArgumentParser(
        prog="code-search",
        description="Index code repositories and search them by meaning.",
    )
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)

    index = sub.add_parser("index", parents=[common], help="index a repository")
    index.add_argument("repo", type=Path, help="repository root")
    index.add_argument(
        "--force",
        action="store_true",
        help="re-index all files, even unchanged ones",
    )

    search = sub.add_parser("search", parents=[common], help="search the index")
    search.add_argument("query", help="natural-language query")
    search.add_argument("-n", "--limit", type=int, default=5)
    search.add_argument("--kind", choices=[k.value for k in EntityKind])
    search.add_argument("--path", dest="path_prefix", help="path prefix filter")

    serve = sub.add_parser("serve", parents=[common], help="run the HTTP API")
    serve.add_argument("--repo", type=Path, help="default repository")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)

    mcp = sub.add_parser(
        "mcp",
        parents=[common],
        help="run the MCP server over stdio",
    )
    mcp.add_argument(
        "--repo",
        type=Path,
        help=(
            "repository to bring up to date at startup (only changed files "
            "are processed) and to use as default"
        ),
    )

    args = parser.parse_args(argv)
    logging.basicConfig(
        level=args.log_level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
    )
    embedder = (
        HashingEmbedder()
        if args.model == HASHING_MODEL
        else TransformerEmbedder(args.model)
    )
    try:
        with CodeIndex(args.db, embedder) as code_index:
            if args.command == "index":
                stats = code_index.index(args.repo, force=args.force)
                print(
                    f"Indexed {stats.files_indexed} file(s) "
                    f"({stats.entities_indexed} entities), "
                    f"{stats.files_unchanged} unchanged, "
                    f"{stats.files_removed} removed, "
                    f"{stats.files_failed} failed. "
                    f"Total entities: {stats.total_entities}",
                )
            elif args.command == "search":
                results = code_index.search(
                    args.query,
                    max(1, min(args.limit, MAX_SEARCH_LIMIT)),
                    kind=None if args.kind is None else EntityKind(args.kind),
                    path_prefix=args.path_prefix,
                )
                if not results:
                    print("No results.")
                    return 1
                for result in results:
                    e = result.entity
                    print(
                        f"{result.score:.3f}  {e.file_path}:{e.start_line}  "
                        f"{e.kind.value} {e.qualified_name}",
                    )
            elif args.command == "serve":
                uvicorn.run(
                    create_app(code_index, default_repo=args.repo),
                    host=args.host,
                    port=args.port,
                    log_config=None,
                )
            else:
                if args.repo is not None:
                    code_index.index(args.repo)
                create_mcp_server(code_index, default_repo=args.repo).run(
                    "stdio",
                )
    except (NotADirectoryError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
