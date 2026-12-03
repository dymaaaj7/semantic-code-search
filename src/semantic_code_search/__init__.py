"""Index code repositories and search them by meaning."""

from ._api import create_app
from ._code_index import EXCLUDED_DIRS, MAX_SEARCH_LIMIT, CodeIndex
from ._embedder_base import Embedder, Vectors, normalize
from ._hashing_embedder import HashingEmbedder
from ._mcp_server import create_mcp_server
from ._models import (
    CodeEntity,
    EntityKind,
    IndexStats,
    SearchResult,
    StoredEntity,
)
from ._python_parser import PythonParser
from ._sqlite_store import SCHEMA_VERSION, SQLiteStore
from ._transformer_embedder import DEFAULT_MODEL, TransformerEmbedder
from ._version import __version__
