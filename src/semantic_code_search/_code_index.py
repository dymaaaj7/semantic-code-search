"""Indexing a repository and searching it by meaning."""

import hashlib
import logging
import os
from pathlib import Path
from types import TracebackType
from typing import Self

from ._embedder_base import Embedder
from ._models import EntityKind, IndexStats, SearchResult, StoredEntity
from ._python_parser import PythonParser
from ._sqlite_store import SQLiteStore

logger = logging.getLogger(__name__)

MAX_SEARCH_LIMIT = 50
"""Upper bound on the number of results returned by one search."""

EXCLUDED_DIRS = frozenset(
    {
        "venv",
        "env",
        "__pycache__",
        "node_modules",
        "build",
        "dist",
        "site-packages",
    },
)
"""Directory names that are never scanned, besides hidden ones."""


class CodeIndex:
    """Indexes a repository and searches it by meaning.

    One ``CodeIndex`` (and one database file) holds one repository. Indexing
    is incremental: only changed files are parsed and embedded again.
    """

    def __init__(self, db_path: str | Path, embedder: Embedder) -> None:
        """Initialize the instance, opening the index stored at ``db_path``.

        Parameters
        ----------
        db_path
            SQLite database file; created if it does not exist.
        embedder
            Model used to embed both code and queries.
        """
        self._store = SQLiteStore(db_path)
        self._embedder = embedder
        self._parser = PythonParser()

    def __enter__(self) -> Self:
        """Return the index itself."""
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        """Close the index."""
        self.close()

    def close(self) -> None:
        """Close the underlying database."""
        self._store.close()

    @property
    def repo_root(self) -> Path | None:
        """Get the root of the indexed repository, or ``None`` if nothing is indexed."""
        value = self._store.get_meta("repo_root")
        return None if value is None else Path(value)

    def count_entities(self) -> int:
        """Get the number of indexed entities."""
        return self._store.count()

    def index(
        self,
        repo_path: str | Path,
        *,
        force: bool = False,
    ) -> IndexStats:
        """Index (or update the index of) the repository at ``repo_path``.

        Python files are found under ``repo_path``, skipping hidden directories,
        ``*.egg-info`` directories and :data:`EXCLUDED_DIRS`. The index is
        cleared first if the repository or the embedding model changed, because
        their vectors can't be mixed. Each entity is embedded with its kind,
        name, path, signature and docstring ahead of its code, because the
        model cuts off long inputs.

        Parameters
        ----------
        repo_path
            Repository root directory.
        force
            If ``True``, re-index every file, even unchanged ones.

        Returns
        -------
        IndexStats
            How many files were indexed, unchanged, removed and failed.

        Raises
        ------
        NotADirectoryError
            If ``repo_path`` is not a directory.
        """
        root = Path(repo_path).expanduser().resolve()
        if not root.is_dir():
            raise NotADirectoryError(f"Not a directory: {root}")

        old_root = self._store.get_meta("repo_root")
        old_model = self._store.get_meta("embedding_model")
        model = self._embedder.model_name
        if force:
            self._store.clear()
        elif old_root is not None and old_root != str(root):
            logger.info(
                "Repository changed (%s -> %s), rebuilding",
                old_root,
                root,
            )
            self._store.clear()
        elif old_model is not None and old_model != model:
            logger.info(
                "Model changed (%s -> %s), rebuilding",
                old_model,
                model,
            )
            self._store.clear()
        self._store.set_meta("repo_root", str(root))
        self._store.set_meta("embedding_model", model)

        stats = IndexStats()
        known = self._store.get_file_hashes()
        seen: set[str] = set()

        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = sorted(
                d
                for d in dirnames
                if d not in EXCLUDED_DIRS
                and not d.startswith(".")
                and not d.endswith(".egg-info")
            )
            for filename in sorted(filenames):
                path = Path(dirpath) / filename
                if path.suffix != ".py" or not path.is_file():
                    continue
                stats.files_scanned += 1
                rel_path = path.relative_to(root).as_posix()
                seen.add(rel_path)
                try:
                    source = path.read_bytes()
                except OSError as exc:
                    logger.warning("Could not read %s: %s", rel_path, exc)
                    stats.files_failed += 1
                    continue

                sha256 = hashlib.sha256(source).hexdigest()
                if known.get(rel_path) == sha256:
                    stats.files_unchanged += 1
                    continue

                entities = self._parser.parse(source, rel_path)
                embeddings = self._embedder.embed(
                    [
                        "\n".join(
                            [
                                f"{e.kind.value} {e.qualified_name}",
                                f"file: {e.file_path}",
                                e.signature,
                                *([e.docstring] if e.docstring else []),
                                e.code,
                            ],
                        )
                        for e in entities
                    ],
                )
                self._store.replace_file(rel_path, sha256, entities, embeddings)
                stats.files_indexed += 1
                stats.entities_indexed += len(entities)
                logger.debug(
                    "Indexed %s (%d entities)",
                    rel_path,
                    len(entities),
                )

        removed = set(known) - seen
        self._store.remove_files(removed)
        stats.files_removed = len(removed)
        stats.total_entities = self._store.count()
        logger.info("Indexed %s: %s", root, stats)
        return stats

    def search(
        self,
        query: str,
        limit: int = 5,
        *,
        kind: EntityKind | None = None,
        path_prefix: str | None = None,
    ) -> list[SearchResult]:
        """Find the entities most relevant to a natural-language ``query``.

        Parameters
        ----------
        query
            What to look for, e.g. ``"where are passwords hashed"``.
        limit
            Maximum number of results, at most ``MAX_SEARCH_LIMIT``.
        kind
            Only return entities of this kind.
        path_prefix
            Only return entities in files under this path.

        Returns
        -------
        list[SearchResult]
            Matching entities, best first.

        Raises
        ------
        ValueError
            If ``query`` is empty.
        """
        if not query.strip():
            raise ValueError("Query must not be empty")
        model = self._store.get_meta("embedding_model")
        if model is not None and model != self._embedder.model_name:
            raise RuntimeError(
                f"Index was built with {model!r} but the current embedder is "
                f"{self._embedder.model_name!r}; index the repository again.",
            )
        vector = self._embedder.embed([query])[0]
        hits = self._store.search(
            vector,
            min(limit, MAX_SEARCH_LIMIT),
            kind=kind,
            path_prefix=path_prefix,
        )
        return [SearchResult(entity=e, score=s) for e, s in hits]

    def get_entity(self, entity_id: int) -> StoredEntity | None:
        """Get the entity with the given ID.

        Parameters
        ----------
        entity_id
            ID of the entity.

        Returns
        -------
        StoredEntity | None
            The entity, or ``None`` if there is none with this ID.
        """
        return self._store.get(entity_id)

    def find_by_name(
        self,
        name: str,
        file_path: str | None = None,
    ) -> list[StoredEntity]:
        """Find entities by name.

        Parameters
        ----------
        name
            Short or qualified name.
        file_path
            If given, only look in this file.

        Returns
        -------
        list[StoredEntity]
            Matching entities.
        """
        return self._store.find_by_name(name, file_path)
