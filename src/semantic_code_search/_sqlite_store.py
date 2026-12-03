"""SQLite storage of code entities and their embeddings."""

import json
import sqlite3
import threading
from collections.abc import Iterable, Sequence
from pathlib import Path
from types import TracebackType
from typing import Self

import numpy as np
import numpy.typing as npt

from ._embedder_base import Vectors
from ._models import CodeEntity, EntityKind, StoredEntity

SCHEMA_VERSION = "2"
"""Version of the database layout; a database with another one is rejected."""

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS files (
    path   TEXT PRIMARY KEY,
    sha256 TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS entities (
    id             INTEGER PRIMARY KEY,
    file_path      TEXT NOT NULL REFERENCES files(path) ON DELETE CASCADE,
    kind           TEXT NOT NULL,
    name           TEXT NOT NULL,
    qualified_name TEXT NOT NULL,
    signature      TEXT NOT NULL,
    docstring      TEXT,
    decorators     TEXT NOT NULL,
    start_line     INTEGER NOT NULL,
    end_line       INTEGER NOT NULL,
    code           TEXT NOT NULL,
    embedding      BLOB NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_entities_name ON entities(name);
CREATE INDEX IF NOT EXISTS idx_entities_file ON entities(file_path);
"""

_ENTITY_COLUMNS = (
    "id, file_path, kind, name, qualified_name, signature, docstring, "
    "decorators, start_line, end_line, code"
)


class _VectorCache:
    """In-memory copy of all embeddings, rebuilt lazily after writes."""

    def __init__(
        self,
        ids: npt.NDArray[np.int64],
        kinds: npt.NDArray[np.str_],
        paths: npt.NDArray[np.str_],
        matrix: Vectors,
    ) -> None:
        self.ids = ids
        self.kinds = kinds
        self.paths = paths
        self.matrix = matrix


class SQLiteStore:
    """Persists code entities and their embeddings in a SQLite file.

    Search is brute-force cosine similarity over all embeddings, kept in
    memory between searches. All methods are thread-safe.
    """

    def __init__(self, db_path: str | Path) -> None:
        """Initialize the instance, opening the database at ``db_path``.

        Parameters
        ----------
        db_path
            SQLite database file; created if it does not exist.
        """
        self._db_path = str(db_path)
        if self._db_path != ":memory:":
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._conn.execute("PRAGMA journal_mode = WAL")
        self._lock = threading.RLock()
        self._cache: _VectorCache | None = None
        with self._lock, self._conn:
            self._conn.executescript(_SCHEMA)
            stored = self.get_meta("schema_version")
            if stored is None:
                self._set_meta("schema_version", SCHEMA_VERSION)
            elif stored != SCHEMA_VERSION:
                raise RuntimeError(
                    f"Database {self._db_path} uses schema version {stored}, "
                    f"expected {SCHEMA_VERSION}. Delete it and index again.",
                )

    @property
    def db_path(self) -> str:
        """Get the path of the database file."""
        return self._db_path

    def __enter__(self) -> Self:
        """Return the store itself."""
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        """Close the store."""
        self.close()

    def close(self) -> None:
        """Close the database connection."""
        with self._lock:
            self._conn.close()

    def get_meta(self, key: str) -> str | None:
        """Get a metadata value.

        Parameters
        ----------
        key
            Name of the value.

        Returns
        -------
        str | None
            The value, or ``None`` if it is not set.
        """
        with self._lock:
            row = self._conn.execute(
                "SELECT value FROM meta WHERE key = ?",
                (key,),
            ).fetchone()
        return None if row is None else str(row["value"])

    def set_meta(self, key: str, value: str) -> None:
        """Set a metadata value.

        Parameters
        ----------
        key
            Name of the value.
        value
            The value.
        """
        with self._lock, self._conn:
            self._set_meta(key, value)

    def get_file_hashes(self) -> dict[str, str]:
        """Get ``{relative path: sha256}`` for every indexed file."""
        with self._lock:
            rows = self._conn.execute("SELECT path, sha256 FROM files")
            return {row["path"]: row["sha256"] for row in rows}

    def replace_file(
        self,
        file_path: str,
        sha256: str,
        entities: Sequence[CodeEntity],
        embeddings: Vectors,
    ) -> None:
        """Atomically replace everything stored for ``file_path``.

        Parameters
        ----------
        file_path
            Path of the file, relative to the repository root.
        sha256
            Hash of the file content.
        entities
            Entities in the file.
        embeddings
            One embedding per entity.
        """
        if len(entities) != len(embeddings):
            raise ValueError("Need exactly one embedding per entity")
        with self._lock, self._conn:
            self._conn.execute("DELETE FROM files WHERE path = ?", (file_path,))
            self._conn.execute(
                "INSERT INTO files (path, sha256) VALUES (?, ?)",
                (file_path, sha256),
            )
            self._conn.executemany(
                "INSERT INTO entities (file_path, kind, name, qualified_name, "
                "signature, docstring, decorators, start_line, end_line, code, "
                "embedding) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    (
                        e.file_path,
                        e.kind.value,
                        e.name,
                        e.qualified_name,
                        e.signature,
                        e.docstring,
                        json.dumps(e.decorators),
                        e.start_line,
                        e.end_line,
                        e.code,
                        np.asarray(vector, dtype=np.float32).tobytes(),
                    )
                    for e, vector in zip(entities, embeddings, strict=True)
                ],
            )
            self._cache = None

    def remove_files(self, file_paths: Iterable[str]) -> None:
        """Remove files and their entities from the index.

        Parameters
        ----------
        file_paths
            Paths of the files, relative to the repository root.
        """
        with self._lock, self._conn:
            self._conn.executemany(
                "DELETE FROM files WHERE path = ?",
                [(path,) for path in file_paths],
            )
            self._cache = None

    def clear(self) -> None:
        """Remove all files and entities; metadata is kept."""
        with self._lock, self._conn:
            self._conn.execute("DELETE FROM files")
            self._cache = None

    def count(self) -> int:
        """Get the number of stored entities."""
        with self._lock:
            row = self._conn.execute("SELECT COUNT(*) FROM entities").fetchone()
        return int(row[0])

    def get(self, entity_id: int) -> StoredEntity | None:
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
        found = self.get_many([entity_id])
        return found[0] if found else None

    def get_many(self, entity_ids: Sequence[int]) -> list[StoredEntity]:
        """Get the entities with the given IDs.

        Parameters
        ----------
        entity_ids
            IDs of the entities.

        Returns
        -------
        list[StoredEntity]
            The entities, in the order of ``entity_ids``; missing ones are
            skipped.
        """
        if not entity_ids:
            return []
        placeholders = ",".join("?" * len(entity_ids))
        with self._lock:
            rows = self._conn.execute(
                f"SELECT {_ENTITY_COLUMNS} FROM entities "  # noqa: S608
                f"WHERE id IN ({placeholders})",
                list(entity_ids),
            ).fetchall()
        by_id = {row["id"]: _row_to_entity(row) for row in rows}
        return [by_id[i] for i in entity_ids if i in by_id]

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
        query = (
            f"SELECT {_ENTITY_COLUMNS} FROM entities "  # noqa: S608
            "WHERE (name = ? OR qualified_name = ?)"
        )
        params: list[str] = [name, name]
        if file_path is not None:
            query += " AND file_path = ?"
            params.append(file_path)
        query += " ORDER BY file_path, start_line"
        with self._lock:
            rows = self._conn.execute(query, params).fetchall()
        return [_row_to_entity(row) for row in rows]

    def search(
        self,
        query: Vectors,
        limit: int,
        *,
        kind: EntityKind | None = None,
        path_prefix: str | None = None,
    ) -> list[tuple[StoredEntity, float]]:
        """Find the entities most similar to ``query``.

        Parameters
        ----------
        query
            Normalized query vector, of shape ``(dimension,)``.
        limit
            Maximum number of results.
        kind
            Only return entities of this kind.
        path_prefix
            Only return entities in files under this path, e.g.
            ``"src/auth/"``.

        Returns
        -------
        list[tuple[StoredEntity, float]]
            Entities with their cosine similarity, best first.
        """
        with self._lock:
            if self._cache is None:
                rows = self._conn.execute(
                    "SELECT id, kind, file_path, embedding FROM entities ORDER BY id",
                ).fetchall()
                if rows:
                    matrix = np.vstack(
                        [
                            np.frombuffer(r["embedding"], np.float32)
                            for r in rows
                        ],
                    )
                else:
                    matrix = np.zeros((0, 0), dtype=np.float32)
                self._cache = _VectorCache(
                    ids=np.array([r["id"] for r in rows], dtype=np.int64),
                    kinds=np.array([r["kind"] for r in rows], dtype=np.str_),
                    paths=np.array(
                        [r["file_path"] for r in rows],
                        dtype=np.str_,
                    ),
                    matrix=matrix,
                )
            cache = self._cache
        if limit <= 0 or len(cache.ids) == 0:
            return []
        scores = cache.matrix @ np.asarray(query, dtype=np.float32)
        mask = np.ones(len(scores), dtype=bool)
        if kind is not None:
            mask &= cache.kinds == kind.value
        if path_prefix:
            mask &= np.char.startswith(cache.paths, path_prefix)
        candidates = np.flatnonzero(mask)
        if len(candidates) == 0:
            return []
        if len(candidates) > limit:
            top = np.argpartition(-scores[candidates], limit - 1)[:limit]
            candidates = candidates[top]
        order = candidates[np.argsort(-scores[candidates], kind="stable")]
        entities = self.get_many([int(cache.ids[i]) for i in order])
        score_by_id = {int(cache.ids[i]): float(scores[i]) for i in order}
        return [(e, score_by_id[e.id]) for e in entities]

    def _set_meta(self, key: str, value: str) -> None:
        self._conn.execute(
            "INSERT INTO meta (key, value) VALUES (?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, value),
        )


def _row_to_entity(row: sqlite3.Row) -> StoredEntity:
    return StoredEntity(
        id=row["id"],
        file_path=row["file_path"],
        kind=EntityKind(row["kind"]),
        name=row["name"],
        qualified_name=row["qualified_name"],
        signature=row["signature"],
        docstring=row["docstring"],
        decorators=json.loads(row["decorators"]),
        start_line=row["start_line"],
        end_line=row["end_line"],
        code=row["code"],
    )
