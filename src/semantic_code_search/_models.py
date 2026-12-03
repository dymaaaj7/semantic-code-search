"""Data models of the package."""

from enum import StrEnum

from pydantic import BaseModel


class EntityKind(StrEnum):
    """Kind of code entity extracted from a source file."""

    FUNCTION = "function"
    METHOD = "method"
    CLASS = "class"


class CodeEntity(BaseModel):
    """A function, method or class extracted from a source file."""

    file_path: str
    """Path of the file, relative to the repository root, using ``/``."""

    kind: EntityKind
    """Whether the entity is a function, method or class."""

    name: str
    """Short name, e.g. ``save``."""

    qualified_name: str
    """Name including enclosing classes and functions, e.g. ``Repo.save``."""

    signature: str
    """Definition line(s) without the body, e.g. ``def save(self) -> None``."""

    docstring: str | None
    """Docstring, if the entity has one."""

    decorators: list[str]
    """Decorator expressions without the leading ``@``."""

    start_line: int
    """First line of the entity (1-based, includes decorators)."""

    end_line: int
    """Last line of the entity (1-based, inclusive)."""

    code: str
    """Full source code of the entity."""


class StoredEntity(CodeEntity):
    """A code entity as stored in the index."""

    id: int
    """Identifier of the entity in the index, assigned by SQLite."""


class SearchResult(BaseModel):
    """A stored entity together with its similarity to the search query."""

    entity: StoredEntity
    """The matching entity."""

    score: float
    """Cosine similarity between the query and the entity, in ``[-1, 1]``.

    Higher is more similar. Only meaningful for ranking results of the same
    model, not as an absolute threshold.
    """


class IndexStats(BaseModel):
    """Summary of a single indexing run."""

    files_scanned: int = 0
    """Number of source files found in the repository."""

    files_indexed: int = 0
    """Number of new or changed files that were (re)indexed."""

    files_unchanged: int = 0
    """Number of files skipped because their content did not change."""

    files_removed: int = 0
    """Number of files removed from the index because they were deleted."""

    files_failed: int = 0
    """Number of files that could not be read."""

    entities_indexed: int = 0
    """Number of entities written during this run."""

    total_entities: int = 0
    """Number of entities in the index after this run."""
