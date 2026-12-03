"""Shared test fixtures."""

import shutil
from collections.abc import Iterator
from pathlib import Path

import pytest

from semantic_code_search import CodeIndex, TransformerEmbedder

FIXTURE_REPO = Path(__file__).parent / "fixtures" / "sample_repo"

SAMPLE_FILES = 2
"""Python files in the sample repository that get indexed."""


@pytest.fixture(scope="session")
def embedder() -> TransformerEmbedder:
    """Get the embedding model, loaded once for all tests."""
    return TransformerEmbedder()


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """Copy the sample repository to a writable directory."""
    target = tmp_path / "repo"
    shutil.copytree(FIXTURE_REPO, target)
    return target


@pytest.fixture
def code_index(
    tmp_path: Path,
    embedder: TransformerEmbedder,
) -> Iterator[CodeIndex]:
    """Create an empty index that uses the embedding model."""
    with CodeIndex(tmp_path / "index.db", embedder) as code_index:
        yield code_index


@pytest.fixture
def indexed(code_index: CodeIndex, repo: Path) -> CodeIndex:
    """Index the sample repository."""
    code_index.index(repo)
    return code_index
