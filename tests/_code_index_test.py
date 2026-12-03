from pathlib import Path

import pytest

from .conftest import SAMPLE_FILES
from semantic_code_search import (
    CodeIndex,
    EntityKind,
    HashingEmbedder,
    TransformerEmbedder,
)


def test_index_skips_excluded_dirs(indexed: CodeIndex) -> None:
    assert indexed.find_by_name("should_not_be_indexed") == []
    paths = {e.file_path for e in indexed.find_by_name("Cart")}
    assert paths == {"shop/cart.py"}


def test_index_stats(code_index: CodeIndex, repo: Path) -> None:
    stats = code_index.index(repo)
    assert stats.files_scanned == SAMPLE_FILES
    assert stats.files_indexed == SAMPLE_FILES
    assert stats.entities_indexed == stats.total_entities > 0
    assert code_index.repo_root == repo.resolve()


def test_reindex_is_incremental(indexed: CodeIndex, repo: Path) -> None:
    before = indexed.count_entities()
    stats = indexed.index(repo)
    assert stats.files_indexed == 0
    assert stats.files_unchanged == SAMPLE_FILES
    assert indexed.count_entities() == before, "Entities were duplicated."


def test_reindex_picks_up_changes(indexed: CodeIndex, repo: Path) -> None:
    cart = repo / "shop" / "cart.py"
    cart.write_text(cart.read_text() + "\n\ndef checkout():\n    pass\n")
    (repo / "shop" / "auth.py").unlink()

    stats = indexed.index(repo)

    assert stats.files_indexed == 1
    assert stats.files_removed == 1
    assert indexed.find_by_name("checkout")
    assert indexed.find_by_name("hash_password") == []


def test_force_reindexes_everything(indexed: CodeIndex, repo: Path) -> None:
    before = indexed.count_entities()
    stats = indexed.index(repo, force=True)
    assert stats.files_indexed == SAMPLE_FILES
    assert indexed.count_entities() == before


def test_indexing_another_repo_replaces_index(
    indexed: CodeIndex,
    tmp_path: Path,
) -> None:
    other = tmp_path / "other"
    other.mkdir()
    (other / "x.py").write_text("def only_here():\n    pass\n")
    indexed.index(other)
    assert indexed.find_by_name("Cart") == []
    assert indexed.count_entities() == 1


def test_index_rejects_missing_dir(
    code_index: CodeIndex,
    tmp_path: Path,
) -> None:
    with pytest.raises(NotADirectoryError):
        code_index.index(tmp_path / "missing")


def test_search_ranks_relevant_entity_first(indexed: CodeIndex) -> None:
    results = indexed.search("hash password", limit=3)
    assert results[0].entity.qualified_name == "hash_password"
    scores = [r.score for r in results]
    assert scores == sorted(scores, reverse=True)


def test_search_filters(indexed: CodeIndex) -> None:
    methods = indexed.search("cart", limit=50, kind=EntityKind.METHOD)
    assert methods
    assert all(r.entity.kind is EntityKind.METHOD for r in methods)

    in_auth = indexed.search("cart", limit=50, path_prefix="shop/auth")
    assert in_auth
    assert all(r.entity.file_path == "shop/auth.py" for r in in_auth)


def test_search_limit_and_empty_query(indexed: CodeIndex) -> None:
    assert len(indexed.search("password", limit=2)) == 2  # noqa: PLR2004
    with pytest.raises(ValueError, match="empty"):
        indexed.search("   ")


def test_search_empty_index(code_index: CodeIndex) -> None:
    assert code_index.search("anything") == []


def test_get_entity_roundtrip(indexed: CodeIndex) -> None:
    hit = indexed.search("shopping cart total", limit=1)[0].entity
    fetched = indexed.get_entity(hit.id)
    assert fetched == hit
    assert indexed.get_entity(999_999) is None


def test_find_by_qualified_name(indexed: CodeIndex) -> None:
    [login] = indexed.find_by_name("SessionManager.login")
    assert login.kind is EntityKind.METHOD
    assert indexed.find_by_name("login", file_path="shop/cart.py") == []


def test_changing_model_resets_index(
    indexed: CodeIndex,
    repo: Path,
    tmp_path: Path,
) -> None:
    indexed.close()
    with CodeIndex(tmp_path / "index.db", HashingEmbedder()) as other:
        with pytest.raises(RuntimeError, match="index the repository again"):
            other.search("cart")
        other.index(repo)
        assert other.search("cart")


def test_index_persists_between_opens(
    indexed: CodeIndex,
    repo: Path,
    tmp_path: Path,
    embedder: TransformerEmbedder,
) -> None:
    count = indexed.count_entities()
    indexed.close()
    with CodeIndex(tmp_path / "index.db", embedder) as reopened:
        assert reopened.count_entities() == count
        assert reopened.index(repo).files_unchanged == SAMPLE_FILES
