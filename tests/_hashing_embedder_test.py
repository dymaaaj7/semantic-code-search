import numpy as np
import pytest

from semantic_code_search import Embedder, HashingEmbedder


def test_hashing_embedder_is_normalized_and_deterministic() -> None:
    embedder = HashingEmbedder(dimension=64)
    assert isinstance(embedder, Embedder)
    texts = ["parseHTTPRequest body", "", "parse_http_request"]
    a = embedder.embed(texts)
    assert a.shape == (3, 64)
    np.testing.assert_allclose(np.linalg.norm(a[0]), 1.0, rtol=1e-6)
    assert not a[1].any(), "Empty text is not a zero vector."
    np.testing.assert_array_equal(a, embedder.embed(texts))


def test_hashing_embedder_splits_identifiers() -> None:
    embedder = HashingEmbedder()
    camel, snake, other = embedder.embed(
        ["parseHttpRequest", "parse_http_request", "render template"],
    )
    assert camel @ snake == pytest.approx(1.0)
    assert camel @ other < 0.5  # noqa: PLR2004
