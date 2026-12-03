import numpy as np

from semantic_code_search import Embedder, TransformerEmbedder


def test_transformer_embedder_understands_meaning(
    embedder: TransformerEmbedder,
) -> None:
    assert isinstance(embedder, Embedder)
    code_hash, code_cart, query = embedder.embed(
        [
            (
                "def hash_password(pw, salt):\n"
                "    return hashlib.pbkdf2_hmac('sha256', pw, salt, 100000)"
            ),
            "def total(items):\n    return sum(i.price * i.qty for i in items)",
            "securely store user credentials",
        ],
    )
    np.testing.assert_allclose(np.linalg.norm(query), 1.0, rtol=1e-5)
    assert query @ code_hash > query @ code_cart


def test_transformer_padding_does_not_change_embedding(
    embedder: TransformerEmbedder,
) -> None:
    short = "def add(a, b): return a + b"
    alone = embedder.embed([short])[0]
    batched = embedder.embed([short, "x " * 200])[0]
    np.testing.assert_allclose(alone, batched, atol=1e-4)
