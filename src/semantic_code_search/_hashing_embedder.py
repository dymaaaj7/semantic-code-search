"""Bag-of-words embedding with the hashing trick."""

import hashlib
import re
from collections.abc import Sequence

import numpy as np

from ._embedder_base import Vectors, normalize

_TOKEN_RE = re.compile(r"[A-Za-z]+|\d+")
_CAMEL_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+")


class HashingEmbedder:
    """Bag-of-words embedder using the hashing trick.

    It matches shared words only, not meaning. It is the baseline of the
    evaluation and an offline option of the command-line interface.
    """

    def __init__(self, dimension: int = 512) -> None:
        """Initialize the instance.

        Parameters
        ----------
        dimension
            Size of the vectors.
        """
        self._dimension = dimension

    @property
    def model_name(self) -> str:
        """Get the model identifier."""
        return f"hashing-{self._dimension}"

    def embed(self, texts: Sequence[str]) -> Vectors:
        """Embed ``texts`` as hashed counts of their words.

        Words are split on ``snake_case`` and ``CamelCase``.

        Parameters
        ----------
        texts
            Texts to embed.

        Returns
        -------
        Vectors
            One L2-normalized row per text.
        """
        vectors = np.zeros((len(texts), self._dimension), dtype=np.float32)
        for row, text in enumerate(texts):
            for token in (
                part.lower()
                for word in _TOKEN_RE.findall(text)
                for part in _CAMEL_RE.findall(word)
            ):
                digest = hashlib.blake2b(token.encode(), digest_size=8).digest()
                vectors[row, int.from_bytes(digest) % self._dimension] += 1.0
        return normalize(vectors)
