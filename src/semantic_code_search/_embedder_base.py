"""Interface of the embedders: turning texts into vectors."""

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

import numpy as np
import numpy.typing as npt

Vectors = npt.NDArray[np.float32]
"""2-D array of shape ``(n, dimension)`` holding L2-normalized rows."""


@runtime_checkable
class Embedder(Protocol):
    """Turns text into L2-normalized embedding vectors."""

    @property
    def model_name(self) -> str:
        """Get the model identifier; stored in the index to detect changes."""
        ...

    def embed(self, texts: Sequence[str]) -> Vectors:
        """Embed ``texts``.

        Parameters
        ----------
        texts
            Texts to embed.

        Returns
        -------
        Vectors
            One L2-normalized row per text.
        """
        ...


def normalize(vectors: Vectors) -> Vectors:
    """Scale every row of ``vectors`` to length 1.

    Rows of zeros stay zeros.

    Parameters
    ----------
    vectors
        Vectors to normalize.

    Returns
    -------
    Vectors
        The normalized vectors.
    """
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (vectors / norms).astype(np.float32)
