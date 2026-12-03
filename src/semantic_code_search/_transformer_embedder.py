"""Embedding texts with a Hugging Face transformer model."""

import logging
import threading
import warnings
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from ._embedder_base import Vectors, normalize

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "jinaai/jina-embeddings-v2-base-code"
"""Embedding model trained on pairs of natural language and code."""


class TransformerEmbedder:
    """Embedder backed by a Hugging Face transformer model.

    The model is downloaded on first use and loaded on the first call to
    :meth:`embed`.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        *,
        max_length: int = 1024,
        batch_size: int = 16,
        device: str | None = None,
    ) -> None:
        """Initialize the instance.

        Parameters
        ----------
        model_name
            Hugging Face model identifier.
        max_length
            Maximum number of tokens per text; the rest is cut off.
        batch_size
            Number of texts per forward pass.
        device
            Torch device, e.g. ``"cuda"``. If ``None``, it is picked
            automatically.
        """
        self._model_name = model_name
        self._max_length = max_length
        self._batch_size = batch_size
        self._device = device
        self._lock = threading.Lock()
        self._tokenizer: Any = None
        self._model: Any = None

    @property
    def model_name(self) -> str:
        """Get the model identifier."""
        return self._model_name

    def embed(self, texts: Sequence[str]) -> Vectors:
        """Embed ``texts``, averaging the vectors of their real tokens.

        Parameters
        ----------
        texts
            Texts to embed.

        Returns
        -------
        Vectors
            One L2-normalized row per text.
        """
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        with self._lock:
            if self._model is None:
                device = self._device or (
                    "cuda" if torch.cuda.is_available() else "cpu"
                )
                logger.info("Loading %s on %s", self._model_name, device)
                self._tokenizer = AutoTokenizer.from_pretrained(
                    self._model_name,
                )
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", message=".*optimum.*")
                    self._model = AutoModel.from_pretrained(
                        self._model_name,
                        trust_remote_code=True,
                    ).to(device)
                self._model.eval()
                self._device = device

        batches: list[Vectors] = []
        with torch.inference_mode():
            for start in range(0, len(texts), self._batch_size):
                inputs = self._tokenizer(
                    list(texts[start : start + self._batch_size]),
                    padding=True,
                    truncation=True,
                    max_length=self._max_length,
                    return_tensors="pt",
                ).to(self._device)
                hidden = self._model(**inputs).last_hidden_state
                mask = inputs["attention_mask"].unsqueeze(-1).to(hidden.dtype)
                summed = (hidden * mask).sum(dim=1)
                counts = mask.sum(dim=1).clamp(min=1e-9)
                batches.append((summed / counts).float().cpu().numpy())
        return normalize(np.concatenate(batches))
