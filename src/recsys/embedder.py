"""Embedding wrapper around a sentence-transformers style model."""

from typing import Protocol


class TextModel(Protocol):
    def encode(self, sentences: list[str]): ...


def pick_device() -> str:
    """Return the best available device: cuda, then mps, then cpu."""
    try:
        import torch
    except ImportError:
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class Embedder:
    """Turn texts into float vectors, encoding in fixed-size batches."""

    def __init__(self, model: TextModel, batch_size: int = 64):
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        self.model = model
        self.batch_size = batch_size

    @classmethod
    def from_pretrained(
        cls, model_name: str, batch_size: int = 64, device: str | None = None
    ) -> "Embedder":
        """Load a sentence-transformers model. Needs the `embeddings` extra.

        The device defaults to the best one available, see `pick_device`.
        """
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as error:
            raise ImportError('Install the extra first: pip install -e ".[embeddings]"') from error
        return cls(SentenceTransformer(model_name, device=device or pick_device()), batch_size)

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors = []
        for start in range(0, len(texts), self.batch_size):
            batch = self.model.encode(texts[start : start + self.batch_size])
            vectors.extend([float(value) for value in row] for row in batch)
        return vectors
