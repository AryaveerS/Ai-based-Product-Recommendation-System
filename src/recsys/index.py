"""Cosine-similarity index over embeddings."""

import json
import math
from pathlib import Path


def _normalize(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(value * value for value in vector))
    return [value / norm for value in vector] if norm else vector


class CosineIndex:
    """Find the items whose vectors are closest in angle to a query vector."""

    def __init__(self, ids: list[str], vectors: list[list[float]]):
        if len(ids) != len(vectors):
            raise ValueError("ids and vectors must have the same length")
        if len(set(ids)) != len(ids):
            raise ValueError("ids must be unique")
        if len({len(vector) for vector in vectors}) > 1:
            raise ValueError("all vectors must have the same length")
        self.ids = ids
        self.vectors = [_normalize(vector) for vector in vectors]
        self.position = {item_id: i for i, item_id in enumerate(ids)}

    @classmethod
    def from_file(cls, path: Path) -> "CosineIndex":
        """Load the JSON written by `recsys embed`."""
        saved = json.loads(Path(path).read_text())
        return cls(saved["product_ids"], saved["vectors"])

    def vector(self, item_id: str) -> list[float]:
        return self.vectors[self.position[item_id]]

    def search(
        self, query: list[float], k: int = 10, allowed: set[str] | None = None
    ) -> list[tuple[str, float]]:
        """Return up to k (id, similarity) pairs, most similar first.

        If `allowed` is given, only those ids are ranked.
        """
        if k < 1:
            raise ValueError("k must be at least 1")
        if self.vectors and len(query) != len(self.vectors[0]):
            raise ValueError("query length does not match the index")
        query = _normalize(query)
        scores = [sum(a * b for a, b in zip(query, vector, strict=True)) for vector in self.vectors]
        pairs = zip(self.ids, scores, strict=True)
        if allowed is not None:
            pairs = (pair for pair in pairs if pair[0] in allowed)
        return sorted(pairs, key=lambda pair: (-pair[1], pair[0]))[:k]
