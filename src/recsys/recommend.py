"""Content-based recommendations from an embedding index."""

from typing import Protocol

from recsys.index import CosineIndex
from recsys.text import clean_text


class TextEmbedder(Protocol):
    def embed(self, texts: list[str]) -> list[list[float]]: ...


def recommend_similar(
    index: CosineIndex, product_id: str, k: int = 10, allowed: set[str] | None = None
) -> list[tuple[str, float]]:
    """Return the k products most similar to `product_id`, never including itself.

    If `allowed` is given, only those product ids can be returned.
    """
    if product_id not in index.position:
        raise ValueError(f"Unknown product_id: {product_id!r}")
    if k < 1:
        raise ValueError("k must be at least 1")
    results = index.search(index.vector(product_id), k + 1, allowed)
    return [(other, score) for other, score in results if other != product_id][:k]


def search(
    index: CosineIndex,
    embedder: TextEmbedder,
    query: str,
    k: int = 10,
    allowed: set[str] | None = None,
) -> list[tuple[str, float]]:
    """Return the k products closest to a free-text query.

    The query is cleaned and embedded the same way as product text.
    If `allowed` is given, only those product ids can be returned.
    """
    cleaned = clean_text(query)
    if not cleaned:
        raise ValueError("query must not be empty")
    return index.search(embedder.embed([cleaned])[0], k, allowed)
