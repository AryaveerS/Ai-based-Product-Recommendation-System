"""Content-based recommendations from an embedding index."""

from recsys.index import CosineIndex


def recommend_similar(index: CosineIndex, product_id: str, k: int = 10) -> list[tuple[str, float]]:
    """Return the k products most similar to `product_id`, never including itself."""
    if product_id not in index.position:
        raise ValueError(f"Unknown product_id: {product_id!r}")
    if k < 1:
        raise ValueError("k must be at least 1")
    results = index.search(index.vector(product_id), k + 1)
    return [(other, score) for other, score in results if other != product_id][:k]
