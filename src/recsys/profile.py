"""Recommend products for a user from the embeddings of their history."""

from recsys.index import CosineIndex
from recsys.models import Interaction

KIND_WEIGHTS = {"view": 1.0, "click": 2.0, "cart": 3.0, "purchase": 5.0}


def user_profile(
    index: CosineIndex, history: list[Interaction], weights: dict[str, float] = KIND_WEIGHTS
) -> list[float]:
    """Weighted mean of the vectors of the products in a user's history.

    Products missing from the index are ignored.
    """
    known = [item for item in history if item.product_id in index.position]
    if not known:
        raise ValueError("no interactions with products in the index")
    total = sum(weights[item.kind] for item in known)
    size = len(index.vector(known[0].product_id))
    profile = [0.0] * size
    for item in known:
        weight = weights[item.kind] / total
        for i, value in enumerate(index.vector(item.product_id)):
            profile[i] += weight * value
    return profile


def recommend_for_user(
    index: CosineIndex,
    interactions: list[Interaction],
    user_id: str,
    k: int = 10,
    allowed: set[str] | None = None,
) -> list[tuple[str, float]]:
    """Return the k products closest to the user's profile that they have not seen."""
    history = [item for item in interactions if item.user_id == user_id]
    profile = user_profile(index, history)
    seen = {item.product_id for item in history}
    candidates = set(index.ids) if allowed is None else set(allowed)
    return index.search(profile, k, candidates - seen)
