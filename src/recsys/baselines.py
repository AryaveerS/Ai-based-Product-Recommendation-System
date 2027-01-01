"""Baseline recommenders to compare the real ones against."""

import random
from collections import Counter
from collections.abc import Callable

from recsys.models import Interaction
from recsys.profile import KIND_WEIGHTS


def _seen_by_user(train: list[Interaction]) -> dict[str, set[str]]:
    seen: dict[str, set[str]] = {}
    for item in train:
        seen.setdefault(item.user_id, set()).add(item.product_id)
    return seen


def popularity_recommender(train: list[Interaction], k: int = 10) -> Callable[[str], list[str]]:
    """Recommend the most popular products the user has not seen.

    Popularity is the sum of interaction weights, so purchases count more than views.
    """
    scores: Counter[str] = Counter()
    for item in train:
        scores[item.product_id] += KIND_WEIGHTS[item.kind]
    ranked = sorted(scores, key=lambda product_id: (-scores[product_id], product_id))
    seen = _seen_by_user(train)

    def recommend(user_id: str) -> list[str]:
        unseen = (product_id for product_id in ranked if product_id not in seen.get(user_id, ()))
        return [product_id for _, product_id in zip(range(k), unseen, strict=False)]

    return recommend


def random_recommender(
    product_ids: list[str], train: list[Interaction], k: int = 10, seed: int = 42
) -> Callable[[str], list[str]]:
    """Recommend random products the user has not seen, the same ones for the same user."""
    seen = _seen_by_user(train)

    def recommend(user_id: str) -> list[str]:
        candidates = sorted(set(product_ids) - seen.get(user_id, set()))
        return random.Random(f"{seed}:{user_id}").sample(candidates, min(k, len(candidates)))

    return recommend
