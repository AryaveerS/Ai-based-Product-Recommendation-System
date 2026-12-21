"""Generate synthetic user interactions for development and tests."""

import random

from recsys.models import Interaction, Product

KIND_WEIGHTS = {"view": 6, "click": 3, "cart": 2, "purchase": 1}
PREFERRED_SHARE = 0.8


def generate_interactions(
    products: list[Product],
    n_users: int = 100,
    per_user: int = 20,
    seed: int = 42,
) -> list[Interaction]:
    """Create interactions where each user mostly picks from one preferred category."""
    if not products:
        raise ValueError("products must not be empty")
    if n_users < 1 or per_user < 1:
        raise ValueError("n_users and per_user must be at least 1")
    rng = random.Random(seed)
    by_category: dict[str, list[Product]] = {}
    for product in products:
        by_category.setdefault(product.category, []).append(product)
    categories = sorted(by_category)
    kinds = list(KIND_WEIGHTS)
    weights = list(KIND_WEIGHTS.values())

    interactions = []
    for number in range(1, n_users + 1):
        user_id = f"U{number:04d}"
        preferred = by_category[rng.choice(categories)]
        for _ in range(per_user):
            pool = preferred if rng.random() < PREFERRED_SHARE else products
            product = rng.choice(pool)
            kind = rng.choices(kinds, weights)[0]
            interactions.append(Interaction(user_id, product.product_id, kind))
    return interactions
