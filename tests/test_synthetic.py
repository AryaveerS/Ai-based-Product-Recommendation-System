from collections import Counter
from pathlib import Path

import pytest

from recsys.data import load_products
from recsys.synthetic import generate_interactions

PRODUCTS = load_products(Path(__file__).parent.parent / "data" / "products.csv")


def test_same_seed_gives_same_interactions():
    assert generate_interactions(PRODUCTS, seed=1) == generate_interactions(PRODUCTS, seed=1)


def test_different_seed_changes_interactions():
    assert generate_interactions(PRODUCTS, seed=1) != generate_interactions(PRODUCTS, seed=2)


def test_counts_and_known_products():
    interactions = generate_interactions(PRODUCTS, n_users=10, per_user=5)
    assert len(interactions) == 50
    assert len({i.user_id for i in interactions}) == 10
    assert {i.product_id for i in interactions} <= {p.product_id for p in PRODUCTS}


def test_users_prefer_one_category():
    category = {p.product_id: p.category for p in PRODUCTS}
    interactions = generate_interactions(PRODUCTS, n_users=20, per_user=50)
    by_user: dict[str, Counter] = {}
    for i in interactions:
        by_user.setdefault(i.user_id, Counter())[category[i.product_id]] += 1
    top_shares = [max(c.values()) / sum(c.values()) for c in by_user.values()]
    assert min(top_shares) > 0.5


def test_views_are_most_common():
    kinds = Counter(i.kind for i in generate_interactions(PRODUCTS, n_users=50))
    assert kinds.most_common(1)[0][0] == "view"


def test_rejects_empty_products():
    with pytest.raises(ValueError, match="products"):
        generate_interactions([])


@pytest.mark.parametrize("kwargs", [{"n_users": 0}, {"per_user": 0}])
def test_rejects_non_positive_sizes(kwargs):
    with pytest.raises(ValueError, match="at least 1"):
        generate_interactions(PRODUCTS, **kwargs)
