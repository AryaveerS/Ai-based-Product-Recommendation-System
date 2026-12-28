import pytest

from recsys.filters import ProductFilter
from recsys.index import CosineIndex
from recsys.models import Product
from recsys.recommend import recommend_similar, search

PRODUCTS = [
    Product("a", "Lamp", "home", price=10),
    Product("b", "Desk", "home", price=100),
    Product("c", "Novel", "books", price=10),
    Product("d", "Atlas", "books", price=50),
]
INDEX = CosineIndex(["a", "b", "c", "d"], [[1, 0], [0.9, 0.1], [0.8, 0.2], [0, 1]])


class FixedEmbedder:
    def embed(self, texts):
        return [[1.0, 0.0] for _ in texts]


def test_no_filter_keeps_everything():
    assert ProductFilter().allowed_ids(PRODUCTS) == {"a", "b", "c", "d"}


def test_category_filter():
    assert ProductFilter(categories=frozenset({"books"})).allowed_ids(PRODUCTS) == {"c", "d"}


def test_price_range_is_inclusive():
    assert ProductFilter(min_price=10, max_price=50).allowed_ids(PRODUCTS) == {"a", "c", "d"}


def test_filters_combine():
    product_filter = ProductFilter(categories=frozenset({"home"}), max_price=50)
    assert product_filter.allowed_ids(PRODUCTS) == {"a"}


def test_min_price_above_max_price_is_rejected():
    with pytest.raises(ValueError, match="min_price"):
        ProductFilter(min_price=20, max_price=10)


def test_index_search_only_ranks_allowed_ids():
    results = INDEX.search([1, 0], k=2, allowed={"c", "d"})
    assert [item_id for item_id, _ in results] == ["c", "d"]


def test_filter_applies_before_ranking_so_k_results_are_still_returned():
    allowed = ProductFilter(categories=frozenset({"books"})).allowed_ids(PRODUCTS)
    results = search(INDEX, FixedEmbedder(), "anything", k=2, allowed=allowed)
    assert [item_id for item_id, _ in results] == ["c", "d"]


def test_recommend_similar_respects_allowed_and_still_excludes_the_query():
    results = recommend_similar(INDEX, "a", k=3, allowed={"a", "c", "d"})
    assert [item_id for item_id, _ in results] == ["c", "d"]


def test_empty_allowed_set_returns_nothing():
    assert INDEX.search([1, 0], allowed=set()) == []
