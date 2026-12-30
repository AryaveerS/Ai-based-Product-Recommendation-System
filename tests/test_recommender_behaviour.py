"""End-to-end behaviour on a tiny hand-made catalog.

A word-count embedder stands in for the transformer, so results are predictable.
"""

import pytest

from recsys.cache import CachedEmbedder
from recsys.embedder import Embedder
from recsys.filters import ProductFilter
from recsys.index import CosineIndex
from recsys.models import Interaction, Product
from recsys.profile import recommend_for_user
from recsys.recommend import recommend_similar, search
from recsys.text import product_text

VOCABULARY = ["shoes", "running", "hiking", "boots", "coffee", "grinder", "espresso", "mug"]

PRODUCTS = [
    Product("run1", "Running Shoes", "sports", "Light running shoes", 80),
    Product("run2", "Trail Running Shoes", "sports", "Running shoes for trails", 120),
    Product("hike1", "Hiking Boots", "sports", "Sturdy hiking boots", 150),
    Product("cof1", "Coffee Grinder", "kitchen", "Burr coffee grinder", 60),
    Product("cof2", "Espresso Machine", "kitchen", "Espresso and coffee maker", 300),
    Product("cof3", "Coffee Mug", "kitchen", "Ceramic coffee mug", 10),
]


class WordCountModel:
    def encode(self, sentences):
        return [[float(s.split().count(word)) for word in VOCABULARY] for s in sentences]


@pytest.fixture
def embedder(tmp_path):
    return CachedEmbedder(Embedder(WordCountModel()), "word-count", tmp_path)


@pytest.fixture
def index(embedder):
    vectors = embedder.embed([product_text(product) for product in PRODUCTS])
    return CosineIndex([product.product_id for product in PRODUCTS], vectors)


def ids(results):
    return [item_id for item_id, _ in results]


def test_similar_products_come_from_the_same_topic(index):
    assert ids(recommend_similar(index, "run1", k=1)) == ["run2"]
    assert ids(recommend_similar(index, "cof1", k=2))[0] in {"cof2", "cof3"}


def test_a_product_is_never_recommended_to_itself(index):
    for product in PRODUCTS:
        assert product.product_id not in ids(recommend_similar(index, product.product_id))


def test_search_finds_the_matching_products(index, embedder):
    assert ids(search(index, embedder, "Running SHOES", k=2)) == ["run1", "run2"]
    assert ids(search(index, embedder, "coffee", k=3))[0] in {"cof1", "cof2", "cof3"}


def test_search_filters_by_price(index, embedder):
    cheap = ProductFilter(max_price=100).allowed_ids(PRODUCTS)
    results = ids(search(index, embedder, "running shoes", k=3, allowed=cheap))
    assert results[0] == "run1"
    assert "run2" not in results and "hike1" not in results


def test_search_filters_by_category(index, embedder):
    kitchen = ProductFilter(categories=frozenset({"kitchen"})).allowed_ids(PRODUCTS)
    results = ids(search(index, embedder, "running shoes", k=3, allowed=kitchen))
    assert set(results) <= {"cof1", "cof2", "cof3"}


def test_user_gets_new_items_from_their_favorite_topic(index):
    history = [
        Interaction("u1", "run1", "purchase"),
        Interaction("u1", "hike1", "view"),
        Interaction("u2", "cof1", "purchase"),
    ]
    results = ids(recommend_for_user(index, history, "u1", k=3))
    assert results[0] == "run2"
    assert "run1" not in results and "hike1" not in results


def test_users_with_different_tastes_get_different_recommendations(index):
    history = [Interaction("u1", "run1", "purchase"), Interaction("u2", "cof1", "purchase")]
    runner = ids(recommend_for_user(index, history, "u1", k=1))
    coffee_fan = ids(recommend_for_user(index, history, "u2", k=1))
    assert runner == ["run2"]
    assert coffee_fan[0] in {"cof2", "cof3"}


def test_embeddings_are_reused_from_the_cache(index, embedder):
    class ExplodingModel:
        def encode(self, sentences):
            raise AssertionError("model should not be called for cached texts")

    cached = CachedEmbedder(Embedder(ExplodingModel()), "word-count", embedder.directory.parent)
    texts = [product_text(product) for product in PRODUCTS]
    assert cached.embed(texts) == embedder.embed(texts)
