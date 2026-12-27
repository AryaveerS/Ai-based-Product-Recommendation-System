import pytest

from recsys.index import CosineIndex
from recsys.recommend import recommend_similar, search

INDEX = CosineIndex(
    ["east", "north", "northeast", "west"],
    [[1, 0], [0, 1], [1, 1], [-1, 0]],
)


def test_most_similar_items_come_first():
    results = recommend_similar(INDEX, "east", k=3)
    assert [item_id for item_id, _ in results] == ["northeast", "north", "west"]


def test_query_item_is_never_returned():
    assert "east" not in [item_id for item_id, _ in recommend_similar(INDEX, "east", k=10)]


def test_returns_exactly_k_when_enough_items_exist():
    assert len(recommend_similar(INDEX, "west", k=2)) == 2


def test_returns_fewer_when_the_index_is_small():
    assert len(recommend_similar(INDEX, "west", k=10)) == 3


def test_duplicate_vector_of_another_item_is_still_returned():
    index = CosineIndex(["a", "b", "c"], [[1, 0], [1, 0], [0, 1]])
    assert recommend_similar(index, "a", k=1) == [("b", pytest.approx(1.0))]


def test_unknown_product_raises():
    with pytest.raises(ValueError, match="Unknown product_id"):
        recommend_similar(INDEX, "missing")


def test_k_must_be_positive():
    with pytest.raises(ValueError, match="at least 1"):
        recommend_similar(INDEX, "east", k=0)


class KeywordEmbedder:
    """Maps a text to a vector counting the words 'east' and 'north'."""

    def __init__(self):
        self.seen = []

    def embed(self, texts):
        self.seen.extend(texts)
        return [[float(t.split().count("east")), float(t.split().count("north"))] for t in texts]


def test_search_ranks_by_similarity_to_the_embedded_query():
    results = search(INDEX, KeywordEmbedder(), "north", k=2)
    assert [item_id for item_id, _ in results] == ["north", "northeast"]


def test_search_cleans_the_query_before_embedding():
    embedder = KeywordEmbedder()
    search(INDEX, embedder, "  <b>EAST</b>  ")
    assert embedder.seen == ["east"]


def test_search_rejects_empty_queries():
    with pytest.raises(ValueError, match="query"):
        search(INDEX, KeywordEmbedder(), " <br> ")


def test_search_validates_k():
    with pytest.raises(ValueError, match="at least 1"):
        search(INDEX, KeywordEmbedder(), "east", k=0)
