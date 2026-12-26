import json
import math

import pytest

from recsys.index import CosineIndex

IDS = ["east", "north", "northeast", "west"]
VECTORS = [[1, 0], [0, 1], [1, 1], [-1, 0]]


def make_index():
    return CosineIndex(IDS, VECTORS)


def test_results_are_ranked_by_cosine_similarity():
    results = make_index().search([1, 0.1], k=4)
    assert [item_id for item_id, _ in results] == ["east", "northeast", "north", "west"]


def test_scores_are_cosine_values():
    scores = dict(make_index().search([1, 0], k=4))
    assert scores["east"] == pytest.approx(1.0)
    assert scores["northeast"] == pytest.approx(math.sqrt(0.5))
    assert scores["north"] == pytest.approx(0.0)
    assert scores["west"] == pytest.approx(-1.0)


def test_scale_of_the_query_does_not_matter():
    index = make_index()
    small = [item_id for item_id, _ in index.search([1, 0.1], k=4)]
    large = [item_id for item_id, _ in index.search([100, 10], k=4)]
    assert small == large


def test_k_limits_results_and_ties_are_broken_by_id():
    index = CosineIndex(["b", "a"], [[1, 0], [1, 0]])
    assert [item_id for item_id, _ in index.search([1, 0], k=1)] == ["a"]


def test_zero_vectors_score_zero():
    index = CosineIndex(["zero", "one"], [[0, 0], [1, 0]])
    assert dict(index.search([1, 0]))["zero"] == 0.0


def test_rejects_bad_input():
    with pytest.raises(ValueError, match="same length"):
        CosineIndex(["a"], [])
    with pytest.raises(ValueError, match="unique"):
        CosineIndex(["a", "a"], [[1], [1]])
    with pytest.raises(ValueError, match="same length"):
        CosineIndex(["a", "b"], [[1], [1, 2]])
    with pytest.raises(ValueError, match="at least 1"):
        make_index().search([1, 0], k=0)
    with pytest.raises(ValueError, match="does not match"):
        make_index().search([1, 0, 0])


def test_loads_the_file_written_by_embed(tmp_path):
    path = tmp_path / "embeddings.json"
    path.write_text(
        json.dumps({"model": "m", "product_ids": ["a", "b"], "vectors": [[1, 0], [0, 1]]})
    )
    assert CosineIndex.from_file(path).search([0, 1], k=1)[0][0] == "b"


def test_vector_returns_the_normalized_vector():
    assert make_index().vector("northeast") == pytest.approx([math.sqrt(0.5)] * 2)
