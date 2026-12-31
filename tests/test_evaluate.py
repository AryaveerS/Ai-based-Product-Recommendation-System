import pytest

from recsys.evaluate import evaluate, profile_recommender
from recsys.index import CosineIndex
from recsys.models import Interaction

TEST = [Interaction("u1", "a"), Interaction("u1", "b"), Interaction("u2", "c")]


def test_perfect_recommender_scores_one():
    perfect = {"u1": ["a", "b"], "u2": ["c"]}
    scores = evaluate(lambda user: perfect[user], TEST, k=2)
    assert scores["recall@2"] == 1.0
    assert scores["map@2"] == 1.0
    assert scores["ndcg@2"] == pytest.approx(1.0)
    assert scores["precision@2"] == pytest.approx((1.0 + 0.5) / 2)


def test_useless_recommender_scores_zero():
    scores = evaluate(lambda user: ["x", "y"], TEST, k=2)
    assert set(scores.values()) == {0.0}


def test_scores_are_averaged_over_users():
    ranked = {"u1": ["a", "b"], "u2": ["x"]}
    assert evaluate(lambda user: ranked[user], TEST, k=2)["recall@2"] == pytest.approx(0.5)


def test_metric_names_include_k():
    assert list(evaluate(lambda user: [], TEST, k=3)) == [
        "precision@3",
        "recall@3",
        "map@3",
        "ndcg@3",
    ]


def test_empty_test_set_is_rejected():
    with pytest.raises(ValueError, match="test"):
        evaluate(lambda user: [], [], k=2)


INDEX = CosineIndex(
    ["e1", "e2", "e3", "n1", "n2", "n3"],
    [[1, 0], [0.9, 0.1], [0.95, 0.05], [0, 1], [0.1, 0.9], [0.05, 0.95]],
)


def test_profile_recommender_finds_held_out_items_from_the_same_topic():
    train = [Interaction("east", "e1", "purchase"), Interaction("north", "n1", "purchase")]
    test = [Interaction("east", "e2"), Interaction("north", "n2")]
    scores = evaluate(profile_recommender(INDEX, train, k=2), test, k=2)
    assert scores["recall@2"] == 1.0


def test_profile_recommender_never_returns_training_items():
    train = [Interaction("east", "e1", "purchase")]
    assert "e1" not in profile_recommender(INDEX, train, k=5)("east")


def test_user_without_training_history_gets_an_empty_list():
    assert profile_recommender(INDEX, [], k=3)("nobody") == []
