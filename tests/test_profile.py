import pytest

from recsys.index import CosineIndex
from recsys.models import Interaction
from recsys.profile import recommend_for_user, user_profile

INDEX = CosineIndex(
    ["e1", "e2", "n1", "n2", "w1"],
    [[1, 0], [0.9, 0.1], [0, 1], [0.1, 0.9], [-1, 0]],
)


def history(*pairs):
    return [Interaction("u1", product_id, kind) for product_id, kind in pairs]


def test_profile_is_the_mean_of_the_history_vectors():
    profile = user_profile(INDEX, history(("e1", "view"), ("n1", "view")))
    assert profile == pytest.approx([0.5, 0.5])


def test_stronger_interactions_weigh_more():
    profile = user_profile(INDEX, history(("e1", "purchase"), ("n1", "view")))
    assert profile[0] > profile[1]
    assert profile == pytest.approx([5 / 6, 1 / 6])


def test_unknown_products_are_ignored():
    profile = user_profile(INDEX, history(("e1", "view"), ("ghost", "purchase")))
    assert profile == pytest.approx([1.0, 0.0])


def test_profile_needs_known_history():
    with pytest.raises(ValueError, match="no interactions"):
        user_profile(INDEX, history(("ghost", "view")))
    with pytest.raises(ValueError, match="no interactions"):
        user_profile(INDEX, [])


def test_recommends_similar_products_and_skips_seen_ones():
    interactions = history(("e1", "purchase"))
    results = recommend_for_user(INDEX, interactions, "u1", k=3)
    assert [item_id for item_id, _ in results] == ["e2", "n2", "n1"]
    assert "e1" not in [item_id for item_id, _ in results]


def test_only_the_users_own_history_is_used():
    interactions = history(("e1", "purchase")) + [Interaction("u2", "n1", "purchase")]
    results = recommend_for_user(INDEX, interactions, "u1", k=1)
    assert results[0][0] == "e2"


def test_allowed_set_limits_candidates_and_seen_items_stay_excluded():
    interactions = history(("e1", "view"))
    results = recommend_for_user(INDEX, interactions, "u1", k=5, allowed={"e1", "n1", "n2"})
    assert [item_id for item_id, _ in results] == ["n2", "n1"]


def test_user_without_history_raises():
    with pytest.raises(ValueError, match="no interactions"):
        recommend_for_user(INDEX, history(("e1", "view")), "nobody")
