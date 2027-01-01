from recsys.baselines import popularity_recommender, random_recommender
from recsys.models import Interaction

TRAIN = [
    Interaction("u1", "a", "view"),
    Interaction("u2", "a", "view"),
    Interaction("u3", "a", "view"),
    Interaction("u1", "b", "purchase"),
    Interaction("u2", "c", "click"),
    Interaction("u3", "d", "view"),
]
PRODUCTS = ["a", "b", "c", "d", "e"]


def test_popularity_ranks_by_weighted_interactions():
    # a: 3 views = 3, b: 1 purchase = 5, c: 1 click = 2, d: 1 view = 1
    assert popularity_recommender(TRAIN, k=4)("newcomer") == ["b", "a", "c", "d"]


def test_popularity_skips_items_the_user_has_seen():
    assert popularity_recommender(TRAIN, k=4)("u1") == ["c", "d"]


def test_popularity_respects_k_and_breaks_ties_by_id():
    train = [Interaction("u1", "y"), Interaction("u2", "x")]
    assert popularity_recommender(train, k=1)("new") == ["x"]


def test_popularity_with_no_training_data_is_empty():
    assert popularity_recommender([], k=3)("u1") == []


def test_random_is_reproducible_for_the_same_user_and_seed():
    recommend = random_recommender(PRODUCTS, TRAIN, k=3, seed=1)
    assert recommend("u9") == recommend("u9")
    assert recommend("u9") == random_recommender(PRODUCTS, TRAIN, k=3, seed=1)("u9")


def test_random_differs_across_users_and_seeds():
    many = [f"p{i}" for i in range(50)]
    assert random_recommender(many, [], 10)("u1") != random_recommender(many, [], 10)("u2")
    assert random_recommender(many, [], 10, seed=1)("u1") != random_recommender(
        many, [], 10, seed=2
    )("u1")


def test_random_skips_seen_items_and_never_repeats():
    result = random_recommender(PRODUCTS, TRAIN, k=5)("u1")
    assert sorted(result) == ["c", "d", "e"]
    assert len(set(result)) == len(result)
