import math

import pytest

from recsys.metrics import (
    average_precision,
    mean_average_precision,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)

RANKED = ["a", "b", "c", "d"]


def test_precision_counts_hits_over_k():
    assert precision_at_k(RANKED, {"a", "c"}, k=2) == 0.5
    assert precision_at_k(RANKED, {"a", "c"}, k=4) == 0.5


def test_precision_divides_by_k_even_with_a_short_list():
    assert precision_at_k(["a"], {"a"}, k=4) == 0.25


def test_recall_counts_hits_over_relevant_items():
    assert recall_at_k(RANKED, {"a", "c", "z"}, k=3) == pytest.approx(2 / 3)
    assert recall_at_k(RANKED, {"a"}, k=1) == 1.0
    assert recall_at_k(RANKED, {"z"}, k=4) == 0.0


def test_average_precision_rewards_early_hits():
    assert average_precision(["a", "b"], {"a", "b"}, k=2) == 1.0
    assert average_precision(["x", "a", "b"], {"a", "b"}, k=3) == pytest.approx((1 / 2 + 2 / 3) / 2)
    assert average_precision(["x", "y", "a"], {"a"}, k=3) == pytest.approx(1 / 3)


def test_average_precision_normalizes_by_the_best_possible_hit_count():
    assert average_precision(["a", "x"], {"a", "b", "c"}, k=2) == pytest.approx(1 / 2)


def test_ndcg_is_one_for_a_perfect_ranking_and_lower_otherwise():
    assert ndcg_at_k(["a", "b", "x"], {"a", "b"}, k=3) == pytest.approx(1.0)
    worse = ndcg_at_k(["x", "a", "b"], {"a", "b"}, k=3)
    expected = (1 / math.log2(3) + 1 / math.log2(4)) / (1 + 1 / math.log2(3))
    assert worse == pytest.approx(expected)
    assert worse < 1.0


def test_ndcg_is_zero_without_hits():
    assert ndcg_at_k(["x", "y"], {"a"}, k=2) == 0.0


def test_duplicates_in_the_ranking_count_once():
    assert precision_at_k(["a", "a", "b"], {"a"}, k=2) == 0.5
    assert recall_at_k(["a", "a", "b"], {"a", "b"}, k=3) == 1.0


def test_mean_average_precision_averages_over_users():
    runs = [(["a", "x"], {"a"}), (["x", "a"], {"a"})]
    assert mean_average_precision(runs, k=2) == pytest.approx((1.0 + 0.5) / 2)


def test_invalid_input_is_rejected():
    with pytest.raises(ValueError, match="at least 1"):
        precision_at_k(RANKED, {"a"}, k=0)
    with pytest.raises(ValueError, match="relevant"):
        recall_at_k(RANKED, set(), k=2)
    with pytest.raises(ValueError, match="runs"):
        mean_average_precision([], k=2)
