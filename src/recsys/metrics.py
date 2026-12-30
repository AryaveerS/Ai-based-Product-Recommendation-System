"""Ranking metrics with binary relevance.

`recommended` is a ranked list of ids, best first. `relevant` is the set of ids that
count as hits. Duplicate ids in `recommended` are counted once, at their first rank.
"""

import math


def _top(recommended: list[str], k: int) -> list[str]:
    if k < 1:
        raise ValueError("k must be at least 1")
    return list(dict.fromkeys(recommended))[:k]


def _check(relevant: set[str]) -> None:
    if not relevant:
        raise ValueError("relevant must not be empty")


def precision_at_k(recommended: list[str], relevant: set[str], k: int) -> float:
    """Share of the top k slots that hold a relevant item."""
    _check(relevant)
    return sum(item in relevant for item in _top(recommended, k)) / k


def recall_at_k(recommended: list[str], relevant: set[str], k: int) -> float:
    """Share of the relevant items found in the top k."""
    _check(relevant)
    return sum(item in relevant for item in _top(recommended, k)) / len(relevant)


def average_precision(recommended: list[str], relevant: set[str], k: int) -> float:
    """Mean of the precision at each rank where a relevant item appears, over the top k."""
    _check(relevant)
    hits = 0
    total = 0.0
    for rank, item in enumerate(_top(recommended, k), start=1):
        if item in relevant:
            hits += 1
            total += hits / rank
    return total / min(len(relevant), k)


def ndcg_at_k(recommended: list[str], relevant: set[str], k: int) -> float:
    """Discounted gain of the top k, divided by the best possible gain."""
    _check(relevant)
    gain = sum(
        1 / math.log2(rank + 1)
        for rank, item in enumerate(_top(recommended, k), start=1)
        if item in relevant
    )
    ideal = sum(1 / math.log2(rank + 1) for rank in range(1, min(len(relevant), k) + 1))
    return gain / ideal


def mean_average_precision(runs: list[tuple[list[str], set[str]]], k: int) -> float:
    """MAP@k over (recommended, relevant) pairs, one per user."""
    if not runs:
        raise ValueError("runs must not be empty")
    return sum(average_precision(rec, rel, k) for rec, rel in runs) / len(runs)
