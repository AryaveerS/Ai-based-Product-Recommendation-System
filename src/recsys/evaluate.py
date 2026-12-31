"""Score a recommender on held-out interactions."""

from collections import defaultdict
from collections.abc import Callable

from recsys.index import CosineIndex
from recsys.metrics import average_precision, ndcg_at_k, precision_at_k, recall_at_k
from recsys.models import Interaction
from recsys.profile import recommend_for_user


def evaluate(
    recommend: Callable[[str], list[str]], test: list[Interaction], k: int = 10
) -> dict[str, float]:
    """Mean precision, recall, MAP and NDCG at k over the users in `test`.

    `recommend` maps a user id to a ranked list of product ids.
    """
    relevant: dict[str, set[str]] = defaultdict(set)
    for item in test:
        relevant[item.user_id].add(item.product_id)
    if not relevant:
        raise ValueError("test must not be empty")
    totals = {f"precision@{k}": 0.0, f"recall@{k}": 0.0, f"map@{k}": 0.0, f"ndcg@{k}": 0.0}
    for user_id, hits in relevant.items():
        ranked = recommend(user_id)
        totals[f"precision@{k}"] += precision_at_k(ranked, hits, k)
        totals[f"recall@{k}"] += recall_at_k(ranked, hits, k)
        totals[f"map@{k}"] += average_precision(ranked, hits, k)
        totals[f"ndcg@{k}"] += ndcg_at_k(ranked, hits, k)
    return {name: total / len(relevant) for name, total in totals.items()}


def profile_recommender(
    index: CosineIndex, train: list[Interaction], k: int = 10
) -> Callable[[str], list[str]]:
    """The user profile recommender, built on the training interactions only.

    Users with no usable training history get an empty list, which scores zero.
    """

    def recommend(user_id: str) -> list[str]:
        try:
            return [item for item, _ in recommend_for_user(index, train, user_id, k)]
        except ValueError:
            return []

    return recommend
