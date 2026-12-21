"""Split interactions into train, validation and test sets."""

import random
from dataclasses import dataclass

from recsys.models import Interaction


@dataclass(frozen=True)
class Split:
    train: list[Interaction]
    validation: list[Interaction]
    test: list[Interaction]


def split_interactions(
    interactions: list[Interaction],
    validation_fraction: float = 0.1,
    test_fraction: float = 0.2,
    seed: int = 42,
) -> Split:
    """Hold out part of each user's history.

    All interactions of one (user, product) pair go to the same set, so no
    pair appears in two sets.
    """
    if validation_fraction < 0 or test_fraction < 0 or validation_fraction + test_fraction >= 1:
        raise ValueError("fractions must be non-negative and sum to less than 1")
    rng = random.Random(seed)
    pairs_by_user: dict[str, dict[str, list[Interaction]]] = {}
    for item in interactions:
        pairs_by_user.setdefault(item.user_id, {}).setdefault(item.product_id, []).append(item)

    sets = {"train": [], "validation": [], "test": []}
    for user_id in sorted(pairs_by_user):
        pairs = list(pairs_by_user[user_id].values())
        rng.shuffle(pairs)
        n_test = round(len(pairs) * test_fraction)
        n_validation = round(len(pairs) * validation_fraction)
        held_out = {"test": pairs[:n_test], "validation": pairs[n_test : n_test + n_validation]}
        train = pairs[n_test + n_validation :]
        for name, group in {**held_out, "train": train}.items():
            sets[name].extend(item for pair in group for item in pair)
    return Split(**sets)
