from pathlib import Path

import pytest

from recsys.data import load_products
from recsys.models import Interaction
from recsys.split import split_interactions
from recsys.synthetic import generate_interactions

PRODUCTS = load_products(Path(__file__).parent.parent / "data" / "products.csv")
INTERACTIONS = generate_interactions(PRODUCTS, n_users=30, per_user=40)


def pairs(items):
    return {(i.user_id, i.product_id) for i in items}


def test_no_pair_appears_in_two_sets():
    split = split_interactions(INTERACTIONS)
    train, validation, test = pairs(split.train), pairs(split.validation), pairs(split.test)
    assert not train & validation
    assert not train & test
    assert not validation & test


def test_every_interaction_lands_in_exactly_one_set():
    split = split_interactions(INTERACTIONS)
    assert len(split.train) + len(split.validation) + len(split.test) == len(INTERACTIONS)


def test_fractions_are_roughly_respected():
    split = split_interactions(INTERACTIONS, validation_fraction=0.1, test_fraction=0.2)
    total = len(INTERACTIONS)
    assert 0.15 < len(split.test) / total < 0.25
    assert 0.05 < len(split.validation) / total < 0.15


def test_every_user_keeps_training_data():
    split = split_interactions(INTERACTIONS)
    assert {i.user_id for i in split.train} == {i.user_id for i in INTERACTIONS}


def test_same_seed_gives_same_split():
    assert split_interactions(INTERACTIONS, seed=3) == split_interactions(INTERACTIONS, seed=3)


def test_repeated_pair_stays_together():
    repeated = [Interaction("u1", "p1", "view"), Interaction("u1", "p1", "click")]
    split = split_interactions(repeated + INTERACTIONS)
    holders = [s for s in (split.train, split.validation, split.test) if ("u1", "p1") in pairs(s)]
    assert len(holders) == 1


@pytest.mark.parametrize("validation, test", [(-0.1, 0.2), (0.5, 0.5), (0.1, 1.0)])
def test_rejects_bad_fractions(validation, test):
    with pytest.raises(ValueError, match="fractions"):
        split_interactions(INTERACTIONS, validation, test)
