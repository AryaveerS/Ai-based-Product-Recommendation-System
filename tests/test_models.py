import dataclasses

import pytest

from recsys.models import Interaction, Product


def make_product(**overrides):
    values = {"product_id": "p1", "title": "Trail Shoes", "category": "footwear"}
    return Product(**{**values, **overrides})


def test_product_defaults():
    product = make_product()
    assert product.description == ""
    assert product.price == 0.0


@pytest.mark.parametrize("field", ["product_id", "title", "category"])
def test_product_rejects_blank_fields(field):
    with pytest.raises(ValueError, match=field):
        make_product(**{field: "  "})


def test_product_rejects_negative_price():
    with pytest.raises(ValueError, match="price"):
        make_product(price=-1)


def test_product_text_joins_title_and_description():
    assert make_product(description="Light and grippy").text == "Trail Shoes Light and grippy"
    assert make_product().text == "Trail Shoes"


def test_product_is_immutable():
    with pytest.raises(dataclasses.FrozenInstanceError):
        make_product().title = "Other"


def test_interaction_defaults_to_view():
    assert Interaction(user_id="u1", product_id="p1").kind == "view"


@pytest.mark.parametrize("field", ["user_id", "product_id"])
def test_interaction_rejects_blank_ids(field):
    values = {"user_id": "u1", "product_id": "p1", field: ""}
    with pytest.raises(ValueError, match=field):
        Interaction(**values)


def test_interaction_rejects_unknown_kind():
    with pytest.raises(ValueError, match="kind"):
        Interaction(user_id="u1", product_id="p1", kind="hover")
