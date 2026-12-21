from pathlib import Path

import pytest

from recsys.data import load_products
from recsys.features import ProductFeatureEncoder
from recsys.models import Product

PRODUCTS = [
    Product("p1", "Lamp", "home", price=10),
    Product("p2", "Desk", "home", price=110),
    Product("p3", "Novel", "books", price=60),
]


def test_encodes_one_hot_and_scaled_price():
    encoded = ProductFeatureEncoder().fit_transform(PRODUCTS)
    assert encoded == [[0.0, 1.0, 0.0], [0.0, 1.0, 1.0], [1.0, 0.0, 0.5]]


def test_categories_are_sorted():
    encoder = ProductFeatureEncoder().fit(PRODUCTS)
    assert encoder.categories == ["books", "home"]


def test_unknown_category_is_all_zeros_and_price_is_clipped():
    encoder = ProductFeatureEncoder().fit(PRODUCTS)
    encoded = encoder.transform([Product("p4", "Toy", "toys", price=500)])
    assert encoded == [[0.0, 0.0, 1.0]]


def test_constant_price_scales_to_zero():
    products = [Product("p1", "A", "x", price=5), Product("p2", "B", "x", price=5)]
    assert ProductFeatureEncoder().fit_transform(products) == [[1.0, 0.0], [1.0, 0.0]]


def test_transform_before_fit_raises():
    with pytest.raises(ValueError, match="not fitted"):
        ProductFeatureEncoder().transform(PRODUCTS)


def test_fit_rejects_empty_products():
    with pytest.raises(ValueError, match="products"):
        ProductFeatureEncoder().fit([])


def test_sample_catalog_vectors_have_equal_length_and_valid_range():
    products = load_products(Path(__file__).parent.parent / "data" / "products.csv")
    vectors = ProductFeatureEncoder().fit_transform(products)
    assert {len(v) for v in vectors} == {9}
    assert all(0.0 <= value <= 1.0 for v in vectors for value in v)
    assert all(sum(v[:8]) == 1.0 for v in vectors)
