from pathlib import Path

import pytest

from recsys.data import load_products

SAMPLE = Path(__file__).parent.parent / "data" / "products.csv"


def test_sample_catalog_loads():
    products = load_products(SAMPLE)
    assert len(products) == 200
    assert len({p.product_id for p in products}) == 200
    assert len({p.category for p in products}) == 8


def test_loads_optional_columns_with_defaults(tmp_path):
    path = tmp_path / "products.csv"
    path.write_text("product_id,title,category\np1,Lamp,home\n")
    product = load_products(path)[0]
    assert (product.description, product.price) == ("", 0.0)


def test_missing_required_column_raises(tmp_path):
    path = tmp_path / "products.csv"
    path.write_text("product_id,title\np1,Lamp\n")
    with pytest.raises(ValueError, match="category"):
        load_products(path)


def test_invalid_row_raises(tmp_path):
    path = tmp_path / "products.csv"
    path.write_text("product_id,title,category,price\np1,Lamp,home,-5\n")
    with pytest.raises(ValueError, match="price"):
        load_products(path)


def test_empty_file_raises(tmp_path):
    path = tmp_path / "products.csv"
    path.write_text("")
    with pytest.raises(ValueError, match="empty"):
        load_products(path)


def test_invalid_row_error_names_the_line(tmp_path):
    path = tmp_path / "products.csv"
    path.write_text("product_id,title,category\np1,Lamp,home\np2,  ,home\n")
    with pytest.raises(ValueError, match="line 3: title"):
        load_products(path)


def test_non_numeric_price_names_the_line(tmp_path):
    path = tmp_path / "products.csv"
    path.write_text("product_id,title,category,price\np1,Lamp,home,cheap\n")
    with pytest.raises(ValueError, match="line 2"):
        load_products(path)


def test_duplicate_product_id_raises(tmp_path):
    path = tmp_path / "products.csv"
    path.write_text("product_id,title,category\np1,Lamp,home\np1,Desk,home\n")
    with pytest.raises(ValueError, match="line 3: duplicate product_id 'p1'"):
        load_products(path)
