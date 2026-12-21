import pytest

from recsys.models import Product
from recsys.text import clean_text, product_text


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("Trail Running SHOES", "trail running shoes"),
        ("  extra \t spaces\n here  ", "extra spaces here"),
        ("<p>Light and <b>grippy</b></p>", "light and grippy"),
        ("Tom &amp; Jerry&nbsp;mug", "tom & jerry mug"),
        ("<br/>line<br>break", "line break"),
        ("", ""),
        ("   ", ""),
    ],
)
def test_clean_text(raw, expected):
    assert clean_text(raw) == expected


def test_clean_text_is_idempotent():
    once = clean_text("<i>Mixed   CASE</i> &amp; tags")
    assert clean_text(once) == once


def make_product(**overrides):
    values = {"product_id": "p1", "title": "Trail Shoes", "category": "sports_outdoors"}
    return Product(**{**values, **overrides})


def test_product_text_joins_title_category_and_description():
    product = make_product(description="<p>Light and GRIPPY</p>")
    assert product_text(product) == "trail shoes. sports outdoors. light and grippy"


def test_product_text_skips_empty_description():
    assert product_text(make_product()) == "trail shoes. sports outdoors"
