import pytest

from recsys.models import Product
from recsys.text import clean_text, product_text


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("Café Crème", "café crème"),
        ("ﬁne ｆｕｌｌｗｉｄｔｈ", "fine fullwidth"),
        ("Ｔｅｓｔ　ideographic space", "test ideographic space"),
        ("zero\u200bwidth\ufeff joiner", "zerowidth joiner"),
        ("coffee ☕ maker 😀", "coffee ☕ maker 😀"),
        ("日本語の 商品", "日本語の 商品"),
        ("a < b and c > d", "a < b and c > d"),
        ("unclosed <div tag", "unclosed <div tag"),
        ("&lt;not a tag&gt;", "<not a tag>"),
        ("<script>alert(1)</script>text", "alert(1) text"),
    ],
)
def test_clean_text_unicode_and_markup(raw, expected):
    assert clean_text(raw) == expected


def test_clean_text_very_long_input():
    raw = ("Word  " * 200_000) + "<b>end</b>"
    cleaned = clean_text(raw)
    assert cleaned.startswith("word word")
    assert cleaned.endswith("word end")
    assert "  " not in cleaned


def test_product_text_with_blank_description_and_odd_category():
    product = Product("p1", "Lamp", "home_kitchen", description="  \n ")
    assert product_text(product) == "lamp. home kitchen"


def test_product_text_cleans_title_markup():
    product = Product("p1", "<b>Lamp</b> &amp; Shade", "home", description="Warm light")
    assert product_text(product) == "lamp & shade. home. warm light"
