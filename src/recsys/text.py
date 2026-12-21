"""Text cleaning for product descriptions."""

import html
import re
import unicodedata

from recsys.models import Product

TAG_RE = re.compile(r"</?[a-zA-Z!][^>]*>")
SPACE_RE = re.compile(r"\s+")
ZERO_WIDTH_RE = re.compile("[\u200b\u200c\u200d\u2060\ufeff]")


def clean_text(text: str) -> str:
    """Strip HTML, normalize unicode, lowercase and collapse whitespace."""
    text = TAG_RE.sub(" ", text)
    text = html.unescape(text)
    text = unicodedata.normalize("NFKC", text)
    text = ZERO_WIDTH_RE.sub("", text)
    return SPACE_RE.sub(" ", text.lower()).strip()


def product_text(product: Product) -> str:
    """One cleaned text field per product, used for embeddings and search."""
    parts = (product.title, product.category.replace("_", " "), product.description)
    return clean_text(". ".join(part for part in parts if part.strip()))
