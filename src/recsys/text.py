"""Text cleaning for product descriptions."""

import html
import re
import unicodedata

TAG_RE = re.compile(r"<[^>]*>")
SPACE_RE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Strip HTML, normalize unicode, lowercase and collapse whitespace."""
    text = TAG_RE.sub(" ", text)
    text = html.unescape(text)
    text = unicodedata.normalize("NFKC", text)
    return SPACE_RE.sub(" ", text.lower()).strip()
