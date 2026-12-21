import pytest

from recsys.text import clean_text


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
