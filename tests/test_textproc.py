"""Stemmers."""
from tlqr.textproc import STEMMERS, tokenize


def test_snowball_strips_suffixes():
    assert tokenize("verilerin yükümlülüğü", "snowball") == ["ver", "yükümlülük"]


def test_prefix5_cuts_words():
    assert tokenize("silinmesi silinir", "prefix5") == ["silin", "silin"]


def test_every_stemmer_handles_empty_text():
    assert all(tokenize("", stem) == [] for stem in STEMMERS)
