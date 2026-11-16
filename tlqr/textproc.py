"""Turkish normalization and tokenization for lexical search (BM25)."""
import re
from functools import lru_cache

TOKEN_RE = re.compile(r"[a-zçğıöşüâîû0-9]+")


def tr_lower(s: str) -> str:
    # str.lower() maps "I" to "i" and "İ" to "i" + combining dot; both are wrong for Turkish
    return s.replace("I", "ı").replace("İ", "i").lower()


def stem_prefix5(word: str) -> str:
    """Crude stemmer: keep the first 5 letters. Only used to check old results (scripts/check_reproduction.py)."""
    return word[:5]


@lru_cache(maxsize=None)
def _snowball():
    import snowballstemmer
    return snowballstemmer.stemmer("turkish")


@lru_cache(maxsize=None)
def stem_snowball(word: str) -> str:
    """Turkish Snowball stemmer: rule-based suffix stripping, no dictionary."""
    return _snowball().stemWord(word)


STEMMERS = {
    "none": lambda w: w,
    "snowball": stem_snowball,
    "prefix5": stem_prefix5,
}


def tokenize(text: str, stem: str = "none") -> list[str]:
    words = TOKEN_RE.findall(tr_lower(text))
    f = STEMMERS[stem]
    return [f(w) for w in words]
