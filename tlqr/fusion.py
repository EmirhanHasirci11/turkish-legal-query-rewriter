"""Reciprocal Rank Fusion (Cormack, Clarke and Buettcher, SIGIR 2009).

    score(d) = sum over ranked lists L containing d of  1 / (k + rank_L(d))      (rank starts at 1)

Only ranks are used, so BM25 and cosine scores need no normalization. k = 60 damps the top ranks,
so a single list cannot dominate.
"""


def rrf(ranked_lists, k: int = 60, top: int = 10) -> list:
    """Fuse ranked lists of hashable items into one list of at most `top` items."""
    scores = {}
    for ranked in ranked_lists:
        for rank, item in enumerate(ranked, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    # dicts keep insertion order and sorted() is stable, so ties go to the item seen first
    return sorted(scores, key=lambda item: -scores[item])[:top]
