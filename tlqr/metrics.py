"""Verbatim-evidence Recall@k.

The evidence field of a question takes one of three shapes:
  "sentence"                    one fact
  ["s1", "s2"]                  two facts, both must be retrieved
  [["s1", "s1_alt"], "s2"]      two facts; the first counts if s1 or s1_alt is retrieved

Recall@k is the share of facts with at least one alternative fully contained (whitespace-normalized) in the
top-k chunks, so a multi-fact question can score a fraction.
"""

KS = (1, 3, 5, 10, 30)


def norm(s: str) -> str:
    return " ".join(s.split())


def facts(question: dict) -> list[list[str]]:
    """The evidence as a list of facts, each a list of acceptable alternatives."""
    ev = question["evidence"]
    if isinstance(ev, str):
        return [[ev]]
    return [[item] if isinstance(item, str) else list(item) for item in ev]


def recall_at_k(ranked_texts: list[str], fact_list: list[list[str]], k: int) -> float:
    top = [norm(t) for t in ranked_texts[:k]]
    found = sum(any(norm(alt) in t for alt in alts for t in top) for alts in fact_list)
    return found / len(fact_list)
