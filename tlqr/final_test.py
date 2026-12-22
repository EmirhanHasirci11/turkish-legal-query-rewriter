"""Final test (docs/test_v4_rule.md): the seven systems, their scores, and the comparison rule."""
from math import comb

from tlqr.experiments import BY_ID, TOP, rank
from tlqr.metrics import KS, facts, recall_at_k

STEM = "snowball"
NOISE_MAX_QUESTIONS = 3      # |gained - lost| <= 3 of 30 is noise (docs/test_v4_rule.md)
BASELINES = {"bm25": "E-01", "bm25-snowball": "E-02", "e5": "E-03", "hybrid": "E-04"}
PIPELINES = {"pipe-none": None, "pipe-teacher": "teacher", "pipe-student": "student"}
SYSTEMS = [*BASELINES, *PIPELINES]
LABELS = {"bm25": "BM25", "bm25-snowball": "BM25 + Snowball", "e5": "e5", "hybrid": "Hybrid",
          "pipe-none": "Hybrid + reranker, no rewrite", "pipe-teacher": "Hybrid + reranker, teacher rewrite",
          "pipe-student": "Hybrid + reranker, student v2 Q6_K"}
# (system, baseline); the first two are the rule's comparisons
COMPARISONS = [("pipe-student", "pipe-none"), ("pipe-student", "pipe-teacher"), ("pipe-teacher", "pipe-none"),
               ("pipe-none", "hybrid")]


def score_question(q, systems, retriever, reranker, chunks, rewrites):
    """(row of Recall@k values, rankings) of one question."""
    row, rankings = {"id": q["id"]}, []
    for s in systems:
        scores = None
        if s in BASELINES:
            ranked = rank(BY_ID[BASELINES[s]], retriever, q["question"])
        else:
            source = PIPELINES[s]
            queries = [q["question"]] + ([rewrites[source][q["id"]]] if source else [])
            pool = retriever.hybrid(queries, STEM, TOP)
            ranked, scores = reranker.rerank("question", q["question"], None, pool, [chunks[i]["text"] for i in pool])
        texts = [chunks[i]["text"] for i in ranked]
        for k in KS:
            row[f"{s} R@{k}"] = recall_at_k(texts, facts(q), k)
        rec = {"system": s, "id": q["id"], "ranking": ranked}
        if scores is not None:
            rec["pool_scores"] = [round(x, 6) for x in scores]
        rankings.append(rec)
    return row, rankings


def sign_test(gained: int, lost: int) -> float:
    """Exact two-sided sign test."""
    n = gained + lost
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(gained, lost) + 1)) / 2 ** n)


def compare(per_q, system: str, baseline: str, k: int = 5) -> dict:
    a, b = per_q[f"{system} R@{k}"], per_q[f"{baseline} R@{k}"]
    gained, lost = per_q.loc[a > b, "id"].tolist(), per_q.loc[a < b, "id"].tolist()
    return {"system": system, "baseline": baseline, "n": len(per_q), "gained": gained, "lost": lost,
            "net": len(gained) - len(lost), "delta": float(a.mean() - b.mean()),
            "sign_test_p": sign_test(len(gained), len(lost))}


def verdict(net: int) -> str:
    if abs(net) <= NOISE_MAX_QUESTIONS:
        return "noise"
    return "better" if net > 0 else "worse"
