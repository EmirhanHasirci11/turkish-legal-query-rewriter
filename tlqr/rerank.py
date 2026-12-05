"""Cross-encoder reranking of a candidate pool (BAAI/bge-reranker-v2-m3), as in kvkk-rag's final pipeline.

The reranker scores (query, chunk) pairs; CrossEncoder.predict applies the model's sigmoid, so every score is in
(0, 1). A pool is always scored in its retrieval order, in batches of 8, as kvkk-rag did; sorting is stable, so
equal scores keep the retrieval order.

Three ways to use the rewrite at the reranking step (M3):
  question  score(question, chunk)                                  kvkk-rag's pipeline (E-06, E-10)
  mean      (score(question, chunk) + score(rewrite, chunk)) / 2     E-11: equal weights, nothing tuned
  concat    score(question + " " + rewrite, chunk)                  E-11b: reported, not part of the E-11 rule
"""
import os

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"
RERANKER_REVISION = "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"   # pinned Hugging Face commit
MAX_LENGTH = 512      # chunks are 192 words, at most 412 e5 tokens; 512 keeps a whole chunk with a short query
BATCH_SIZE = 8
MODES = ("question", "mean", "concat")


def concat_query(question: str, rewrite: str) -> str:
    return question + " " + rewrite


def mean_scores(a: list[float], b: list[float]) -> list[float]:
    if len(a) != len(b):
        raise ValueError("score lists differ in length")
    return [(x + y) / 2 for x, y in zip(a, b)]


def order_by(scores: list[float], pool: list[int]) -> list[int]:
    """The pool sorted by score, best first; ties keep the pool (retrieval) order."""
    if len(scores) != len(pool):
        raise ValueError("one score per candidate")
    return [pool[i] for i in sorted(range(len(pool)), key=lambda i: -scores[i])]


class Reranker:
    def __init__(self, device: str | None = None):
        from sentence_transformers import CrossEncoder
        self.model = CrossEncoder(RERANKER_MODEL, revision=RERANKER_REVISION, max_length=MAX_LENGTH, device=device)
        self._cache = {}

    @property
    def device(self) -> str:
        return str(self.model.device)

    @property
    def activation(self) -> str:
        return type(self.model.activation_fn).__name__

    def scores(self, query: str, texts: list[str]) -> list[float]:
        """Scores of one query against texts, computed in one call (batches of 8, in the given order)."""
        return [float(s) for s in self.model.predict([(query, t) for t in texts], batch_size=BATCH_SIZE,
                                                     show_progress_bar=False)]

    def pool_scores(self, query: str, pool: list[int], texts: list[str]) -> list[float]:
        """Scores of one query against a pool; a (query, pool) seen before is not scored again. Only an identical
        pool is reused, so every score is computed with the same batches as a fresh call would use."""
        key = (query, tuple(pool))
        if key not in self._cache:
            self._cache[key] = self.scores(query, texts)
        return self._cache[key]

    def rerank(self, mode: str, question: str, rewrite: str | None, pool: list[int], texts: list[str]):
        """(reranked pool, scores in pool order)."""
        if mode == "question":
            s = self.pool_scores(question, pool, texts)
        elif mode == "mean":
            s = mean_scores(self.pool_scores(question, pool, texts), self.pool_scores(rewrite, pool, texts))
        elif mode == "concat":
            s = self.pool_scores(concat_query(question, rewrite), pool, texts)
        else:
            raise ValueError(f"unknown rerank mode {mode!r}")
        return order_by(s, pool), s
