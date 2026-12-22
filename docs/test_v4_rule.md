# Final test rule, test_v4 (written 2026-12-22, before any retrieval or rewrite run on test_v4)

**Set.** `data/eval/test_v4.jsonl`, 30 questions (q091-q120), one evidence fact each; one question is 0.033.
sha256 `52e21394310ef2c95c39a748e79c29a591948fa91304629d866756f225285b14`.

**Main result.** Recall@5 of the full pipeline with student v2 (Llama-3.1-8B QLoRA v2, GGUF Q6_K) on the 30 questions:
question + rewrite, BM25 Snowball + e5, RRF, top 30 reranked by bge-reranker-v2-m3 with score(question, chunk).

**Comparisons.** Student v2 against (a) the same pipeline without a rewrite and (b) the same pipeline with the Gemini
teacher rewrite. Net difference = questions gained minus questions lost at Recall@5.

- **|net| <= 3 questions (<= 0.10)**: noise; no difference is claimed. Noise does not mean the systems are equal.
- **|net| >= 4 questions (>= 0.133)**: reported as a difference, better or worse.
- An exact two-sided sign test over the questions whose Recall@5 differs is reported with each comparison.
  "Statistically significant" is used only for p < 0.05, which needs at least 6 gained and 0 lost.

**Reported, not decided.** BM25, BM25 + Snowball, e5 and hybrid (no reranker); R@1, R@3, R@10 and R@30; the ids gained
and lost. The rows for the 20 test_v3 questions and for all 50 together are descriptive only: the test_v3 pipeline
results (run on 2026-10-20) were known before this rule.

**Closeness to the training data.** A question is replaced or removed if it is flagged by the leakage filter against the
1,347 training questions (word 3-gram Jaccard >= 0.30 or e5 cosine >= 0.92), or if its evidence shares an 8-word sequence
with a training chunk. A question whose evidence only has an e5 cosine >= 0.8846 to a training chunk stays, is marked, and
Recall@5 is also reported without the marked questions. In the final set: flagged 0, marked 0, so there is no extra row,
and the set stays at 30 questions with the 3-question limit.

**Run.** Once, with every setting as in `results/m3_v1`. Rewrites are made once and frozen before scoring. A run is
repeated only after a technical failure, and the report says so. The result is reported as it comes out.
