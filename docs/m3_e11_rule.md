# E-11 decision rule (written 2026-12-05, before any E-11 or E-11b run)

**Question.** In the full pipeline the reranker scores only the original question against the 30 candidates, so
the rewrite helps only by widening the pool. Does the reranking improve when it also sees the rewrite?

**E-11 (decided by this rule).** The top 30 of the fuse ranking (question + rewrite, BM25 Snowball + e5, RRF), the
same pool as E-06 / E-10, reranked by the equal-weight mean of two bge-reranker-v2-m3 scores:
`(score(question, chunk) + score(rewrite, chunk)) / 2`, both sigmoid outputs in (0, 1). Equal weights, fixed now;
no weight, threshold or prompt is tuned on the development set. Ties keep the retrieval order.

**E-11b (reported, not decided).** The same pool reranked by `score(question + " " + rewrite, chunk)`. It is run and
reported next to E-11, but it is not part of this rule, and the choice of E-11 over E-11b is not revisited on the
development results.

Both are run with two rewriters: the Gemini teacher (E-11-T, E-11b-T) and QLoRA student v2 (E-11-S, E-11b-S).

## Rule

- Comparisons: **E-11-T against E-06** (teacher) and **E-11-S against E-10** (student v2). Same pool, so the only
  difference is the reranking score.
- Metric: development-set Recall@5, the mean over the 50 questions (multi-fact questions score a fraction).
- `Δ = R@5(E-11) − R@5(baseline)`, from the unrounded per-question values. One boundary, no gap:
  - **Δ ≥ +0.06**: improvement
  - **Δ ≤ −0.06**: worse
  - **|Δ| < 0.06**: noise; no difference is claimed
- "E-11 improves the reranking" is claimed only if **both** comparisons are an improvement. If only one is, the
  result is reported as specific to that rewriter. If either is worse, that is reported as such.
- Reported for information only, not part of the decision: R@1, R@3 and R@10; the questions gained and lost at
  R@5; an exact two-sided sign test over the questions whose R@5 differs; the same Δ for E-11b.
- R@30 must be identical to the baseline (same pool); a difference means a bug, and the run stops.

0.06 is the limit M2 already used for claims on 50 questions (three questions); a 0.05 can come from partial credit
on multi-fact questions and is noise under this rule.
