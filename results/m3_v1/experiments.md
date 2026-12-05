# M3 experiments (run m3_v1)

Development set, 50 questions. Recall@k = share of evidence facts found verbatim in the top-k chunks; one question is 0.02. 192/48-word chunks, 153 chunks. Every rewrite is read from a cached file; no LLM is called.

| Exp-ID | Model | Config | Seed | Recall@5 (dev) | Notes |
|---|---|---|---|---|---|
| E-01 | BM25 | 192/48-word chunks; k1=1.5, b=0.75; no stemming | 42 | 0.30 | M2 experiment, re-run unchanged (identical to results/m2_v1). Lexical baseline. R@1/3/5/10/30 identical to kvkk-rag on all 50 questions. Deterministic retrieval: seed 42 is fixed but has no effect. |
| E-02 | BM25 | 192/48-word chunks; k1=1.5, b=0.75; Turkish Snowball stemmer | 42 | 0.52 | M2 experiment, re-run unchanged (identical to results/m2_v1). E-01 with stemming. R@1/3/5/10/30 identical to kvkk-rag on all 50 questions. Deterministic retrieval: seed 42 is fixed but has no effect. |
| E-03 | multilingual-e5-base | 192/48-word chunks; cosine; 'query: ' / 'passage: ' prefixes | 42 | 0.59 | M2 experiment, re-run unchanged (identical to results/m2_v1). Dense baseline. R@1/3/5/10 identical to kvkk-rag on all 50 questions. R@30 not saved by kvkk-rag. Deterministic retrieval: seed 42 is fixed but has no effect. |
| E-04 | BM25 (Snowball) + e5 | 192/48-word chunks; RRF k=60; top-50 per list | 42 | 0.65 | M2 experiment, re-run unchanged (identical to results/m2_v1). Hybrid of E-02 and E-03. R@1/3/5/10/30 identical to kvkk-rag on all 50 questions. Deterministic retrieval: seed 42 is fixed but has no effect. |
| E-05 | BM25 (Snowball) + e5 + Gemini rewrite | 192/48-word chunks; RRF k=60 over 4 lists (question and rewrite, each BM25 + e5); top-50 per list | 42 | 0.73 | M2 experiment, re-run unchanged (identical to results/m2_v1). E-04 plus the cached Gemini teacher rewrite (no API call). R@30 identical to kvkk-rag on all 50 questions. R@1/3/5/10 not saved by kvkk-rag. Deterministic retrieval: seed 42 is fixed but has no effect. |
| E-06 | E-05 + bge-reranker-v2-m3 | 192/48-word chunks; RRF k=60, top-50 per list; top-30 of the fuse ranking (question + teacher rewrite), reranked by score(question, chunk) | 42 | 0.86 | kvkk-rag's final pipeline with the Gemini teacher rewrite (cached). Full pipeline R@1/3/5/10/30 identical to kvkk-rewriter on all 50 questions. Deterministic retrieval and reranking: seed 42 is fixed but has no effect. |
| E-07 | BM25 (Snowball) + e5 + Llama-3.1-8B-Instruct zero-shot rewrite | 192/48-word chunks; RRF k=60, top-50 per list; 4 lists (question and rewrite, each BM25 + e5) | 42 | 0.62 | Teacher prompt, bf16, greedy; cached Colab L4 rewrites. New number (Snowball BM25); kvkk-rewriter's own number used the prefix-5 stemmer: that prefix-5 fuse R@1/3/5/10 identical to kvkk-rewriter on all 50 questions. Deterministic retrieval and reranking: seed 42 is fixed but has no effect. |
| E-08 | BM25 (Snowball) + e5 + QLoRA student v1 (Llama-3.1-8B) | 192/48-word chunks; RRF k=60, top-50 per list; 4 lists; student: QLoRA r=16 all-linear, 3 epochs on 966 train pairs, last epoch | 42 | 0.69 | Cached Colab L4 rewrites (adapter merged into bf16). New number (Snowball BM25); kvkk-rewriter's own number used the prefix-5 stemmer: that prefix-5 fuse R@1/3/5/10 identical to kvkk-rewriter on all 50 questions. Deterministic retrieval and reranking: seed 42 is fixed but has no effect. |
| E-09 | BM25 (Snowball) + e5 + QLoRA student v2 (Llama-3.1-8B) | 192/48-word chunks; RRF k=60, top-50 per list; 4 lists; student: QLoRA r=16 all-linear, 3 epochs on 1,347 pairs (1,284 train / 63 val), best-val epoch (2) | 42 | 0.77 | Cached Colab L4 rewrites (adapter merged into bf16). New number (Snowball BM25); kvkk-rewriter's own number used the prefix-5 stemmer: that prefix-5 fuse R@1/3/5/10 identical to kvkk-rewriter on all 50 questions. Deterministic retrieval and reranking: seed 42 is fixed but has no effect. |
| E-10 | E-09 + bge-reranker-v2-m3 | 192/48-word chunks; RRF k=60, top-50 per list; top-30 of the fuse ranking (question + v2 rewrite), reranked by score(question, chunk) | 42 | 0.84 | Full pipeline with student v2. Full pipeline R@1/3/5/10/30 identical to kvkk-rewriter on all 50 questions. Deterministic retrieval and reranking: seed 42 is fixed but has no effect. |
| E-11-T | E-05 + bge-reranker-v2-m3 (question and rewrite) | 192/48-word chunks; RRF k=60, top-50 per list; top-30 of the fuse ranking, reranked by (score(question, chunk) + score(rewrite, chunk)) / 2 | 42 | 0.82 | E-11 with the teacher rewrite; compared with E-06. Decided by docs/m3_e11_rule.md (e11_decision.md). Deterministic retrieval and reranking: seed 42 is fixed but has no effect. |
| E-11-S | E-09 + bge-reranker-v2-m3 (question and rewrite) | 192/48-word chunks; RRF k=60, top-50 per list; top-30 of the fuse ranking, reranked by (score(question, chunk) + score(rewrite, chunk)) / 2 | 42 | 0.78 | E-11 with the student v2 rewrite; compared with E-10. Decided by docs/m3_e11_rule.md (e11_decision.md). Deterministic retrieval and reranking: seed 42 is fixed but has no effect. |
| E-11b-T | E-05 + bge-reranker-v2-m3 (question + rewrite as one query) | 192/48-word chunks; RRF k=60, top-50 per list; top-30 of the fuse ranking, reranked by score(question + ' ' + rewrite, chunk) | 42 | 0.80 | Variant, not part of the E-11 decision rule. Deterministic retrieval and reranking: seed 42 is fixed but has no effect. |
| E-11b-S | E-09 + bge-reranker-v2-m3 (question + rewrite as one query) | 192/48-word chunks; RRF k=60, top-50 per list; top-30 of the fuse ranking, reranked by score(question + ' ' + rewrite, chunk) | 42 | 0.76 | Variant, not part of the E-11 decision rule. Deterministic retrieval and reranking: seed 42 is fixed but has no effect. |

## Recall@1/3/5/10/30 (dev)

| Exp-ID | System | R@1 | R@3 | R@5 | R@10 | R@30 |
|---|---|---|---|---|---|---|
| E-01 | E-01 | 0.18 | 0.26 | 0.30 | 0.42 | 0.64 |
| E-02 | E-02 | 0.30 | 0.42 | 0.52 | 0.60 | 0.77 |
| E-03 | E-03 | 0.31 | 0.49 | 0.59 | 0.73 | 0.85 |
| E-04 | E-04 | 0.36 | 0.56 | 0.65 | 0.71 | 0.87 |
| E-05 | E-05 | 0.47 | 0.65 | 0.73 | 0.86 | 0.96 |
| E-06 | teacher/pipe | 0.52 | 0.72 | 0.86 | 0.90 | 0.96 |
| E-07 | zs-llama/fuse | 0.31 | 0.57 | 0.62 | 0.68 | 0.86 |
| E-08 | v1-llama/fuse | 0.43 | 0.65 | 0.69 | 0.81 | 0.94 |
| E-09 | v2-llama/fuse | 0.37 | 0.67 | 0.77 | 0.83 | 0.94 |
| E-10 | v2-llama/pipe | 0.52 | 0.72 | 0.84 | 0.86 | 0.94 |
| E-11-T | teacher/mean | 0.58 | 0.78 | 0.82 | 0.88 | 0.96 |
| E-11-S | v2-llama/mean | 0.50 | 0.67 | 0.78 | 0.84 | 0.94 |
| E-11b-T | teacher/concat | 0.57 | 0.76 | 0.80 | 0.84 | 0.96 |
| E-11b-S | v2-llama/concat | 0.42 | 0.61 | 0.76 | 0.84 | 0.94 |

## Recall@5 by question type (dev; number of questions in brackets)

| Exp-ID | paraphrase (21) | scenario (22) | direct (4) | multi-fact (3) |
|---|---|---|---|---|
| E-01 | 0.48 | 0.18 | 0.00 | 0.33 |
| E-02 | 0.57 | 0.55 | 0.25 | 0.33 |
| E-03 | 0.81 | 0.41 | 0.50 | 0.50 |
| E-04 | 0.81 | 0.55 | 0.25 | 0.83 |
| E-05 | 0.90 | 0.59 | 0.50 | 0.83 |
| E-06 | 0.95 | 0.77 | 0.75 | 1.00 |
| E-07 | 0.76 | 0.59 | 0.00 | 0.67 |
| E-08 | 0.86 | 0.59 | 0.25 | 0.83 |
| E-09 | 0.90 | 0.68 | 0.50 | 0.83 |
| E-10 | 0.95 | 0.73 | 0.75 | 1.00 |
| E-11-T | 0.95 | 0.68 | 0.75 | 1.00 |
| E-11-S | 0.95 | 0.59 | 0.75 | 1.00 |
| E-11b-T | 0.95 | 0.64 | 0.75 | 1.00 |
| E-11b-S | 0.90 | 0.59 | 0.75 | 1.00 |

## All rewriters (dev)

rw: rewrite alone; fuse: question + rewrite (as E-05); pipe: top 30 of fuse reranked by the question (as E-06); pool R@30: the candidate pool the reranker sees. All with BM25 Snowball + e5.

| Rewriter | Kind | rw R@5 | fuse R@5 | fuse R@10 | pipe R@1 | pipe R@5 | pipe R@10 | pool R@30 |
|---|---|---|---|---|---|---|---|---|
| none (question alone) | - | - | 0.65 | 0.71 | 0.50 | 0.81 | 0.83 | 0.87 |
| Gemini teacher | teacher | 0.74 | 0.73 | 0.86 | 0.52 | 0.86 | 0.90 | 0.96 |
| Llama-3.1-8B zero-shot | zero-shot | 0.50 | 0.62 | 0.68 | 0.48 | 0.78 | 0.82 | 0.86 |
| Qwen3-4B zero-shot | zero-shot | 0.47 | 0.67 | 0.79 | 0.50 | 0.81 | 0.83 | 0.91 |
| Kumru-2B zero-shot | zero-shot | 0.54 | 0.61 | 0.67 | 0.50 | 0.80 | 0.84 | 0.88 |
| Llama-3.1-8B QLoRA v1 | qlora | 0.67 | 0.69 | 0.81 | 0.48 | 0.80 | 0.86 | 0.94 |
| Qwen3-4B QLoRA v1 | qlora | 0.64 | 0.69 | 0.82 | 0.50 | 0.80 | 0.84 | 0.88 |
| Kumru-2B QLoRA v1 | qlora | 0.55 | 0.67 | 0.81 | 0.52 | 0.80 | 0.86 | 0.94 |
| Llama-3.1-8B QLoRA v2 | qlora | 0.69 | 0.77 | 0.83 | 0.52 | 0.84 | 0.86 | 0.94 |

## E-11 decision

Rule: `docs/m3_e11_rule.md`, committed before any E-11 run. Δ = R@5(E-11) − R@5(baseline) over the 50 development questions; Δ ≥ +0.06 improvement, Δ ≤ −0.06 worse, otherwise noise.

| Comparison | Baseline R@5 | E-11 R@5 | Δ R@5 | Verdict | Δ R@1 | Δ R@3 | Δ R@10 | Gained at R@5 | Lost at R@5 | Sign test p |
|---|---|---|---|---|---|---|---|---|---|---|
| E-11-T vs E-06 | 0.86 | 0.82 | -0.040 | noise (no difference claimed) | +0.06 | +0.06 | -0.02 | q007, q029 | q008, q014, q019, q048 | 0.69 |
| E-11-S vs E-10 | 0.84 | 0.78 | -0.060 | worse | -0.02 | -0.05 | -0.02 | q007, q029 | q004, q018, q019, q040, q048 | 0.45 |
| E-11b-T vs E-06 | 0.86 | 0.80 | -0.060 | (not decided) worse | +0.05 | +0.04 | -0.06 | q001, q007, q029 | q009, q014, q018, q019, q040, q048 | 0.51 |
| E-11b-S vs E-10 | 0.84 | 0.76 | -0.080 | (not decided) worse | -0.10 | -0.11 | -0.02 | q001, q007, q029 | q004, q009, q013, q018, q019, q046, q048 | 0.34 |

Neither comparison is an improvement: **no claim that E-11 improves the reranking**. Worse: E-11-S.

R@30 is identical to the baseline in every comparison (same pool; checked in the run).
