# M2 experiments (run m2_v1)

Development set, 50 questions. Recall@k = share of evidence facts found verbatim in the top-k chunks.

| Exp-ID | Model | Config | Seed | Recall@5 (dev) | Notes |
|---|---|---|---|---|---|
| E-01 | BM25 | 192/48-word chunks; k1=1.5, b=0.75; no stemming | 42 | 0.30 | Lexical baseline. R@1/3/5/10/30 identical to kvkk-rag on all 50 questions. Deterministic retrieval: seed 42 is fixed but has no effect. |
| E-02 | BM25 | 192/48-word chunks; k1=1.5, b=0.75; Turkish Snowball stemmer | 42 | 0.52 | E-01 with stemming. R@1/3/5/10/30 identical to kvkk-rag on all 50 questions. Deterministic retrieval: seed 42 is fixed but has no effect. |
| E-03 | multilingual-e5-base | 192/48-word chunks; cosine; 'query: ' / 'passage: ' prefixes | 42 | 0.59 | Dense baseline. R@1/3/5/10 identical to kvkk-rag on all 50 questions. R@30 not saved by kvkk-rag. Deterministic retrieval: seed 42 is fixed but has no effect. |
| E-04 | BM25 (Snowball) + e5 | 192/48-word chunks; RRF k=60; top-50 per list | 42 | 0.65 | Hybrid of E-02 and E-03. R@1/3/5/10/30 identical to kvkk-rag on all 50 questions. Deterministic retrieval: seed 42 is fixed but has no effect. |
| E-05 | BM25 (Snowball) + e5 + Gemini rewrite | 192/48-word chunks; RRF k=60 over 4 lists (question and rewrite, each BM25 + e5); top-50 per list | 42 | 0.73 | E-04 plus the cached Gemini teacher rewrite (no API call). R@30 identical to kvkk-rag on all 50 questions. R@1/3/5/10 not saved by kvkk-rag. Deterministic retrieval: seed 42 is fixed but has no effect. |

## Recall@1/3/5/10/30 (dev)

| Exp-ID | Model | R@1 | R@3 | R@5 | R@10 | R@30 |
|---|---|---|---|---|---|---|
| E-01 | BM25 | 0.18 | 0.26 | 0.30 | 0.42 | 0.64 |
| E-02 | BM25 | 0.30 | 0.42 | 0.52 | 0.60 | 0.77 |
| E-03 | multilingual-e5-base | 0.31 | 0.49 | 0.59 | 0.73 | 0.85 |
| E-04 | BM25 (Snowball) + e5 | 0.36 | 0.56 | 0.65 | 0.71 | 0.87 |
| E-05 | BM25 (Snowball) + e5 + Gemini rewrite | 0.47 | 0.65 | 0.73 | 0.86 | 0.96 |
