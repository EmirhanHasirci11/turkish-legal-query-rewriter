# Final test (docs/test_v4_rule.md)

Recall@5. The rule applies to the 30 new questions only; the other rows are descriptive. test_v3's three reranker columns are the saved results of 2026-10-20; its other four columns were run with this test.

| Set | n | BM25 | BM25 + Snowball | e5 | Hybrid | Hybrid + reranker, no rewrite | Hybrid + reranker, teacher rewrite | Hybrid + reranker, student v2 Q6_K |
|---|---|---|---|---|---|---|---|---|
| 30 new (test_v4) | 30 | 0.27 | 0.27 | 0.50 | 0.57 | 0.60 | 0.73 | 0.70 |
| 20 old (test_v3) | 20 | 0.20 | 0.15 | 0.45 | 0.50 | 0.65 | 0.70 | 0.70 |
| 50 total | 50 | 0.24 | 0.22 | 0.48 | 0.54 | 0.62 | 0.72 | 0.70 |

## Questions gained and lost at Recall@5

| Set | System | Against | Gained | Lost | Net | Δ R@5 | Sign test p | Rule |
|---|---|---|---|---|---|---|---|---|
| 30 new (test_v4) | Hybrid + reranker, student v2 Q6_K | Hybrid + reranker, no rewrite | q094, q103, q104 | - | +3 | +0.100 | 0.250 | noise |
| 30 new (test_v4) | Hybrid + reranker, student v2 Q6_K | Hybrid + reranker, teacher rewrite | - | q095 | -1 | -0.033 | 1.000 | noise |
| 30 new (test_v4) | Hybrid + reranker, teacher rewrite | Hybrid + reranker, no rewrite | q094, q095, q103, q104 | - | +4 | +0.133 | 0.125 | - |
| 30 new (test_v4) | Hybrid + reranker, no rewrite | Hybrid | q092, q093, q096, q106, q117 | q094, q104, q105, q109 | +1 | +0.033 | 1.000 | - |
| 20 old (test_v3) | Hybrid + reranker, student v2 Q6_K | Hybrid + reranker, no rewrite | q090 | - | +1 | +0.050 | 1.000 | - |
| 20 old (test_v3) | Hybrid + reranker, student v2 Q6_K | Hybrid + reranker, teacher rewrite | - | - | +0 | +0.000 | 1.000 | - |
| 20 old (test_v3) | Hybrid + reranker, teacher rewrite | Hybrid + reranker, no rewrite | q090 | - | +1 | +0.050 | 1.000 | - |
| 20 old (test_v3) | Hybrid + reranker, no rewrite | Hybrid | q077, q081, q085 | - | +3 | +0.150 | 0.250 | - |
| 50 total | Hybrid + reranker, student v2 Q6_K | Hybrid + reranker, no rewrite | q094, q103, q104, q090 | - | +4 | +0.080 | 0.125 | - |
| 50 total | Hybrid + reranker, student v2 Q6_K | Hybrid + reranker, teacher rewrite | - | q095 | -1 | -0.020 | 1.000 | - |
| 50 total | Hybrid + reranker, teacher rewrite | Hybrid + reranker, no rewrite | q094, q095, q103, q104, q090 | - | +5 | +0.100 | 0.062 | - |
| 50 total | Hybrid + reranker, no rewrite | Hybrid | q092, q093, q096, q106, q117, q077, q081, q085 | q094, q104, q105, q109 | +4 | +0.080 | 0.388 | - |

## 30 new (test_v4): Recall@k

| System | R@1 | R@3 | R@5 | R@10 | R@30 |
|---|---|---|---|---|---|
| BM25 | 0.10 | 0.20 | 0.27 | 0.47 | 0.73 |
| BM25 + Snowball | 0.07 | 0.20 | 0.27 | 0.50 | 0.63 |
| e5 | 0.13 | 0.37 | 0.50 | 0.70 | 0.80 |
| Hybrid | 0.13 | 0.47 | 0.57 | 0.67 | 0.83 |
| Hybrid + reranker, no rewrite | 0.33 | 0.57 | 0.60 | 0.77 | 0.83 |
| Hybrid + reranker, teacher rewrite | 0.37 | 0.57 | 0.73 | 0.87 | 0.97 |
| Hybrid + reranker, student v2 Q6_K | 0.37 | 0.60 | 0.70 | 0.80 | 0.87 |

## 20 old (test_v3): Recall@k

| System | R@1 | R@3 | R@5 | R@10 | R@30 |
|---|---|---|---|---|---|
| BM25 | 0.05 | 0.15 | 0.20 | 0.25 | 0.50 |
| BM25 + Snowball | 0.10 | 0.15 | 0.15 | 0.35 | 0.70 |
| e5 | 0.15 | 0.35 | 0.45 | 0.45 | 0.85 |
| Hybrid | 0.05 | 0.30 | 0.50 | 0.55 | 0.75 |
| Hybrid + reranker, no rewrite | 0.10 | 0.55 | 0.65 | 0.65 | 0.75 |
| Hybrid + reranker, teacher rewrite | 0.10 | 0.60 | 0.70 | 0.70 | 0.95 |
| Hybrid + reranker, student v2 Q6_K | 0.15 | 0.60 | 0.70 | 0.70 | 0.90 |

## 50 total: Recall@k

| System | R@1 | R@3 | R@5 | R@10 | R@30 |
|---|---|---|---|---|---|
| BM25 | 0.08 | 0.18 | 0.24 | 0.38 | 0.64 |
| BM25 + Snowball | 0.08 | 0.18 | 0.22 | 0.44 | 0.66 |
| e5 | 0.14 | 0.36 | 0.48 | 0.60 | 0.82 |
| Hybrid | 0.10 | 0.40 | 0.54 | 0.62 | 0.80 |
| Hybrid + reranker, no rewrite | 0.24 | 0.56 | 0.62 | 0.72 | 0.80 |
| Hybrid + reranker, teacher rewrite | 0.26 | 0.58 | 0.72 | 0.80 | 0.96 |
| Hybrid + reranker, student v2 Q6_K | 0.28 | 0.60 | 0.70 | 0.76 | 0.88 |
