# Reference numbers from kvkk-rag

`kvkk_rag_dev_per_question.csv` holds the per-question Recall@k that the earlier project
[kvkk-rag](https://github.com/EmirhanHasirci11/kvkk-rag) (commit `f03c563`) saved for the same 50 development
questions, corpus and chunking. `scripts/check_reproduction.py` compares every M2 run against it.

Columns: `system`, `id` (question), `k`, `value` (Recall@k), and the kvkk-rag file and column it was copied from.

| system | kvkk-rag name | k available | Notes |
|---|---|---|---|
| E-01 | `bm25-none` | 1, 3, 5, 10, 30 | |
| E-02 | `bm25-snow` | 1, 3, 5, 10, 30 | |
| E-03 | `e5` | 1, 3, 5, 10 | R@30 was not saved |
| E-04 | `hyb-snow` | 1, 3, 5, 10, 30 | |
| E-05 | `fuse-snow` | 30 | only the candidate pool was saved for the Snowball variant |
| check-hybrid-prefix5 | `hyb-p5` | 1, 3, 5, 10, 30 | E-04 with the 5-letter prefix stemmer, kvkk-rag's main hybrid |
| check-fuse-prefix5 | `fuse` | 1, 3, 5, 10, 30 | E-05 with the 5-letter prefix stemmer, kvkk-rag's main rewrite system |

The two `check-*` systems are not M2 experiments. They are run only by `scripts/check_reproduction.py`, so that
kvkk-rag's headline numbers, which used the prefix stemmer, are also checked.
