# Reproduction of kvkk-rag numbers (run m2_v1)

Old values: `reference/kvkk_rag_dev_per_question.csv` (kvkk-rag commit `f03c563`). New values: this run. A question differs when its Recall@k is not identical. Means over the 50 development questions.

| System | k | Old mean | New mean | Questions differing | Status |
|---|---|---|---|---|---|
| E-01 | 1 | 0.18 | 0.18 | 0 | identical |
| E-01 | 3 | 0.26 | 0.26 | 0 | identical |
| E-01 | 5 | 0.30 | 0.30 | 0 | identical |
| E-01 | 10 | 0.42 | 0.42 | 0 | identical |
| E-01 | 30 | 0.64 | 0.64 | 0 | identical |
| E-02 | 1 | 0.30 | 0.30 | 0 | identical |
| E-02 | 3 | 0.42 | 0.42 | 0 | identical |
| E-02 | 5 | 0.52 | 0.52 | 0 | identical |
| E-02 | 10 | 0.60 | 0.60 | 0 | identical |
| E-02 | 30 | 0.77 | 0.77 | 0 | identical |
| E-03 | 1 | 0.31 | 0.31 | 0 | identical |
| E-03 | 3 | 0.49 | 0.49 | 0 | identical |
| E-03 | 5 | 0.59 | 0.59 | 0 | identical |
| E-03 | 10 | 0.73 | 0.73 | 0 | identical |
| E-03 | 30 | - | 0.85 | - | no old value (new number) |
| E-04 | 1 | 0.36 | 0.36 | 0 | identical |
| E-04 | 3 | 0.56 | 0.56 | 0 | identical |
| E-04 | 5 | 0.65 | 0.65 | 0 | identical |
| E-04 | 10 | 0.71 | 0.71 | 0 | identical |
| E-04 | 30 | 0.87 | 0.87 | 0 | identical |
| E-05 | 1 | - | 0.47 | - | no old value (new number) |
| E-05 | 3 | - | 0.65 | - | no old value (new number) |
| E-05 | 5 | - | 0.73 | - | no old value (new number) |
| E-05 | 10 | - | 0.86 | - | no old value (new number) |
| E-05 | 30 | 0.96 | 0.96 | 0 | identical |
| check-hybrid-prefix5 | 1 | 0.38 | 0.38 | 0 | identical |
| check-hybrid-prefix5 | 3 | 0.56 | 0.56 | 0 | identical |
| check-hybrid-prefix5 | 5 | 0.64 | 0.64 | 0 | identical |
| check-hybrid-prefix5 | 10 | 0.73 | 0.73 | 0 | identical |
| check-hybrid-prefix5 | 30 | 0.87 | 0.87 | 0 | identical |
| check-fuse-prefix5 | 1 | 0.47 | 0.47 | 0 | identical |
| check-fuse-prefix5 | 3 | 0.67 | 0.67 | 0 | identical |
| check-fuse-prefix5 | 5 | 0.71 | 0.71 | 0 | identical |
| check-fuse-prefix5 | 10 | 0.81 | 0.81 | 0 | identical |
| check-fuse-prefix5 | 30 | 0.96 | 0.96 | 0 | identical |

Compared values: 1500; identical: 1500; differing: 0.
