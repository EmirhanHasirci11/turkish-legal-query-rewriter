# Final stage: DPO and answer evaluation

## DPO (docs/dpo_rule.md)

Pairs: 307 from 228 questions (strict condition: 307). 0 of 1284 training questions were dropped because their source chunk is close to the evidence of a test question.

Trained on NVIDIA GeForce RTX 3080; DPO and v2 rewrites made on the same card with the same precision (training/records/dpo_v1/run.json).

Epoch 2 was chosen on the 63 validation questions. Validation R@5: no_rewrite 0.619, v2 0.587, epoch1 0.651, epoch2 0.667, epoch3 0.667.

Development set (50 questions), Recall@5:

| Stage | Student v2 | DPO | Difference | Gained | Lost | Sign test p | Rule (0.06) |
|---|---|---|---|---|---|---|---|
| before the reranker | 0.67 | 0.67 | +0.00 | q020, q048, q049, q050 | q002, q003, q024, q027 | 1.000 | noise |
| full pipeline | 0.82 | 0.82 | +0.00 | q017 | q019 | 1.000 | noise |

Test questions, full pipeline, Recall@5. The other systems' results were known before DPO was trained, so this is **descriptive** and no decision is based on it.

| Set | n | no rewrite | teacher | student v2 Q6_K | student v2, same run as DPO | **DPO (descriptive)** |
|---|---|---|---|---|---|---|
| 30 new (test_v4) | 30 | 0.60 | 0.73 | 0.70 | 0.70 | 0.70 |
| 20 old (test_v3) | 20 | 0.65 | 0.70 | 0.70 | 0.70 | 0.70 |
| 50 total | 50 | 0.62 | 0.72 | 0.70 | 0.70 | 0.70 |

| Set | DPO against | Gained | Lost | Net | Sign test p |
|---|---|---|---|---|---|
| 30 new (test_v4) | v2-same-run/pipe | q094, q105 | q095, q104 | +0 | 1.000 |
| 30 new (test_v4) | pipe-student | q105 | q104 | +0 | 1.000 |
| 30 new (test_v4) | pipe-teacher | q105 | q095, q104 | -1 | 1.000 |
| 30 new (test_v4) | pipe-none | q094, q103, q105 | - | +3 | 0.250 |
| 20 old (test_v3) | v2-same-run/pipe | - | - | +0 | 1.000 |
| 20 old (test_v3) | pipe-student | - | - | +0 | 1.000 |
| 20 old (test_v3) | pipe-teacher | - | - | +0 | 1.000 |
| 20 old (test_v3) | pipe-none | q090 | - | +1 | 1.000 |
| 50 total | v2-same-run/pipe | q094, q105 | q095, q104 | +0 | 1.000 |
| 50 total | pipe-student | q105 | q104 | +0 | 1.000 |
| 50 total | pipe-teacher | q105 | q095, q104 | -1 | 1.000 |
| 50 total | pipe-none | q094, q103, q105, q090 | - | +4 | 0.125 |

## Answers (docs/answer_eval_rule.md)

Written by gemini-3.8-flash from each pipeline's top 5 chunks, graded blind by the same model. Grounded is over the answers that are not only the "no information" sentence.

| Set | System | n | Correct | Grounded | "No information" (only that sentence) |
|---|---|---|---|---|---|
| 30 new (test_v4) | no rewrite | 30 | 0.60 (18) | 1.00 (21/21) | 9 (9) |
| 30 new (test_v4) | teacher | 30 | 0.73 (22) | 1.00 (26/26) | 4 (4) |
| 30 new (test_v4) | student v2 Q6_K | 30 | 0.70 (21) | 1.00 (25/25) | 5 (5) |
| 20 old (test_v3) | no rewrite | 20 | 0.65 (13) | 1.00 (18/18) | 2 (2) |
| 20 old (test_v3) | teacher | 20 | 0.70 (14) | 1.00 (19/19) | 1 (1) |
| 20 old (test_v3) | student v2 Q6_K | 20 | 0.70 (14) | 1.00 (19/19) | 1 (1) |
| 50 total | no rewrite | 50 | 0.62 (31) | 1.00 (39/39) | 11 (11) |
| 50 total | teacher | 50 | 0.72 (36) | 1.00 (45/45) | 5 (5) |
| 50 total | student v2 Q6_K | 50 | 0.70 (35) | 1.00 (44/44) | 6 (6) |

| Set | System | Against | Gained (correct) | Lost (correct) | Net | Sign test p | Reading |
|---|---|---|---|---|---|---|---|
| 30 new (test_v4) | student v2 Q6_K | no rewrite | q094, q103, q104 | - | +3 | 0.250 | - |
| 30 new (test_v4) | student v2 Q6_K | teacher | - | q095 | -1 | 1.000 | - |
| 30 new (test_v4) | teacher | no rewrite | q094, q095, q103, q104 | - | +4 | 0.125 | - |
| 20 old (test_v3) | student v2 Q6_K | no rewrite | q090 | - | +1 | 1.000 | - |
| 20 old (test_v3) | student v2 Q6_K | teacher | - | - | +0 | 1.000 | - |
| 20 old (test_v3) | teacher | no rewrite | q090 | - | +1 | 1.000 | - |
| 50 total | student v2 Q6_K | no rewrite | q090, q094, q103, q104 | - | +4 | 0.125 | difference, not significant |
| 50 total | student v2 Q6_K | teacher | - | q095 | -1 | 1.000 | noise |
| 50 total | teacher | no rewrite | q090, q094, q095, q103, q104 | - | +5 | 0.062 | difference, not significant |

Gemini cost: answers $0.545 (99 calls), judge $0.314 (79 calls); total $0.859.

## Human check of the grader (Correct, 0/1)

| Check | n | Agreement | Cohen's kappa | Correct: human | Correct: grader | Different |
|---|---|---|---|---|---|---|
| first sheet: the spreadsheet showed only the first lines of the answers | 20 | 0.65 | 0.34 | 7 | 12 | q080, q117, q091, q089, q082, q077, q103 |
| second sheet: 20 other answers, shown in full | 20 | 0.75 | 0.419 | 17 | 12 | q090, q105, q115, q072, q100 |
