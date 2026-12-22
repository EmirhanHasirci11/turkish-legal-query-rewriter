# Final stage: DPO and answer evaluation

## DPO (docs/dpo_rule.md)

Pairs: 307 from 228 questions (strict condition: 307). 0 of 1284 training questions were dropped because their source chunk is close to the evidence of a test question.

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
