# Reference numbers from kvkk-rewriter (development set only)

`kvkk_rewriter_dev_per_question.csv` holds the per-question Recall@k that the earlier project
[kvkk-rewriter](https://github.com/EmirhanHasirci11/kvkk-rewriter) (commit `fa20e90`) saved for the 50 development
questions: 4,900 values. `scripts/check_reproduction_m3.py` compares every M3 run against it. Only `dev` rows were
copied; kvkk-rewriter's held-out and test-set numbers are not in this repository.

Columns: `system`, `id` (question), `k`, `value` (Recall@k), and the kvkk-rewriter file and column it was copied from.

| system | kvkk-rewriter source | k | Notes |
|---|---|---|---|
| `question/pipe`, `teacher/pipe`, `v1-kumru/pipe`, `v1-qwen/pipe`, `v1-llama/pipe` | `results/pipeline_v1_per_question.csv` (gate 6) | 1, 3, 5, 10, 30 | full pipeline with the reranker; same as M3's pipe systems |
| `v2-llama/pipe` | `results/pipeline_v2_dev_per_question.csv` (gate 7) | 1, 3, 5, 10, 30 | |
| `check-p5/question/hybrid`, `check-p5/teacher/rw`, `check-p5/teacher/fuse` | `results/sanity_v1_per_question.csv` | 1, 3, 5, 10 | prefix-5 stemmer |
| `check-p5/<student>/rw`, `check-p5/<student>/fuse` | `results/eval_{zs,qlora_v1,qlora_v2}_<model>_dev_v1_per_question.csv` (gates 4a, 4b, 7) | 1, 3, 5, 10 | prefix-5 stemmer; seven student rewrite files |

kvkk-rewriter scored rewrites without the reranker (rw, fuse) with kvkk-rag's 5-letter prefix stemmer. M3 uses the
Turkish Snowball stemmer throughout (as M2's E-05), so those numbers are re-run only as `check-p5/...` systems for
this check; M3's own rw / fuse numbers (E-07, E-08, E-09) are new.
