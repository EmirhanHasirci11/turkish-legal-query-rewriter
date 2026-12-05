# Reproduction check (run m3_v1)

## M2 experiments

E-01..E-05 against `results/m2_v1/per_question.csv`: 1250 values, all identical.

## kvkk-rewriter (development set)

Old values: `reference/kvkk_rewriter/kvkk_rewriter_dev_per_question.csv` (kvkk-rewriter commit `fa20e90`). Means over the 50 development questions; a question differs when its Recall@k is not identical. `check-p5/...` systems use kvkk-rag's 5-letter prefix stemmer, as kvkk-rewriter's rw / fuse scoring did; they are run only for this check.

| System | k | Old mean | New mean | Questions differing | Status |
|---|---|---|---|---|---|
| check-p5/question/hybrid | 1 | 0.38 | 0.38 | 0 | identical |
| check-p5/question/hybrid | 3 | 0.56 | 0.56 | 0 | identical |
| check-p5/question/hybrid | 5 | 0.64 | 0.64 | 0 | identical |
| check-p5/question/hybrid | 10 | 0.73 | 0.73 | 0 | identical |
| check-p5/teacher/rw | 1 | 0.37 | 0.37 | 0 | identical |
| check-p5/teacher/rw | 3 | 0.67 | 0.67 | 0 | identical |
| check-p5/teacher/rw | 5 | 0.75 | 0.75 | 0 | identical |
| check-p5/teacher/rw | 10 | 0.78 | 0.78 | 0 | identical |
| check-p5/teacher/fuse | 1 | 0.47 | 0.47 | 0 | identical |
| check-p5/teacher/fuse | 3 | 0.67 | 0.67 | 0 | identical |
| check-p5/teacher/fuse | 5 | 0.71 | 0.71 | 0 | identical |
| check-p5/teacher/fuse | 10 | 0.81 | 0.81 | 0 | identical |
| check-p5/zs-llama/rw | 1 | 0.19 | 0.19 | 0 | identical |
| check-p5/zs-llama/rw | 3 | 0.37 | 0.37 | 0 | identical |
| check-p5/zs-llama/rw | 5 | 0.49 | 0.49 | 0 | identical |
| check-p5/zs-llama/rw | 10 | 0.58 | 0.58 | 0 | identical |
| check-p5/zs-llama/fuse | 1 | 0.31 | 0.31 | 0 | identical |
| check-p5/zs-llama/fuse | 3 | 0.51 | 0.51 | 0 | identical |
| check-p5/zs-llama/fuse | 5 | 0.59 | 0.59 | 0 | identical |
| check-p5/zs-llama/fuse | 10 | 0.69 | 0.69 | 0 | identical |
| check-p5/zs-qwen/rw | 1 | 0.17 | 0.17 | 0 | identical |
| check-p5/zs-qwen/rw | 3 | 0.33 | 0.33 | 0 | identical |
| check-p5/zs-qwen/rw | 5 | 0.42 | 0.42 | 0 | identical |
| check-p5/zs-qwen/rw | 10 | 0.72 | 0.72 | 0 | identical |
| check-p5/zs-qwen/fuse | 1 | 0.41 | 0.41 | 0 | identical |
| check-p5/zs-qwen/fuse | 3 | 0.61 | 0.61 | 0 | identical |
| check-p5/zs-qwen/fuse | 5 | 0.67 | 0.67 | 0 | identical |
| check-p5/zs-qwen/fuse | 10 | 0.77 | 0.77 | 0 | identical |
| check-p5/zs-kumru/rw | 1 | 0.24 | 0.24 | 0 | identical |
| check-p5/zs-kumru/rw | 3 | 0.40 | 0.40 | 0 | identical |
| check-p5/zs-kumru/rw | 5 | 0.44 | 0.44 | 0 | identical |
| check-p5/zs-kumru/rw | 10 | 0.60 | 0.60 | 0 | identical |
| check-p5/zs-kumru/fuse | 1 | 0.33 | 0.33 | 0 | identical |
| check-p5/zs-kumru/fuse | 3 | 0.51 | 0.51 | 0 | identical |
| check-p5/zs-kumru/fuse | 5 | 0.55 | 0.55 | 0 | identical |
| check-p5/zs-kumru/fuse | 10 | 0.67 | 0.67 | 0 | identical |
| check-p5/v1-llama/rw | 1 | 0.32 | 0.32 | 0 | identical |
| check-p5/v1-llama/rw | 3 | 0.51 | 0.51 | 0 | identical |
| check-p5/v1-llama/rw | 5 | 0.61 | 0.61 | 0 | identical |
| check-p5/v1-llama/rw | 10 | 0.78 | 0.78 | 0 | identical |
| check-p5/v1-llama/fuse | 1 | 0.43 | 0.43 | 0 | identical |
| check-p5/v1-llama/fuse | 3 | 0.67 | 0.67 | 0 | identical |
| check-p5/v1-llama/fuse | 5 | 0.69 | 0.69 | 0 | identical |
| check-p5/v1-llama/fuse | 10 | 0.81 | 0.81 | 0 | identical |
| check-p5/v1-qwen/rw | 1 | 0.26 | 0.26 | 0 | identical |
| check-p5/v1-qwen/rw | 3 | 0.55 | 0.55 | 0 | identical |
| check-p5/v1-qwen/rw | 5 | 0.61 | 0.61 | 0 | identical |
| check-p5/v1-qwen/rw | 10 | 0.70 | 0.70 | 0 | identical |
| check-p5/v1-qwen/fuse | 1 | 0.33 | 0.33 | 0 | identical |
| check-p5/v1-qwen/fuse | 3 | 0.59 | 0.59 | 0 | identical |
| check-p5/v1-qwen/fuse | 5 | 0.69 | 0.69 | 0 | identical |
| check-p5/v1-qwen/fuse | 10 | 0.77 | 0.77 | 0 | identical |
| check-p5/v1-kumru/rw | 1 | 0.26 | 0.26 | 0 | identical |
| check-p5/v1-kumru/rw | 3 | 0.41 | 0.41 | 0 | identical |
| check-p5/v1-kumru/rw | 5 | 0.49 | 0.49 | 0 | identical |
| check-p5/v1-kumru/rw | 10 | 0.74 | 0.74 | 0 | identical |
| check-p5/v1-kumru/fuse | 1 | 0.34 | 0.34 | 0 | identical |
| check-p5/v1-kumru/fuse | 3 | 0.55 | 0.55 | 0 | identical |
| check-p5/v1-kumru/fuse | 5 | 0.69 | 0.69 | 0 | identical |
| check-p5/v1-kumru/fuse | 10 | 0.81 | 0.81 | 0 | identical |
| check-p5/v2-llama/rw | 1 | 0.32 | 0.32 | 0 | identical |
| check-p5/v2-llama/rw | 3 | 0.52 | 0.52 | 0 | identical |
| check-p5/v2-llama/rw | 5 | 0.69 | 0.69 | 0 | identical |
| check-p5/v2-llama/rw | 10 | 0.81 | 0.81 | 0 | identical |
| check-p5/v2-llama/fuse | 1 | 0.45 | 0.45 | 0 | identical |
| check-p5/v2-llama/fuse | 3 | 0.71 | 0.71 | 0 | identical |
| check-p5/v2-llama/fuse | 5 | 0.73 | 0.73 | 0 | identical |
| check-p5/v2-llama/fuse | 10 | 0.81 | 0.81 | 0 | identical |
| question/pipe | 1 | 0.50 | 0.50 | 0 | identical |
| question/pipe | 3 | 0.74 | 0.74 | 0 | identical |
| question/pipe | 5 | 0.81 | 0.81 | 0 | identical |
| question/pipe | 10 | 0.83 | 0.83 | 0 | identical |
| question/pipe | 30 | 0.87 | 0.87 | 0 | identical |
| teacher/pipe | 1 | 0.52 | 0.52 | 0 | identical |
| teacher/pipe | 3 | 0.72 | 0.72 | 0 | identical |
| teacher/pipe | 5 | 0.86 | 0.86 | 0 | identical |
| teacher/pipe | 10 | 0.90 | 0.90 | 0 | identical |
| teacher/pipe | 30 | 0.96 | 0.96 | 0 | identical |
| v1-kumru/pipe | 1 | 0.52 | 0.52 | 0 | identical |
| v1-kumru/pipe | 3 | 0.70 | 0.70 | 0 | identical |
| v1-kumru/pipe | 5 | 0.80 | 0.80 | 0 | identical |
| v1-kumru/pipe | 10 | 0.86 | 0.86 | 0 | identical |
| v1-kumru/pipe | 30 | 0.94 | 0.94 | 0 | identical |
| v1-qwen/pipe | 1 | 0.50 | 0.50 | 0 | identical |
| v1-qwen/pipe | 3 | 0.72 | 0.72 | 0 | identical |
| v1-qwen/pipe | 5 | 0.80 | 0.80 | 0 | identical |
| v1-qwen/pipe | 10 | 0.84 | 0.84 | 0 | identical |
| v1-qwen/pipe | 30 | 0.88 | 0.88 | 0 | identical |
| v1-llama/pipe | 1 | 0.48 | 0.48 | 0 | identical |
| v1-llama/pipe | 3 | 0.70 | 0.70 | 0 | identical |
| v1-llama/pipe | 5 | 0.80 | 0.80 | 0 | identical |
| v1-llama/pipe | 10 | 0.86 | 0.86 | 0 | identical |
| v1-llama/pipe | 30 | 0.94 | 0.94 | 0 | identical |
| v2-llama/pipe | 1 | 0.52 | 0.52 | 0 | identical |
| v2-llama/pipe | 3 | 0.72 | 0.72 | 0 | identical |
| v2-llama/pipe | 5 | 0.84 | 0.84 | 0 | identical |
| v2-llama/pipe | 10 | 0.86 | 0.86 | 0 | identical |
| v2-llama/pipe | 30 | 0.94 | 0.94 | 0 | identical |

Compared values: 4900; identical: 4900; differing: 0.
