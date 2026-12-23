# Decisions made while running the final stage

| # | Decision | Reason |
|---|---|---|
| 1 | Sample k (0-7) uses seed 42 + k | One seed for all eight samples of a question would give the same text eight times |
| 2 | Only temperature and top_p are active when sampling; llama.cpp's default top_k and min_p are off | The brief names only these two |
| 3 | The pool holds the guide chunks of the validation questions too (283 = 269 train + 14 validation) | The epoch is chosen by the rank of validation source chunks, so they must be in the pool |
| 4 | "50 test questions" = test_v4 (30) + test_v3 (20) | As in `results/test_v4` |
| 5 | Any digit not in the question blocks a chosen rewrite, also "6698" | The brief says no number or article number that is not in the question; the rewrite prompt says the same |
| 6 | "Answers the question" is checked by a fixed text rule, not by an LLM | Repeatable, free, and fixed before scoring; it can miss an answer hidden inside a question |
| 7 | test_v3's top-5 chunks are recomputed from its saved rewrites | Only its scores were saved on 2026-10-20, not its rankings; every recomputed R@k must equal the saved one |
| 8 | DPO is compared with v2 as bf16 on the same Colab GPU type, not with v2 Q6_K | Otherwise the difference would mix DPO with quantization and runtime |
| 9 | The notebook also makes v2 bf16 rewrites of dev (check against the committed ones) and of the test questions | Shows that the right adapter was loaded, and gives the descriptive test row a like-for-like comparison |
| 10 | DPO loop written in this repo (`training/dpo.py`), not TRL | Same encoding, collation and versions as the v2 training, and it can be tested locally |
| 11 | LoRA dropout is off during DPO | The reference log-probabilities are computed without dropout; with it the two sides would differ by noise |
| 12 | Batch: 8 pairs per step in micro-batches of 4, halved automatically if memory runs out | The step size, and so the result, stays the same when the micro-batch shrinks |
| 13 | Answers identical in input are requested once | Same model, prompt, chunks and temperature 0; saves cost and removes noise between systems |
| 14 | The dev comparison uses v2's committed bf16 rewrites (`data/rewrites/students/`), made on a Colab L4 with the same code | Their scores are already published in `results/m3_v1`; the notebook's fresh v2 run only checks the adapter |
| 15 | The notebook is uploaded with its code and data inside (`colab/dpo_colab.ipynb`, git-ignored) | Nothing is pushed in this stage, so Colab cannot clone the current code; the file holds corpus text, which is not in git |
| 16 | A second notebook for an A100, with its own Drive folder and zip; the L4 run counts if both finish | No L4 was available for a while; fixing which run counts beforehand avoids choosing the better one |
| 17 | DPO can also be trained on the local RTX 3080, with 4-bit rewrites on both sides | Neither L4 nor A100 could be reached on Colab; the comparison stays within one GPU and one precision |
| 18 | A second human check with 20 answers to other questions, on a page that shows the whole text | In the first check the spreadsheet showed only the first lines of multi-line answers (noticed by the human scorer; in all 7 disagreements the first line alone explains the human score). The grader scores of the first sheet had been seen by then, so it cannot be repeated. The first result stays in the report, and the second is reported as it comes out |
