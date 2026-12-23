# turkish-legal-query-rewriter

Retrieval over Turkish data protection law (KVKK), and query rewriting to close the gap between how people ask
and how the law is written. A user asks *"Sitemiz hacklendi, kime haber vermeliyiz?"*; the answer is in a sentence
about *"kanuni olmayan yollarla elde edilmesi"* and *"Kurula bildirir"*, without a single word in common.

This is a BIL539 term project. The repository grows milestone by milestone; **this version holds Milestones 2 and
3, the final test, and the final stage (DPO and an evaluation of the answers)**. M2: the corpus, the evaluation data, and the retrieval baselines that later milestones are measured against,
including retrieval with rewrites from a large teacher model (Gemini). M3: small students distilled from the teacher
with QLoRA, the reranked pipeline, a new reranking experiment (E-11), error and bias analysis, and compute cost.
Every M2 and M3 number is on the 50-question development set; the final test set (`data/eval/test_v4.jsonl`) is not
used in either.

## Final test results at a glance

Run once on 2026-12-22, under a rule committed before the run ([`docs/test_v4_rule.md`](docs/test_v4_rule.md)). Recall@5;
the main result is student v2 (GGUF Q6_K, on an RTX 3080) in the full pipeline on the 30 new questions: **0.70**.

| Set | BM25 | BM25 + Snowball | e5 | Hybrid | + reranker, no rewrite | + reranker, teacher | + reranker, student v2 Q6_K |
|---|---|---|---|---|---|---|---|
| 30 new (`test_v4`) | 0.27 | 0.27 | 0.50 | 0.57 | 0.60 | 0.73 | **0.70** |
| 20 old (`test_v3`) | 0.20 | 0.15 | 0.45 | 0.50 | 0.65 | 0.70 | 0.70 |
| 50 total | 0.24 | 0.22 | 0.48 | 0.54 | 0.62 | 0.72 | 0.70 |

**`test_v3` was run on 20 October 2026** (kvkk-rewriter, commit `977dd14`). Its three reranker columns are those saved
results, not a new run; its BM25, BM25 + Snowball, e5 and hybrid columns were missing and were run once on 2026-12-22. The
test_v3 and total rows are descriptive: the rule applies to the 30 new questions only.

| 30 new questions | Gained at R@5 | Lost at R@5 | Net | Sign test p | Rule (noise: 3 questions or fewer) |
|---|---|---|---|---|---|
| Student v2 against no rewrite | q094, q103, q104 | none | +3 (+0.10) | 0.250 | noise |
| Student v2 against the teacher | none | q095 | -1 (-0.03) | 1.000 | noise |

- **No difference is claimed for the student**, neither over no rewrite nor under the teacher. Noise does not mean equal: 30
  questions cannot show a difference this small.
- **The rewrite's gains are all on replaced questions.** 14 of the 30 draft questions were replaced before the run because
  they were too close to the training data. On those 14, no rewrite / teacher / student find 6 / 10 / 9; on the 16 unchanged
  questions all three find the same 12.
- **The teacher keeps the wider pool**: R@30 0.97, against 0.87 for the student and 0.83 without a rewrite.
- **Lower than on the development set**: student v2 Q6_K 0.70 (dev 0.84), teacher 0.73 (0.86), no rewrite 0.60 (0.81). The
  Snowball stemmer, worth +0.22 for BM25 on the development set, gives nothing here (0.27 with and without).
- **The student misses 9 of 30**: q091, q095, q099, q100, q101, q105, q108, q109, q115. The teacher misses the same ones
  except q095.
- **Cost and latency.** The 30 teacher rewrites cost $0.098. The student takes 0.78 s per rewrite (p50) on the RTX 3080.

All comparisons with question ids, and R@1 to R@30: [`results/test_v4/report.md`](results/test_v4/report.md).

## Final stage at a glance: DPO and answers

Rules written before the results: [`docs/dpo_rule.md`](docs/dpo_rule.md), [`docs/answer_eval_rule.md`](docs/answer_eval_rule.md).
Decisions made on the way: [`docs/final_decisions.md`](docs/final_decisions.md). All tables: [`results/final_v1/report.md`](results/final_v1/report.md).

**DPO changes nothing measurable.** Student v2 sampled 8 rewrites for each of its 1,284 training questions; a rewrite that puts
the source chunk in the top 5 is preferred over one that leaves it below rank 10. This gave 307 pairs from 228 questions.
Recall@5 on the development set, DPO against v2:

| Stage | Student v2 | DPO | Difference | Gained | Lost | Rule (0.06) |
|---|---|---|---|---|---|---|
| Before the reranker (hybrid) | 0.67 | 0.67 | 0.00 | q020, q048, q049, q050 | q002, q003, q024, q027 | noise |
| Full pipeline | 0.82 | 0.82 | 0.00 | q017 | q019 | noise |

Full pipeline on the test questions. The other systems' results were known before, so the DPO column is **descriptive**:

| Set | No rewrite | Teacher | Student v2 Q6_K | Student v2, same run as DPO | DPO (descriptive) |
|---|---|---|---|---|---|
| 30 new (`test_v4`) | 0.60 | 0.73 | 0.70 | 0.70 | 0.70 |
| 20 old (`test_v3`) | 0.65 | 0.70 | 0.70 | 0.70 | 0.70 |
| 50 total | 0.62 | 0.72 | 0.70 | 0.70 | 0.70 |

- Against v2 of the same run, DPO gains q094 and q105 and loses q095 and q104.
- **DPO ran on a local RTX 3080, not on a Colab L4**, because Colab gave no GPU. The merged bf16 model does not fit in 10 GB, so
  both v2 and DPO rewrites were made with the 4-bit (NF4) model. This lowers v2 itself: 0.67 before the reranker against 0.77
  with bf16, 0.82 against 0.84 in the full pipeline. The DPO comparison is within 4-bit only.
- **The pairs were memorized.** The training loss falls from 0.69 to 0.04 by the end of epoch 2 and to about 0.001 in epoch 3.
  Epoch 2 was used: validation R@5 0.587 (v2), 0.651, 0.667, 0.667 (epochs 1 to 3), that is 5 of 63 questions over v2. The gain
  did not carry over to the development set.

**Answers follow retrieval.** gemini-3.8-flash answered the 50 test questions from each pipeline's top 5 chunks, and the same model
graded the answers without seeing the system name:

| System | Correct | Grounded | "No information" |
|---|---|---|---|
| No rewrite | 0.62 (31 of 50) | 39 of 39 | 11 |
| Teacher rewrite | 0.72 (36) | 45 of 45 | 5 |
| Student v2 Q6_K | 0.70 (35) | 44 of 44 | 6 |

- Student against no rewrite: gains q090, q094, q103, q104, loses none (sign test p = 0.125): above the noise limit, **not
  statistically significant**. Student against the teacher: loses q095 (noise).
- An answer was graded correct exactly when the evidence was in the top 5, so on these questions Correct equals Recall@5.
- **Human check.** On 20 answers shown in full, a person agreed with the grader on 15 (0.75, Cohen's kappa 0.42). All 5
  disagreements are answers the person accepted and the grader did not. An earlier sheet of 20 other answers gave 0.65 (kappa
  0.34), but the spreadsheet showed only the first lines of the answers.
- Gemini cost of this stage: $0.86.

## M3 results at a glance

Development set, 50 questions; one question is 0.02. Every rewrite is read from a cached file (no LLM call); the
students were trained on a Colab L4 and the training is repeatable from `notebooks/m3_students.ipynb`.
`./run_m3.sh` reproduces every number, table and figure below. Full table with notes:
[`results/m3_v1/experiments.md`](results/m3_v1/experiments.md).

| Exp-ID | Model | Config | Seed | Recall@5 (dev) | Notes |
|---|---|---|---|---|---|
| E-01..E-05 | M2 baselines | unchanged | 42 | 0.30 / 0.52 / 0.59 / 0.65 / 0.73 | Re-run; identical to `results/m2_v1`. |
| E-06 | E-05 + bge-reranker-v2-m3 | top-30 of E-05 reranked by score(question, chunk) | 42 | 0.86 | Teacher rewrite. Reproduces kvkk-rewriter (gate 6) on every question. |
| E-07 | hybrid + Llama-3.1-8B-Instruct zero-shot rewrite | fuse (question + rewrite, BM25 Snowball + e5, RRF) | 42 | 0.62 | Under no rewrite (E-04, 0.65). |
| E-08 | hybrid + QLoRA student v1 (Llama-3.1-8B) | fuse; 966 train pairs, last epoch | 42 | 0.69 | |
| E-09 | hybrid + QLoRA student v2 (Llama-3.1-8B) | fuse; 1,347 pairs (1,284 train / 63 val), best-val epoch 2, bf16 | 42 | 0.77 | Teacher (E-05) 0.73. |
| E-10 | E-09 + bge-reranker-v2-m3 | top-30 of E-09 reranked by score(question, chunk) | 42 | 0.84 | Full pipeline. Reproduces kvkk-rewriter (gate 7) on every question. |
| E-11-T / E-11-S | E-06 / E-10 with the reranker seeing the rewrite | (score(question) + score(rewrite)) / 2 | 42 | 0.82 / 0.78 | **No improvement** (rule below). |
| E-11b-T / E-11b-S | the same, one concatenated query | score(question + " " + rewrite) | 42 | 0.80 / 0.76 | Variant, not decided. |

| Exp-ID | R@1 | R@3 | R@5 | R@10 | R@30 |
|---|---|---|---|---|---|
| E-04 question alone | 0.36 | 0.56 | 0.65 | 0.71 | 0.87 |
| E-05 + teacher rewrite | 0.47 | 0.65 | 0.73 | 0.86 | 0.96 |
| E-06 E-05 + reranker | 0.52 | 0.72 | 0.86 | 0.90 | 0.96 |
| E-07 Llama zero-shot | 0.31 | 0.57 | 0.62 | 0.68 | 0.86 |
| E-08 student v1 | 0.43 | 0.65 | 0.69 | 0.81 | 0.94 |
| E-09 student v2 | 0.37 | 0.67 | 0.77 | 0.83 | 0.94 |
| E-10 E-09 + reranker | 0.52 | 0.72 | 0.84 | 0.86 | 0.94 |
| E-11-T teacher, reranker sees the rewrite | 0.58 | 0.78 | 0.82 | 0.88 | 0.96 |
| E-11-S student v2, reranker sees the rewrite | 0.50 | 0.67 | 0.78 | 0.84 | 0.94 |

### M3 findings

- **QLoRA turns an unusable zero-shot rewriter into one on par with the teacher.** Zero-shot Llama-3.1-8B answers
  instead of rewriting (28 of 50 rewrites are statements, median 214 characters, some with article numbers that are
  not in the question) and is under no rewrite (E-07 0.62 vs 0.65). After QLoRA one rewrite of 50 is a statement and
  the median length is the teacher's (138 vs 143 characters). Student v2 reaches fuse R@5 0.77 against the teacher's
  0.73 (gains q002, q031, q050, loses q025): within noise, so it is read as on par, not better. At R@10 the teacher
  is still ahead (0.86 vs 0.83; v2 loses q013 and q030).
- **More data and the best-validation epoch matter more than the model.** v1 (966 pairs, last epoch) and v2 (1,347
  pairs, epoch 2) differ only in data and epoch choice: fuse R@5 0.69 → 0.77, full pipeline 0.80 → 0.84. All three v1
  students (Kumru-2B, Qwen3-4B, Llama-3.1-8B) land at pipeline R@5 0.80.
- **In the full pipeline student v2 is one question under the teacher** (E-10 0.84 vs E-06 0.86): it loses q014 and
  gains none. The reranker adds 0.13 to the teacher and 0.07 to v2 at R@5; it cannot add at R@30, where v2's pool
  (0.94) is one question under the teacher's (0.96).
- **E-11: letting the reranker see the rewrite does not help.** Under the rule written before the run
  ([`docs/m3_e11_rule.md`](docs/m3_e11_rule.md), [`results/m3_v1/e11_decision.md`](results/m3_v1/e11_decision.md)):
  teacher Δ R@5 −0.04 (noise), student v2 −0.06 (worse). The concatenated variant is worse with both (−0.06, −0.08).
  For information only, the teacher variant raises R@1 and R@3 by 0.06: the rewrite's legal wording lifts the exact
  chunk to the top, but also pulls in chunks that share the wording and not the answer (it loses q008, q014, q019,
  q048 at R@5). With the student's rewrite there is no such gain.
- **What the student misses is a legal term.** In the questions a student loses, the teacher's rewrite names a term
  that is in the evidence and the student's does not: "gerçek kişiler" (q014, the household exemption; v1 and v2),
  "Veri Sorumluları Sicili" (q013) and "ispat yükü" (q017) for v1. v2 recovers q013 and q017 in the pipeline.
- **Weakest text: the notice communiqué** (6 questions): R@5 0.33 for the question alone, 0.67 with teacher or v2 and
  the reranker. The Law (22 questions) gains most from the reranker (E-05 0.70 → E-06 0.91). E-11 moves recall
  between documents (communiqué 0.67 → 1.00, data security guide 0.82 → 0.55) rather than adding it; at 5-11
  questions per document these are a few questions each.
- **Cost.** Training data: $5.69 of Gemini calls (1,777 calls) for 1,347 pairs. Training v2: 47 min on an L4, 16.0 GB
  peak, 41.9M trainable parameters (0.52% of 8.03B), adapter about 168 MB (derived). Per question, the teacher takes
  6.9 s (p50, API) and costs $0.0032; student v2 takes 2.2 s on an L4. Kumru-2B v1 rewrites in 0.48 s and matches
  Llama v1 in the pipeline (R@5 0.80, pool R@30 0.94).

Details: [`results/m3_v1/error_analysis_m3.md`](results/m3_v1/error_analysis_m3.md) (wins and losses by type,
recall per document, rewrite quality with every flagged rewrite, missing terms) and
[`results/m3_v1/efficiency.md`](results/m3_v1/efficiency.md) (training, data cost, latency, size vs quality).

| | |
|---|---|
| ![Recall@k](figures/m3_v1/recall_at_k.png) | ![Recall@5 by type](figures/m3_v1/recall5_by_type.png) |
| ![Wins and losses](figures/m3_v1/wins_losses_by_type.png) | ![Recall per document](figures/m3_v1/doc_recall.png) |
| ![Rewrite rule breaks](figures/m3_v1/rewrite_flags.png) | ![Rewrite length](figures/m3_v1/rewrite_length.png) |
| ![Validation loss](figures/m3_v1/val_loss.png) | ![Size, latency, quality](figures/m3_v1/size_quality_latency.png) |

### Students compared: size, quality, latency (dev)

All with this repository's retrieval (BM25 Snowball + e5; pipe = with the reranker). Latency is the rewrite step only,
**measured on different hardware, so the rows are not directly comparable**: the teacher over the Gemini API (network
and thinking included), the students with `generate()` on a Colab L4 (bf16, batch 1, model loaded).

| Rewriter | Params | rw R@5 | fuse R@5 | pipe R@5 | pool R@30 | Rewrite p50 / p95 | Hardware |
|---|---|---|---|---|---|---|---|
| none (question alone) | - | - | 0.65 | 0.81 | 0.87 | - | - |
| Gemini teacher | API | 0.74 | 0.73 | 0.86 | 0.96 | 6.92 / 9.86 s | Gemini API |
| Kumru-2B zero-shot | 2.38B | 0.54 | 0.61 | 0.80 | 0.88 | 0.67 / 2.17 s | Colab L4 |
| Qwen3-4B-Instruct-2507 zero-shot | 4.02B | 0.47 | 0.67 | 0.81 | 0.91 | 4.63 / 7.46 s | Colab L4 |
| Llama-3.1-8B-Instruct zero-shot | 8.03B | 0.50 | 0.62 | 0.78 | 0.86 | 3.22 / 7.76 s | Colab L4 |
| Kumru-2B QLoRA v1 | 2.38B | 0.55 | 0.67 | 0.80 | 0.94 | 0.48 / 0.98 s | Colab L4 |
| Qwen3-4B-Instruct-2507 QLoRA v1 | 4.02B | 0.64 | 0.69 | 0.80 | 0.88 | 2.54 / 3.85 s | Colab L4 |
| Llama-3.1-8B-Instruct QLoRA v1 | 8.03B | 0.67 | 0.69 | 0.80 | 0.94 | 2.30 / 3.21 s | Colab L4 |
| Llama-3.1-8B-Instruct QLoRA v2 | 8.03B | 0.69 | 0.77 | 0.84 | 0.94 | 2.23 / 3.68 s | Colab L4 |

Retrieval latency per question on this machine (NVIDIA RTX 3080, other desktop applications open;
[`results/m3_v1/efficiency.md`](results/m3_v1/efficiency.md)), p50 / p95: first stage (BM25 + e5, question +
rewrite, RRF) 0.028 / 0.034 s; reranker over 30 chunks (E-06, E-10) 0.55 / 0.60 s; E-11 (60 pairs) 1.13 / 1.19 s;
E-11b 0.60 / 0.68 s. On a CPU the reranker is much slower; it was not timed there for this run.

### Reproduction of kvkk-rewriter's numbers

`scripts/check_reproduction_m3.py` compares every per-question value kvkk-rewriter (commit `fa20e90`) saved for the
development set: **4,900 of 4,900 identical** ([`results/m3_v1/reproduction.md`](results/m3_v1/reproduction.md)), no
difference to report. The full-pipeline numbers (question alone, teacher, three v1 students, v2) reproduce directly.
kvkk-rewriter scored rewrites without the reranker with kvkk-rag's prefix-5 stemmer; re-run that way as check-only
systems, the teacher and all seven student rewrite files give its numbers exactly (e.g. v2 fuse R@5 0.73, teacher
0.71). M3's own fuse numbers use the Snowball stemmer, as E-05 does, so E-07..E-09 are new numbers (v2 0.77,
teacher 0.73).

## M2 results at a glance

50-question development set, 192-word chunks with 48-word overlap, 153 chunks.
Recall@k = share of evidence facts found verbatim in the top-k chunks. One question is 0.02.

| Exp-ID | Model | Config | Seed | Recall@5 (dev) | Notes |
|---|---|---|---|---|---|
| E-01 | BM25 | k1=1.5, b=0.75; no stemming | 42 | 0.30 | Lexical baseline. Reproduces kvkk-rag. |
| E-02 | BM25 | k1=1.5, b=0.75; Turkish Snowball stemmer | 42 | 0.52 | Reproduces kvkk-rag. |
| E-03 | multilingual-e5-base | cosine; `query:` / `passage:` prefixes | 42 | 0.59 | Reproduces kvkk-rag (R@30 is new). |
| E-04 | BM25 (Snowball) + e5 | RRF k=60, top-50 per list | 42 | 0.65 | Reproduces kvkk-rag. |
| E-05 | E-04 + Gemini teacher rewrite | RRF k=60 over 4 lists (question and rewrite, each BM25 + e5) | 42 | 0.73 | Cached rewrites, no API call. R@30 reproduces kvkk-rag; R@1-10 are new. |

Retrieval is deterministic: the seed is fixed at 42 but has no effect on any number. The full table with notes is
[`results/m2_v1/experiments.md`](results/m2_v1/experiments.md).

| Exp-ID | R@1 | R@3 | R@5 | R@10 | R@30 |
|---|---|---|---|---|---|
| E-01 BM25 | 0.18 | 0.26 | 0.30 | 0.42 | 0.64 |
| E-02 BM25 + Snowball | 0.30 | 0.42 | 0.52 | 0.60 | 0.77 |
| E-03 e5 | 0.31 | 0.49 | 0.59 | 0.73 | 0.85 |
| E-04 hybrid | 0.36 | 0.56 | 0.65 | 0.71 | 0.87 |
| E-05 hybrid + rewrite | 0.47 | 0.65 | 0.73 | 0.86 | 0.96 |

### Findings

- **Stemming matters for BM25.** Snowball raises BM25 Recall@5 from 0.30 to 0.52. Questions share few words with
  their evidence: on average 11% of a question's distinct words appear in the evidence sentence, 19% after
  stemming, and 27 of 50 questions share no word at all with their evidence (15 after stemming).
- **Dense and lexical retrieval fail on different questions.** e5 is ahead on paraphrase questions (Recall@5 0.81
  against 0.57); BM25 with stemming is ahead on scenario questions (0.55 against 0.41).
- **The hybrid improves the top ranks, not the depth.** E-04 is ahead of e5 at R@1 to R@5 (gains 7 questions,
  loses 4 at R@5), but not at R@10 (0.71 against 0.73). The difference at R@5 (0.06, three questions) is at the
  edge of what 50 questions can show.
- **The teacher rewrite helps most at depth.** Against E-04, E-05 gains 5 questions and loses 1 (q050) at R@5,
  gains 9 and loses 1 at R@10 (0.71 to 0.86), and raises R@30 from 0.87 to 0.96. This candidate-pool gain is
  what a small student rewriter has to keep in later milestones.
- **Scenario questions are the hard case.** E-04 misses 10 of 22 scenario questions at R@5 (paraphrase: 4 of 21),
  and the rewrite recovers only 2 of them. One question (q026, *"Biri şirketten ayrılırsa bilgileri ile ne
  yapılmalı?"*) is not in the top 30 of any experiment.

Details: [`results/m2_v1/error_analysis.md`](results/m2_v1/error_analysis.md) (every question E-04 misses, where its
evidence ranks, which experiment finds it, its rewrite) and [`results/m2_v1/eda.md`](results/m2_v1/eda.md).

| | |
|---|---|
| ![Recall@5 by question type](figures/m2_v1/recall5_by_type.png) | ![Question-evidence word overlap](figures/m2_v1/question_evidence_overlap.png) |
| ![Chunk length](figures/m2_v1/chunk_lengths.png) | ![Chunks per document](figures/m2_v1/chunks_per_document.png) |

![Question types](figures/m2_v1/question_types.png)

## Repository structure

```
run_m2.sh                    one command for every M2 result (bash; Git Bash on Windows)
run_m3.sh                    one command for every M3 result
run_final.sh                 recompute and check the final stage from the committed files
requirements.txt             pinned dependencies (local runs)
requirements-colab.txt       M3: extra packages for training on Colab
tlqr/                        library code
  textproc.py                Turkish lowercasing, tokenization, Snowball stemmer
  bm25.py                    Okapi BM25, written from scratch
  chunking.py                fixed-size word chunks, cut per document
  retrieval.py               BM25, e5 dense and RRF hybrid retrieval
  fusion.py                  Reciprocal Rank Fusion
  metrics.py                 verbatim-evidence Recall@k
  experiments.py             E-01..E-05 definitions
  m3.py                      M3: cached rewriters, systems (rw, fuse, pipe, mean, concat), E-06..E-11
  rerank.py                  M3: bge-reranker-v2-m3 step; question / mean / concat scoring
  rewrite_analysis.py        M3: rule-based rewrite checks (answer-like, added numbers, prompt echo)
  data.py, corpus.py, runinfo.py, plots.py, paths.py
scripts/
  run_m2.py                  same as run_m2.sh, in Python
  download_corpus.py         download the five PDFs, check URL + checksum
  extract_corpus.py          clean the PDFs into text
  run_experiments.py         E-01..E-05 on the development set
  check_reproduction.py      compare a run with kvkk-rag's saved numbers
  make_table.py              experiment table
  eda.py                     exploratory analysis and figures
  error_analysis.py          E-04 misses, wins and losses by question type
  compare_runs.py            compare two runs (M2 or M3)
  run_m3.py                  M3: same as run_m3.sh, in Python
  run_experiments_m3.py      M3: E-01..E-11 and every rewriter on the development set, latency
  check_reproduction_m3.py   M3: compare with M2 and with kvkk-rewriter's saved numbers
  make_table_m3.py           M3: experiment table, comparison table, E-11 decision
  error_analysis_m3.py       M3: error and bias analysis, figures
  efficiency_m3.py           M3: training, data cost, latency and cost per question
training/                    M3: QLoRA and student code, records of the Colab runs (training/README.md)
notebooks/m3_students.ipynb  M3: zero-shot rewrites, QLoRA v1 and v2 training, dev rewrites (Colab L4)
docs/m3_e11_rule.md          M3: the E-11 decision rule, committed before the run
data/
  corpus/sources.json        URLs and checksums (the PDFs and text are not stored)
  eval/dev.jsonl             50-question development set
  eval/abstention.jsonl      10 questions the corpus does not answer
  rewrites/gemini_teacher_dev.jsonl   cached Gemini rewrites of the development questions
  rewrites/students/         M3: cached dev rewrites of the zero-shot and QLoRA students
  train/                     M3: training pairs (pairs_v1, pairs_v2) and MANIFEST.json (sha256, source commit)
  prompts/                   M3: question generation and teacher rewrite prompts
reference/                   kvkk-rag's and (M3) kvkk-rewriter's per-question numbers, for the reproduction checks
results/m2_v1/, m3_v1/       results of the M2 and M3 runs
figures/m2_v1/, m3_v1/       figures of the M2 and M3 runs
docs/test_v4_rule.md         final test: the rule, committed before the run
docs/dpo_rule.md, answer_eval_rule.md, final_decisions.md   final stage: rules and decisions
scripts/sample_dpo.py, build_dpo.py, train_dpo_local.py, run_dpo.py   final stage: DPO data, training, evaluation
scripts/final_contexts.py, answer_eval.py, human_*.py, report_final.py   final stage: answers, grading, report
notebooks/dpo.ipynb          the same DPO training for Colab (not the run that is reported)
data/dpo/                    samples, ranks and the 307 DPO pairs
results/final_v1/, figures/final_v1/   final stage: results and figures
results/test_v4/             final test: rewrites, rankings, scores, report
tests/                       unit tests (no model download)
```

## Setup

Python 3.11 or newer (results produced with 3.13). A GPU is not needed for M2: the whole M2 run takes about two
minutes on a CPU once the model is downloaded. **M3 runs the reranker** (`BAAI/bge-reranker-v2-m3`, 568M parameters,
pinned revision, about 2.3 GB): on a GPU the M3 experiments take a few minutes, on a CPU much longer (30 candidate
chunks of up to 512 tokens per question and system); the M3 results were produced on an NVIDIA RTX 3080. To use an
NVIDIA GPU, install the CUDA build of torch after the requirements (see the comment in `requirements.txt`).

```
git clone https://github.com/EmirhanHasirci11/turkish-legal-query-rewriter.git
cd turkish-legal-query-rewriter
python -m venv .venv
.venv\Scripts\activate            # Linux / macOS: source .venv/bin/activate
pip install -r requirements.txt
```

`intfloat/multilingual-e5-base` and `BAAI/bge-reranker-v2-m3` (pinned revisions) are downloaded from Hugging Face on
first use. Student training is not part of the local run; it needs a Colab L4 (`notebooks/m3_students.ipynb`, packages
in `requirements-colab.txt`, a Hugging Face token with Llama-3.1 access).

## Running

Everything in M2 (corpus download and cleaning, unit tests, the five experiments, the reproduction check, the
experiment table, the EDA and the error analysis) runs with one command:

```
./run_m2.sh                       # Linux, macOS, Git Bash on Windows
python scripts/run_m2.py          # any platform, same steps
```

Each run writes a new versioned directory, `results/m2_<tag>/` and `figures/m2_<tag>/`, and never overwrites an
existing one (default tag: the next free `vN`). A new run is compared with the committed `m2_v1` at the end; on
CPU and GPU it gives identical Recall@k for every question.

Everything in M3 (corpus, unit tests, a sha256 check of every M3 data file, E-01..E-11 and every cached rewriter, the
reproduction check against M2 and kvkk-rewriter, the experiment table and the E-11 decision, the error and bias
analysis with the figures, and the efficiency tables) runs with one command:

```
./run_m3.sh                       # tag = next free vN, device = cuda if available
./run_m3.sh v2 cuda cuda cpu      # tag v2, run on the GPU, time the reranker on the GPU and the CPU
python scripts/run_m3.py --tag v2 --device cuda --latency-devices cuda cpu    # any platform, same steps
```

No step calls an LLM: every rewrite is cached in `data/rewrites/`. The reranker is fast on a GPU and slow on a CPU;
`--device cpu` works but takes much longer, and it has not been checked against the GPU run for M3 (the reranker's
float scores may differ slightly between devices and swap a near tie; M2 recall is identical on both). Timing the reranker on the CPU
(`--latency-devices ... cpu`) adds a long step that keeps all CPU cores busy. Student rewrites from a new Colab run
of the notebook are scored with `python scripts/run_experiments_m3.py --rewrites-dir <dir> --tag <new tag>`.

The final test was run with the steps below. The run refuses to start if scores exist; `report_test_v4.py` rebuilds the
tables from the saved per-question values. The student needs the GGUF model and llama.cpp from kvkk-rewriter (not in
git); `teacher_rewrites.py` and, in the final stage, `answer_eval.py` are the only scripts that call an LLM (paid) and read an API key.

```
python scripts/teacher_rewrites.py data/eval/test_v4.jsonl results/test_v4/rewrites_teacher.jsonl --env <.env> --max-usd 0.15
python scripts/gguf_rewrites.py data/eval/test_v4.jsonl results/test_v4/rewrites_student_v2_q6k.jsonl
python scripts/run_test_v4.py
python scripts/report_test_v4.py
```

The final stage is rebuilt from the committed files with `./run_final.sh`: it recomputes every DPO score from the saved rewrites,
compares it with the saved one, and writes the tables and figures. It trains nothing and calls no LLM. The files were made with:

```
python scripts/sample_dpo.py                                  # 10,272 rewrites, about 50 min on an RTX 3080
python scripts/build_dpo.py                                   # pairs; needs kvkk-rewriter next to this repository
python scripts/train_dpo_local.py <v2 adapter directory>      # about 60 min; or notebooks/dpo.ipynb on Colab
python scripts/run_dpo.py import && python scripts/run_dpo.py dev && python scripts/run_dpo.py test
python scripts/final_contexts.py
python scripts/answer_eval.py answers --env <.env> && python scripts/answer_eval.py judge --env <.env>    # paid, limit $2
python scripts/answer_eval.py human && python scripts/human_check_page.py
python scripts/human_agreement.py && python scripts/human_agreement.py human_check_2
python scripts/report_final.py
```

The M2 steps can also be run one by one:

```
python scripts/download_corpus.py
python scripts/extract_corpus.py
python -m pytest
python scripts/run_experiments.py --tag v2       # optional: --device cpu|cuda
python scripts/check_reproduction.py --tag v2
python scripts/make_table.py --tag v2
python scripts/eda.py --tag v2
python scripts/error_analysis.py --tag v2
```

None of these steps calls an LLM or reads an API key: E-05 reads cached rewrites.

## Corpus

Five official Turkish texts, 21,741 words from 150 PDF pages. The PDFs are not stored in this repository:
`scripts/download_corpus.py` fetches them from the official sites and checks them against
`data/corpus/sources.json`.

| Document | Kind | Source |
|---|---|---|
| 6698 sayılı Kişisel Verilerin Korunması Kanunu (Law No. 6698, consolidated) | law | mevzuat.gov.tr |
| Kişisel Verilerin Silinmesi, Yok Edilmesi veya Anonim Hale Getirilmesi Hakkında Yönetmelik | regulation | mevzuat.gov.tr |
| Aydınlatma Yükümlülüğünün Yerine Getirilmesinde Uyulacak Usul ve Esaslar Hakkında Tebliğ | communiqué | mevzuat.gov.tr |
| Kişisel Veri Güvenliği Rehberi (Teknik ve İdari Tedbirler) | guide | kvkk.gov.tr |
| Özel Nitelikli Kişisel Verilerin İşlenmesine İlişkin Rehber | guide | kvkk.gov.tr |

**Checksums.** Three PDFs are checked by their SHA-256. The regulation and the communiqué are generated by
mevzuat.gov.tr on every request and embed the download time, so their bytes change between downloads; they are
checked by the SHA-256 of their PDF text instead. The cleaned text of every document is checked as well. If an
official text changes, the scripts continue with the new version and report the difference.

**Cleaning** (`scripts/extract_corpus.py`): text is read with PyMuPDF block by block; page numbers, running
headers and footnotes are removed by font size; hyphenated words and paragraphs split across pages are joined;
covers, tables of contents, summary tables and amendment tables are cut; legal texts get one article per line
and one clause or item per line; ligatures become plain letters.

**Chunking**: 192-word chunks with 48-word overlap, cut per document (153 chunks). At most 412 e5 tokens, so no
chunk is truncated by the dense model's 512-token limit.

## Evaluation data

See [`data/README.md`](data/README.md).

- **Development set** (`data/eval/dev.jsonl`): 50 hand-written questions in everyday Turkish, each with the
  verbatim evidence sentence(s) that answer it, the source article and a type: paraphrase (21), scenario (22),
  direct (4), multi-fact (3). All M2 experiments use only this set.
- **Abstention set** (`data/eval/abstention.jsonl`): 10 questions the corpus does not answer. They have no
  evidence, so they are not part of the retrieval experiments; in M2 they appear only in the EDA.
- **Final test set** (`data/eval/test_v4.jsonl`): 30 questions (q091-q120), produced for the final test and not used in
  M2 or M3.
- **Earlier test set** (`data/eval/test_v3.jsonl`): 20 questions (q071-q090), run on 2026-10-20.

**Metric.** Recall@k is the share of a question's evidence facts that appear verbatim (whitespace-normalized) in at
least one of the top-k chunks; a multi-fact question can score a fraction. It checks that the labeled sentence is
retrieved, not whether another passage would also answer the question.

## Reproducibility

- Pinned package versions (`requirements.txt`), pinned e5 model revision, corpus checked by checksum.
- Every run records its configuration, seed, package versions, device, git commit and data checksums in
  `results/m2_<tag>/run_manifest.json`.
- Retrieval is deterministic. Two runs give identical results, tables and figures. CPU and GPU give identical
  Recall@k; the only ranking difference is a near tie (q002 in E-05, ranks 16 and 17 swap).
- **The numbers of the earlier project reproduce exactly.** These baselines were first built in
  [kvkk-rag](https://github.com/EmirhanHasirci11/kvkk-rag). `scripts/check_reproduction.py` compares every
  per-question value kvkk-rag saved for the same systems (`reference/`), and also re-runs kvkk-rag's main hybrid
  and rewrite systems, which used a 5-letter prefix stemmer, as check-only systems. All 1,500 values are identical
  ([`results/m2_v1/reproduction.md`](results/m2_v1/reproduction.md)). kvkk-rag never saved E-03 R@30 or E-05
  R@1-10 (Snowball variant); those are new numbers.
- **M3.** Every M3 data file (training pairs, prompts, cached rewrites, training records) is listed with its sha256
  and source commit in `data/train/MANIFEST.json` and checked before the experiments run; the pairs and rewrite
  files are the same git blobs as in kvkk-rewriter. The reranker revision is pinned and its pools are scored in
  retrieval order in batches of 8, as kvkk-rag did. The M3 run reproduces E-01..E-05 of `m2_v1` (1,250 values) and
  all 4,900 development-set values saved by kvkk-rewriter, identically. `results/m3_v1/run_manifest.json` records the
  git commit (clean tree), environment, reranker settings and the sha256 of every data file.
- **Training is reproducible from the notebook, not bit-exact.** `notebooks/m3_students.ipynb` repeats every student
  run with the same code, data, seed and configuration on a Colab L4 and counts how many rewrites match the committed
  ones; GPU kernels are not bit-exact across runs, so a rerun can differ in a few words. The committed rewrites are
  what every M3 number is computed from.
- **Latency is not a controlled benchmark.** The students' rewrite latency was measured on Colab L4s, the teacher's
  over the API, the retrieval and reranker on this machine's GPU while other desktop applications were running; the
  reranker was timed on the GPU only. The hardware is named in every latency table.

## Limitations

- Final test: 30 questions, one question is 0.033, so only large differences could show. Student v2's training data was
  built before the set existed; the set was checked against it afterwards ([`data/README.md`](data/README.md)).
- DPO: one run, one seed, 307 pairs. The preference signal is the rank of one source chunk, so a good rewrite that finds another
  valid passage counts as bad. Another setting or more pairs could give another result.
- Answers: the grader is the model that wrote the answers. The human check is one person and 40 answers, too few to compare the
  systems, and the person was stricter in one sheet and more lenient in the other.
- 50 development questions: one question is 0.02, and the direct (4) and multi-fact (3) types are too small to read on their
  own. Differences under about 0.06 are not claimed.
- One person wrote all development questions; they were also used to build the earlier system, so they are a development set,
  not a held-out test.
- Verbatim-evidence recall does not credit other passages that answer the question.
- M3: the students and the E-11 rule are judged on the same 50 development questions the earlier project already
  used; no held-out number is reported in this milestone. Student v2's epoch was picked on the validation split, not
  on dev, but v2 itself was built after v1's dev results were known.
- M3: the rewrite-quality flags are rule-based heuristics (Turkish predicate endings, numbers, article references);
  every flagged rewrite is listed for checking by hand. The missing-term analysis matches words by their first five
  letters and shows candidates, not causes.
- M3: adapter sizes are derived from parameter counts; Colab prices are list prices, not invoices.

## License

Code: MIT ([`LICENSE`](LICENSE)). The corpus texts are official publications of the Turkish state and the
Personal Data Protection Authority; they are downloaded from the source and not redistributed here.
