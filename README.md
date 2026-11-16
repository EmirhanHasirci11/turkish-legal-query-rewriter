# turkish-legal-query-rewriter

Retrieval over Turkish data protection law (KVKK), and query rewriting to close the gap between how people ask
and how the law is written. A user asks *"Sitemiz hacklendi, kime haber vermeliyiz?"*; the answer is in a sentence
about *"kanuni olmayan yollarla elde edilmesi"* and *"Kurula bildirir"*, without a single word in common.

This is a BIL539 term project. The repository grows milestone by milestone; **this version holds Milestone 2
(M2)**: the corpus, the evaluation data, and the retrieval baselines that later milestones are measured against,
including retrieval with rewrites from a large teacher model (Gemini).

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
requirements.txt             pinned dependencies
tlqr/                        library code
  textproc.py                Turkish lowercasing, tokenization, Snowball stemmer
  bm25.py                    Okapi BM25, written from scratch
  chunking.py                fixed-size word chunks, cut per document
  retrieval.py               BM25, e5 dense and RRF hybrid retrieval
  fusion.py                  Reciprocal Rank Fusion
  metrics.py                 verbatim-evidence Recall@k
  experiments.py             E-01..E-05 definitions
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
  compare_runs.py            compare two runs
data/
  corpus/sources.json        URLs and checksums (the PDFs and text are not stored)
  eval/dev.jsonl             50-question development set
  eval/abstention.jsonl      10 questions the corpus does not answer
  rewrites/gemini_teacher_dev.jsonl   cached Gemini rewrites of the development questions
reference/                   kvkk-rag's per-question numbers, for the reproduction check
results/m2_v1/               results of the M2 run
figures/m2_v1/               figures of the M2 run
tests/                       unit tests (no model download)
```

## Setup

Python 3.11 or newer (results produced with 3.13). A GPU is not needed: the whole M2 run takes about two minutes
on a CPU once the model is downloaded.

```
git clone https://github.com/EmirhanHasirci11/turkish-legal-query-rewriter.git
cd turkish-legal-query-rewriter
python -m venv .venv
.venv\Scripts\activate            # Linux / macOS: source .venv/bin/activate
pip install -r requirements.txt
```

`intfloat/multilingual-e5-base` (pinned revision) is downloaded from Hugging Face on first use.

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

Steps can also be run one by one:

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

No step calls an LLM or reads an API key: E-05 reads cached rewrites.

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
- **Test sets** are not in this repository and are not used until the final milestone.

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

## Limitations

- 50 questions: one question is 0.02, and the direct (4) and multi-fact (3) types are too small to read on their
  own. Differences under about 0.06 are not claimed.
- One person wrote all questions; they were also used to build the earlier system, so they are a development set,
  not a held-out test.
- Verbatim-evidence recall does not credit other passages that answer the question.

## License

Code: MIT ([`LICENSE`](LICENSE)). The corpus texts are official publications of the Turkish state and the
Personal Data Protection Authority; they are downloaded from the source and not redistributed here.
