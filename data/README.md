# Data

| Path | Contents | In git |
|---|---|---|
| `corpus/sources.json` | URL, checksums and titles of the five official texts | yes |
| `corpus/raw/` | downloaded PDFs (`scripts/download_corpus.py`) | no |
| `corpus/text/` | cleaned text (`scripts/extract_corpus.py`) | no |
| `eval/dev.jsonl` | 50-question development set | yes |
| `eval/abstention.jsonl` | 10 questions whose answer is not in the corpus | yes |
| `eval/test_v4.jsonl` | 30-question final test set | yes |
| `eval/test_v3.jsonl` | 20-question earlier test set, run on 2026-10-20 | yes |
| `rewrites/gemini_teacher_dev.jsonl` | cached Gemini rewrites of the 50 development questions | yes |
| `train/pairs_v1.jsonl`, `train/pairs_v2.jsonl` | M3: (question, teacher rewrite) training pairs with a `split` field ([`train/README.md`](train/README.md)) | yes |
| `train/MANIFEST.json` | M3: SHA-256, size and source commit of every copied M3 data file | yes |
| `dpo/` | final stage: sampled rewrites, source chunk ranks and DPO pairs; `pool.jsonl` (chunk texts) is rebuilt by `scripts/build_dpo.py --pool-only` and not in git | yes |
| `rewrites/dpo_v1/` | final stage: rewrites of DPO and of student v2 made in the same run | yes |
| `prompts/` | M3: question generation and teacher rewrite prompts | yes |

The final test set is not used in M2 or M3.

## Final test set (`eval/test_v4.jsonl`)

30 questions (q091-q120), produced for the final test, in the format of the development set: `senaryo` = scenario (22), `paraphrase` (8). Each has one evidence fact; a nested list gives acceptable alternatives for it.

Checked on 2026-12-22, before any retrieval or rewrite run on these questions:

| Check | Result | Limit |
|---|---|---|
| Evidence (every alternative) verbatim in a 192/48 chunk | 30 of 30 | all |
| Highest word 3-gram Jaccard to a training question (`train/pairs_v2.jsonl`) | 0.056 | < 0.30 |
| Highest e5 cosine to a training question | 0.9167 | < 0.92 |
| Evidence sharing an 8-word sequence with a training chunk | 0 | 0 |
| Highest e5 cosine of evidence to a training chunk | 0.8828 | < 0.8846 |

14 draft questions too close to the training data were replaced during these checks (q091, q094-q096, q098, q099, q101, q103, q104, q107, q109, q110, q114, q116). Student v2's training data was built before this set existed, so its chunks were not excluded from training the way the earlier evaluation sets' were; the checks above are what covers this.

## Earlier test set (`eval/test_v3.jsonl`)

20 questions (q071-q090), copied unchanged from [kvkk-rewriter](https://github.com/EmirhanHasirci11/kvkk-rewriter) (commit `fa20e90`). The full pipeline was run on it once, on 2026-10-20; the final test reports those saved results and adds only the four baselines that were missing.

## Development set (`eval/dev.jsonl`)

50 hand-written Turkish questions about the corpus. Each has:

- `question`: the question in everyday Turkish
- `evidence`: the sentence(s) in the corpus that answer it, copied verbatim. A string is one fact; a list is several facts that must all be retrieved; a nested list gives acceptable alternatives for one fact.
- `source`: document and article / section of the evidence
- `type`: `paraphrase` (21), `senaryo` = scenario (22), `dogrudan` = direct (4), `coklu` = multi-fact (3)

Tables and figures show the types in English (scenario, direct, multi-fact); the file keeps the original labels.

## Abstention set (`eval/abstention.jsonl`)

10 questions on data protection topics that the five texts do not answer (cookie banners, a registration threshold, a breach-notification deadline in hours, ...). Fields: `question`, `type` (`abstention`), `expected` (expected behaviour of an answering system) and `not_in_corpus` (where the answer actually is). They have no evidence, so they are not used in the retrieval experiments; in M2 they appear only in the exploratory analysis.

## Gemini teacher rewrites (`rewrites/gemini_teacher_dev.jsonl`)

One rewrite per development question, produced earlier by `gemini-3.8-flash` (default thinking, temperature 0) with the prompt below, and cached. The M2 experiments read this file; no M2 or M3 step calls an LLM or reads an API key (only the final test's `scripts/teacher_rewrites.py` and the final stage's `scripts/answer_eval.py` do). Fields: `id`, `question`, `rewrite`, and the logged `input_tokens`, `output_tokens` and `cost_usd` of the original call (total $0.159 for 50 questions).

The rewrite prompt (system instruction, Turkish) asks the model to rewrite the question in the legal wording of Law 6698 and its regulation, communiqué and guides, for use as a search query, with five rules: do not answer, only rewrite; add no number, period, amount, article number or fact not in the question; map everyday words to their legal terms (e.g. "müşteri" / "kullanıcı" -> "ilgili kişi", "şirket" -> "veri sorumlusu", "bilgi" -> "kişisel veri"); keep the meaning, neither narrower nor broader; at most two sentences, return only the rewritten query. The prompt contains no example taken from the development set.

## Provenance

The development and abstention sets and the rewrite cache are copied unchanged from the author's earlier project [kvkk-rag](https://github.com/EmirhanHasirci11/kvkk-rag) (commit `f03c563`): `eval/golden.jsonl` -> `eval/dev.jsonl`, `eval/abstention.jsonl`, `results/rewrites_v1.jsonl` -> `rewrites/gemini_teacher_dev.jsonl`.

| File | SHA-256 |
|---|---|
| `eval/dev.jsonl` | `43cab61ce1627950d59f02ca883f834f7a7156e272a32240320bf9e88fff73b5` |
| `eval/test_v4.jsonl` | `52e21394310ef2c95c39a748e79c29a591948fa91304629d866756f225285b14` |
| `eval/test_v3.jsonl` | `cc24b16babb581eca6fd7339c9816301f8b4b9112906738762a8b6746ea699f1` |
| `eval/abstention.jsonl` | `3a552413f725c701fb1b09669672160ba64dc915c6a3426b188c8e73712a18a9` |
| `rewrites/gemini_teacher_dev.jsonl` | `6d3a2469c096390541997a7496ae54442c29af7843d5f6c777bfeea5cbf10993` |

The rewrite cache had Windows (CRLF) line endings in kvkk-rag; it is stored here with LF, otherwise byte for byte the same.
