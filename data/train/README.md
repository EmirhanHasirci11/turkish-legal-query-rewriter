# Training data (M3)

(question, teacher rewrite) pairs for the QLoRA students. Built in the author's earlier project
[kvkk-rewriter](https://github.com/EmirhanHasirci11/kvkk-rewriter) (commit `fa20e90`) and copied here **byte for
byte** (same git blob, LF line endings); [`MANIFEST.json`](MANIFEST.json) records the SHA-256, size, line and
split counts of every file, and `scripts/run_m3.py` checks them before any experiment. No LLM is called in this
repository.

| File | Pairs | train | val | Used by | SHA-256 |
|---|---|---|---|---|---|
| `pairs_v1.jsonl` | 1,018 | 966 | 52 | student v1 (E-08), Kumru-2B / Qwen3-4B QLoRA | `401c76f733403c23ddfd29f0b1735ed75b85a5382c13ef97007195776b9cb7d6` |
| `pairs_v2.jsonl` | 1,347 | 1,284 | 63 | student v2 (E-09, E-10, E-11) | `b740864c2fabeb58be418131984ad4b9593cb18127c6d70b45d36dde819c4bd1` |

Fields: `qid`, `chunk_id` (source chunk), `source` (`corpus` = a retrieval-corpus chunk, `gen` = a generation-only
KVKK guide), `doc`, `question`, `rewrite` (the teacher's), `split` (`train` / `val`). The split is by chunk, so no
chunk has pairs in both; 5% of the chunks (seed 2026) are validation. v2 keeps every v1 chunk's split. The
validation pairs are used only for the validation loss (and, in v2, to pick the epoch); the development set is
never used for training or for any choice made during training.

## How the pairs were made

1. **Source chunks.** Two sources, both cut into 192-word chunks with 48-word overlap: the 153 chunks of the
   retrieval corpus, and 34 official KVKK guides (kvkk.gov.tr) that are **not** in the retrieval corpus and are used
   only for generation. Chunks are excluded before any question is generated (rules below).
2. **Questions.** `gemini-3.8-flash`, temperature 1.0, thinking level LOW, JSON output, up to 5 questions per
   chunk. Prompt: [`../prompts/question_generation_system_v2.txt`](../prompts/question_generation_system_v2.txt)
   (system) and [`../prompts/question_generation_user_template_v2.txt`](../prompts/question_generation_user_template_v2.txt)
   (user; `{chunk_text}`, `{k}`). It asks for questions real people would type (employees, patients, HR staff,
   shop owners, ...), in everyday words instead of the passage's legal terms, without article numbers or document
   names, mixing short questions, 1-3-sentence scenarios and at least one sloppy one (lower case, no punctuation,
   ASCII instead of Turkish letters). Five pairs (chunk `g01-091`) come from the 10-question pilot, which used the
   earlier prompt [`../prompts/question_generation_system_v1_pilot.txt`](../prompts/question_generation_system_v1_pilot.txt).
3. **Teacher rewrites.** The same teacher as `data/rewrites/gemini_teacher_dev.jsonl`: `gemini-3.8-flash`,
   temperature 0, default thinking, prompt [`../prompts/teacher_rewrite_system.txt`](../prompts/teacher_rewrite_system.txt)
   (kvkk-rag's rewrite prompt, unchanged), output whitespace-normalized.
4. **Pairs.** Kept when the question passed the leakage filter, its chunk is usable under the current chunk split,
   it has a non-empty rewrite and it is not a duplicate (case and whitespace ignored) of an earlier question.

## Chunk exclusion (fixed before any question was generated)

Evaluation sets checked: the development set and the earlier project's held-out sets (for v2 also a newer
held-out set). Their contents are not in this repository.

- **Corpus chunk** dropped when it (1) shares an 8-word sequence with any evidence sentence of an evaluation set,
  or (2) covers an article / section that an evaluation question is sourced from (`Madde 8-9` counts as both), or
  (3) covers only administrative articles of the Law (Kurum / Kurul organisation, staff, budget, amendments,
  transition, entry into force; added after the pilot).
- **Guide chunk** dropped when it (1) shares an 8-word sequence with evaluation evidence, or (2) its
  multilingual-e5-base cosine to any evaluation evidence sentence is >= 0.8846 (*topic rule*; the threshold is the
  median score of the corpus chunks dropped by the section rule, so it stands in for the section rule where a
  guide has no article labels), or (3) has fewer than 60 words, or (4) is the first chunk of its document (cover,
  abbreviations), or (5) is mostly references (3 or more URLs / "Erişim Adresi"), or (6) belongs to one of four
  background documents chosen by title (constitutional right, international regulations, need for the law,
  Kurul structure).

| Split | Corpus chunks usable | Guide chunks usable | Total usable |
|---|---|---|---|
| v1 (pilot) | 32 of 153 | 1,063 of 1,769 | 1,095 |
| v2 (used for `pairs_v1`) | 17 of 153 (evidence 81, section 40, admin 15) | 1,044 | 1,061 |
| v3 (used for `pairs_v2`) | 15 of 153 | 982 | 997 |

## Leakage filter (every generated question)

A question is flagged and never rewritten or trained on when, against any evaluation question (development set,
held-out sets, abstention sets; 85 questions, for v2 also the newer held-out set), its word 3-gram Jaccard is
>= 0.30 or its multilingual-e5-base cosine (`query:` prefix) is >= 0.92. Calibration: between distinct evaluation
questions the nearest-neighbour cosine is 0.88 at the median, 0.91 at p90 and 0.93 at most, and the 3-gram
Jaccard is at most 0.11, so 0.92 flags questions as close as the closest distinct evaluation pairs.

| | pairs_v1 | pairs_v2 |
|---|---|---|
| dropped by the leakage filter | 3 | 10 (+ 6 v1 questions flagged against the newer held-out set) |
| dropped because their chunk left the split | 5 (pilot chunk) | 100 |
| source: corpus / guides | 75 / 943 | 66 / 1,281 |
| chunks / documents | 220 / 32 | 298 / 31 |
| mean words: question / rewrite | 15.6 / 23.8 | 15.7 / 24.0 |
| share of sloppy questions | 22.4% | 22.8% |

Not copied here on purpose: the raw question and rewrite files (they contain the flagged questions, which are
near-paraphrases of evaluation questions), the chunk split files, and anything derived from a held-out set.

## Cost of the data

All LLM calls were made in kvkk-rewriter and are logged per call (`training/records/llm_usage.csv`).

| Part | Calls | USD |
|---|---|---|
| v1: pilot, prompt check, questions and teacher rewrites | 1,247 | 3.995 |
| v2 increment: questions (100 chunks) and teacher rewrites (430) | 530 | 1.696 |
| **training data total** | 1,777 | **5.691** |

The same log also holds 20 teacher calls ($0.071) for a held-out set of the earlier project; they are not part of
the training data and are left out of the total.
