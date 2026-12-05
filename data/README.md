# Data

| Path | Contents | In git |
|---|---|---|
| `corpus/sources.json` | URL, checksums and titles of the five official texts | yes |
| `corpus/raw/` | downloaded PDFs (`scripts/download_corpus.py`) | no |
| `corpus/text/` | cleaned text (`scripts/extract_corpus.py`) | no |
| `eval/dev.jsonl` | 50-question development set | yes |
| `eval/abstention.jsonl` | 10 questions whose answer is not in the corpus | yes |
| `rewrites/gemini_teacher_dev.jsonl` | cached Gemini rewrites of the 50 development questions | yes |
| `train/pairs_v1.jsonl`, `train/pairs_v2.jsonl` | M3: (question, teacher rewrite) training pairs with a `split` field ([`train/README.md`](train/README.md)) | yes |
| `train/MANIFEST.json` | M3: SHA-256, size and source commit of every copied M3 data file | yes |
| `prompts/` | M3: question generation and teacher rewrite prompts | yes |

Held-out test sets are not part of this repository and are not used before the final milestone.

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

One rewrite per development question, produced earlier by `gemini-3.8-flash` (default thinking, temperature 0) with the prompt below, and cached. The M2 experiments read this file; nothing in this repository calls an LLM or reads an API key. Fields: `id`, `question`, `rewrite`, and the logged `input_tokens`, `output_tokens` and `cost_usd` of the original call (total $0.159 for 50 questions).

The rewrite prompt (system instruction, Turkish) asks the model to rewrite the question in the legal wording of Law 6698 and its regulation, communiqué and guides, for use as a search query, with five rules: do not answer, only rewrite; add no number, period, amount, article number or fact not in the question; map everyday words to their legal terms (e.g. "müşteri" / "kullanıcı" -> "ilgili kişi", "şirket" -> "veri sorumlusu", "bilgi" -> "kişisel veri"); keep the meaning, neither narrower nor broader; at most two sentences, return only the rewritten query. The prompt contains no example taken from the development set.

## Provenance

The question sets and the rewrite cache are copied unchanged from the author's earlier project [kvkk-rag](https://github.com/EmirhanHasirci11/kvkk-rag) (commit `f03c563`): `eval/golden.jsonl` -> `eval/dev.jsonl`, `eval/abstention.jsonl`, `results/rewrites_v1.jsonl` -> `rewrites/gemini_teacher_dev.jsonl`.

| File | SHA-256 |
|---|---|
| `eval/dev.jsonl` | `43cab61ce1627950d59f02ca883f834f7a7156e272a32240320bf9e88fff73b5` |
| `eval/abstention.jsonl` | `3a552413f725c701fb1b09669672160ba64dc915c6a3426b188c8e73712a18a9` |
| `rewrites/gemini_teacher_dev.jsonl` | `6d3a2469c096390541997a7496ae54442c29af7843d5f6c777bfeea5cbf10993` |

The rewrite cache had Windows (CRLF) line endings in kvkk-rag; it is stored here with LF, otherwise byte for byte the same.
