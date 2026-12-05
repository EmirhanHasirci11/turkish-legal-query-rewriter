# M3 compute and efficiency (run m3_v1)

## Training (Colab NVIDIA L4)

Adapter MB is **derived** (trainable parameters x 4 bytes, fp32 LoRA weights), not a measured file size. Total parameters: counted from each model's config on the meta device. Training cost: training minutes at USD 0.14 per L4 hour (1.4 CU/h x USD 0.10/CU, list price, an assumption). Billed Colab sessions, as reported: v1 (three models, training and dev rewrites) 4 CU = USD 0.40; v2 1.54 CU = USD 0.15, a session that also did work outside M3 (held-out rewrites of the earlier project and a GGUF export), so it is an upper bound.

| run | GPU | pairs (train / val) | epochs / steps | adapter used | train min | peak VRAM GB | trainable params | total params (base) | trainable % | adapter MB (derived) | train cost USD (L4 time) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Kumru-2B v1 | NVIDIA L4 | 966 / 52 | 3 / 183 | epoch 3 (last) | 8.0 | 4.68 | 16,957,440 | 2,375,138,304 | 0.71 | 68 | 0.019 |
| Qwen3-4B-Instruct-2507 v1 | NVIDIA L4 | 966 / 52 | 3 / 183 | epoch 3 (last) | 30.7 | 12.62 | 33,030,144 | 4,022,468,096 | 0.82 | 132 | 0.072 |
| Llama-3.1-8B-Instruct v1 | NVIDIA L4 | 966 / 52 | 3 / 183 | epoch 3 (last) | 35.9 | 16.01 | 41,943,040 | 8,030,261,248 | 0.52 | 168 | 0.084 |
| Llama-3.1-8B-Instruct v2 | NVIDIA L4 | 1284 / 63 | 3 / 243 | epoch 2 (best val) | 47.3 | 16.01 | 41,943,040 | 8,030,261,248 | 0.52 | 168 | 0.110 |

## Training data generation (gemini-3.8-flash)

From the per-call log. Total for the training data: **USD 5.691** (0.0042 per pair of pairs_v2). The 20 held-out teacher calls of the earlier project (USD 0.071) are left out.

| part | step | calls | input tokens | output tokens | USD |
|---|---|---|---|---|---|
| pairs_v1 (pilot, questions, teacher rewrites) | gen_questions | 224 | 210124 | 38952 | 0.304 |
| pairs_v1 (pilot, questions, teacher rewrites) | teacher_rewrite | 1023 | 247461 | 934865 | 3.691 |
| pairs_v2 increment (questions, teacher rewrites) | gen_questions | 100 | 94093 | 16858 | 0.134 |
| pairs_v2 increment (questions, teacher rewrites) | teacher_rewrite | 430 | 104239 | 395611 | 1.562 |

## Latency and cost per question

**The rows are measured on different hardware and are not directly comparable**: the teacher over the Gemini API from a home connection (network and thinking time included), the students on a Colab L4 (generate() only, model already loaded), the retrieval and reranker on this machine's GPU and CPU. Student cost per question assumes a fully used L4 hour; an L4 is billed per started hour (USD 0.14), so a small batch costs a whole hour (kvkk-rewriter: a student is cheaper than the teacher only above about 44 questions per started hour).

| system | stage | hardware | measured on | p50 s | p95 s | USD per question |
|---|---|---|---|---|---|---|
| Gemini teacher rewrite | rewrite | Gemini API (gemini-3.8-flash), home connection | 1453 training-data teacher calls | 6.92 | 9.86 | 0.00317 (per call, logged) |
| Llama-3.1-8B zero-shot | rewrite | Colab NVIDIA L4, bf16, batch 1 | 50 dev questions | 3.22 | 7.76 | 0.00015 (L4 time at full use) |
| Llama-3.1-8B QLoRA v1 | rewrite | Colab NVIDIA L4, bf16, batch 1 | 50 dev questions | 2.3 | 3.21 | 0.00009 (L4 time at full use) |
| Llama-3.1-8B QLoRA v2 | rewrite | Colab NVIDIA L4, bf16, batch 1 | 50 dev questions | 2.23 | 3.68 | 0.00009 (L4 time at full use) |
| Qwen3-4B zero-shot | rewrite | Colab NVIDIA L4, bf16, batch 1 | 50 dev questions | 4.63 | 7.46 | 0.00019 (L4 time at full use) |
| Qwen3-4B QLoRA v1 | rewrite | Colab NVIDIA L4, bf16, batch 1 | 50 dev questions | 2.54 | 3.85 | 0.00010 (L4 time at full use) |
| Kumru-2B zero-shot | rewrite | Colab NVIDIA L4, bf16, batch 1 | 50 dev questions | 0.67 | 2.17 | 0.00003 (L4 time at full use) |
| Kumru-2B QLoRA v1 | rewrite | Colab NVIDIA L4, bf16, batch 1 | 50 dev questions | 0.48 | 0.98 | 0.00002 (L4 time at full use) |
| reranker: question (30 pairs) - E-06 / E-10 | retrieval | local NVIDIA GeForce RTX 3080 | 50 dev questions | 0.548 | 0.604 | own hardware (not priced) |
| reranker: question and rewrite (60 pairs) - E-11 | retrieval | local NVIDIA GeForce RTX 3080 | 50 dev questions | 1.129 | 1.193 | own hardware (not priced) |
| reranker: question + rewrite (30 pairs) - E-11b | retrieval | local NVIDIA GeForce RTX 3080 | 50 dev questions | 0.597 | 0.677 | own hardware (not priced) |
| first stage: BM25 + e5, question + rewrite, RRF | retrieval | local NVIDIA GeForce RTX 3080 | 50 dev questions | 0.028 | 0.034 | own hardware (not priced) |

## Model size vs quality vs latency (dev)

Quality from this repository's pipeline (BM25 Snowball + e5; pipe = with the reranker). Latency of the rewrite step only, on the hardware named.

| rewriter | kind | params (B) | rw R@5 | fuse R@5 | pipe R@5 | pool R@30 | rewrite p50 / p95 s | latency hardware |
|---|---|---|---|---|---|---|---|---|
| Gemini teacher | teacher | API (undisclosed) | 0.74 | 0.73 | 0.86 | 0.96 | 6.92 / 9.86 | Gemini API |
| Llama-3.1-8B zero-shot | zero-shot | 8.03 | 0.50 | 0.62 | 0.78 | 0.86 | 3.22 / 7.76 | Colab L4 |
| Qwen3-4B zero-shot | zero-shot | 4.02 | 0.47 | 0.67 | 0.81 | 0.91 | 4.63 / 7.46 | Colab L4 |
| Kumru-2B zero-shot | zero-shot | 2.38 | 0.54 | 0.61 | 0.80 | 0.88 | 0.67 / 2.17 | Colab L4 |
| Llama-3.1-8B QLoRA v1 | qlora | 8.03 | 0.67 | 0.69 | 0.80 | 0.94 | 2.3 / 3.21 | Colab L4 |
| Qwen3-4B QLoRA v1 | qlora | 4.02 | 0.64 | 0.69 | 0.80 | 0.88 | 2.54 / 3.85 | Colab L4 |
| Kumru-2B QLoRA v1 | qlora | 2.38 | 0.55 | 0.67 | 0.80 | 0.94 | 0.48 / 0.98 | Colab L4 |
| Llama-3.1-8B QLoRA v2 | qlora | 8.03 | 0.69 | 0.77 | 0.84 | 0.94 | 2.23 / 3.68 | Colab L4 |
