# Student training (M3)

The students were trained on a Colab L4 in kvkk-rewriter; this directory holds the code, the records of those runs,
and the notebook that repeats them (`notebooks/m3_students.ipynb`). The local M3 run does not train anything: it
scores the cached dev rewrites in `data/rewrites/students/`.

| File | Contents |
|---|---|
| `qlora.py` | QLoRA training and adapter merge (from kvkk-rewriter `scripts/qlora.py`, only the pairs path changed) |
| `student.py` | models, prompt, greedy rewrite (from kvkk-rewriter `scripts/student.py`, prompt read from `data/prompts/`) |
| `records/train_record_qlora_v1_<model>.json` | v1 runs: config, trainable parameters, per-step train loss, val loss before training and after each epoch, minutes, peak GPU memory, GPU, package versions, commit |
| `records/train_record_qlora_v2_llama3.1-8b.json` | v2 run, plus `best_epoch` |
| `records/colab_zs_dev_v1_meta.json` | zero-shot run: load time, peak GPU memory, latency per model |
| `records/colab_usage.csv` | Colab sessions and compute units, as reported by the user |
| `records/llm_usage.csv` | every LLM call of the data generation (cost, tokens, latency) |

Configuration (all runs): 4-bit NF4 base with double quantization and bf16 compute, LoRA r 16, alpha 32, dropout
0.05, `target_modules="all-linear"` (every linear layer except the LM head), AdamW lr 2e-4, cosine schedule with 3%
warmup, 3 epochs, batch 16 (8 x 2 gradient accumulation), max 512 tokens, seed 42; loss only on the rewrite tokens.

| Run | Pairs (train / val) | Adapter used | Val loss (before, ep 1, 2, 3) | Train min | Peak GPU GB |
|---|---|---|---|---|---|
| v1 Kumru-2B | 966 / 52 | last epoch (val best: 2) | 2.461, 1.382, 1.311, 1.375 | 8.0 | 4.7 |
| v1 Qwen3-4B-Instruct-2507 | 966 / 52 | last epoch (val best: 2) | 2.114, 0.825, 0.743, 0.773 | 30.7 | 12.6 |
| v1 Llama-3.1-8B-Instruct | 966 / 52 | last epoch (val best: 2) | 1.612, 0.920, 0.862, 0.928 | 35.9 | 16.0 |
| v2 Llama-3.1-8B-Instruct | 1,284 / 63 | epoch 2 (lowest val loss) | 1.657, 0.865, 0.798, 0.870 | 47.3 | 16.0 |

The v2 Colab session disconnected once during epoch 1 and training restarted from the start (seeded, so the
restarted run repeats the same steps); the record is that of the completed run. Val loss curves:
`figures/m3_<tag>/val_loss.png` (written by `scripts/run_m3.py`).
