# DPO rules (written 2026-12-22, before any retrieval score of a sample and before any training)

## Data

1. For each of the 1,284 training questions of `data/train/pairs_v2.jsonl`, student v2 (GGUF Q6_K) samples 8 rewrites:
   temperature 0.9, top_p 0.95, seed 42 + sample number.
2. A question is dropped if its source chunk is too close to the evidence of the 50 test questions (test_v3 and test_v4):
   a shared 8-word sequence, or e5 cosine >= 0.8846 (the threshold used to build pairs_v2).
3. Pool: the 153 corpus chunks and the 283 guide chunks that pairs_v2 (train and validation) was made from. Score of a
   rewrite: the rank of the question's source chunk in the hybrid search with question + rewrite (BM25 Snowball + e5, depth
   50 per list, RRF k = 60, no reranker). The previous or next chunk of the same document, if it is in the pool, counts as
   the source chunk because it shares 48 words with it; the better rank is used.
4. **Chosen**: rank <= 5. **Rejected**: rank > 10 or not found. At most 2 pairs per question, with different texts in each.
   Best-ranked chosen is paired with worst-ranked rejected; ties go to the lower sample number.
5. A rewrite cannot be chosen if it
   - contains a number that is not in the question (digits, so also law and article numbers; or a number word followed by a
     time unit), or
   - answers the question: a sentence that is a statement (ends in a finite verb or copula and is not a question), or starts
     with "evet" / "hayır", or
   - was cut at 256 tokens or is empty.
6. Fewer than 200 pairs: the rank condition is relaxed once to "chosen at least 5 ranks above rejected" (not found counts as
   one below the end of the fused list). Still fewer than 200: no DPO training, and that is the reported result.

## Training

Start: the student v2 adapter (also the reference model). beta 0.1, lr 5e-5, 3 epochs, seed 42. Smaller batch if memory runs
out.

**Epoch.** Chosen on the 63 validation questions of pairs_v2 only: highest R@5 of the source chunk (same pool, neighbour rule
and hybrid search as above); a tie goes to the earlier epoch. One of the three epochs is used even if v2 itself scores higher;
v2's value is reported beside them. The development and test sets are not used for any setting.

## Decision, on the development set (50 questions)

DPO against student v2, both as bf16 merged models with greedy decoding on a Colab L4, Recall@5, once before the reranker
(hybrid) and once for the full pipeline:

- difference >= +0.06: improvement
- difference <= -0.06: worse
- in between: noise, no difference is claimed

The 50 test questions are run once after that. Their results for the other systems are already known, so the DPO test row is
**descriptive** and no decision is based on it.

## Addition of 2026-12-23, before any training: A100 if no L4 is available

The notebook also exists for a Colab A100, because an L4 could not be reached. Training, data, settings and limits are the
same. If DPO runs on an A100, it is compared with v2 rewrites made in the same A100 session, so both sides still use one GPU
type, and the report says so. If both runs finish, the L4 run is the result; the A100 run is not scored.

## Addition of 2026-12-23, before any training: a local RTX 3080 if Colab gives no GPU

`scripts/train_dpo_local.py` does what the notebook does on a 10 GB RTX 3080. Data, loss, learning rate, step size (8 pairs),
epochs, seed, epoch choice and the 0.06 limits are the same. Differences: micro-batches of 1 pair, the frozen embedding and
output matrices stay in bf16, and all rewrites (v2, every epoch on validation, the chosen epoch on dev and test) are made with
the 4-bit NF4 model and the adapter on top, because the merged bf16 model does not fit. DPO is compared with v2 rewrites made in
the same way on the same card. Only one run is scored: the L4 run if it is finished before the local results are scored,
otherwise the local run. The report says which one it is.
