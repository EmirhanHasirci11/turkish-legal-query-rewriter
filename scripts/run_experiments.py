"""Run E-01..E-05 on the 50-question development set and save versioned results.

Run: python scripts/run_experiments.py [--tag v1] [--device cpu|cuda]

Writes results/m2_<tag>/ and refuses to overwrite an existing run:
  rankings.jsonl     top-30 chunk ids per experiment and question
  chunks.csv         chunk id, document and length; the text is rebuilt from the corpus, never stored
  per_question.csv   Recall@1/3/5/10/30 per question and experiment
  summary.csv        mean Recall@k per experiment
  by_type.csv        mean Recall@k per experiment and question type
  run_manifest.json  configuration, seed, environment, git commit and data checksums
No LLM is called: E-05 reads the cached rewrites in data/rewrites/gemini_teacher_dev.jsonl.
The abstention set is not used here (it has no evidence to retrieve).
"""
import argparse
import json
import random
import sys

import _bootstrap  # noqa: F401
import numpy as np
import pandas as pd

from tlqr import paths
from tlqr.chunking import chunk_corpus
from tlqr.data import TYPE_NAMES, load_corpus, load_dev, load_rewrites
from tlqr.experiments import CHUNK_OVERLAP, CHUNK_SIZE, DEPTH, EXPERIMENTS, K_RRF, SEED, TOP, rank
from tlqr.metrics import KS, facts, recall_at_k
from tlqr.retrieval import E5_MODEL, E5_REVISION, Retriever
from tlqr.runinfo import data_fingerprint, environment, next_tag, run_dir, write_json

RECALL_COLS = [f"R@{k}" for k in KS]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    import torch
    torch.manual_seed(seed)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", default=None, help="results go to results/m2_<tag> (default: next free vN)")
    parser.add_argument("--device", default=None, help="cpu or cuda (default: cuda if available)")
    args = parser.parse_args()

    tag = args.tag or next_tag()
    out = run_dir(tag)
    if out.exists():
        sys.exit(f"{out} exists; results are never overwritten. Use a new --tag.")

    seed_everything(SEED)
    dev = load_dev()
    rewrites = load_rewrites()
    chunks = chunk_corpus(load_corpus(), CHUNK_SIZE, CHUNK_OVERLAP)
    retriever = Retriever(chunks, depth=DEPTH, k_rrf=K_RRF, device=args.device)
    device = str(retriever.model.device)
    print(f"run {tag}: {len(dev)} development questions, {len(chunks)} chunks, device {device}")

    rankings, rows = [], []
    for q in dev:
        row = {"id": q["id"], "type": TYPE_NAMES[q["type"]]}
        for exp in EXPERIMENTS:
            ranked = rank(exp, retriever, q["question"], rewrites[q["id"]])
            rankings.append({"exp": exp["id"], "id": q["id"], "ranking": ranked})
            texts = [chunks[i]["text"] for i in ranked]
            for k in KS:
                row[f"{exp['id']} R@{k}"] = recall_at_k(texts, facts(q), k)
        rows.append(row)
    per_q = pd.DataFrame(rows)

    summary = pd.DataFrame([{"exp": e["id"], "model": e["model"], "n": len(per_q),
                             **{c: per_q[f"{e['id']} {c}"].mean() for c in RECALL_COLS}} for e in EXPERIMENTS])
    by_type = pd.DataFrame([{"exp": e["id"], "type": t, "n": len(g),
                             **{c: g[f"{e['id']} {c}"].mean() for c in RECALL_COLS}}
                            for e in EXPERIMENTS for t, g in per_q.groupby("type", sort=False)])

    out.mkdir(parents=True)
    with open(out / "rankings.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for r in rankings:
            f.write(json.dumps(r) + "\n")
    pd.DataFrame([{"id": c["id"], "doc": c["doc"], "words": len(c["text"].split())} for c in chunks]).to_csv(
        out / "chunks.csv", index=False, lineterminator="\n")
    per_q.to_csv(out / "per_question.csv", index=False, lineterminator="\n")
    summary.round(4).to_csv(out / "summary.csv", index=False, lineterminator="\n")
    by_type.round(4).to_csv(out / "by_type.csv", index=False, lineterminator="\n")
    write_json(out / "run_manifest.json", {
        "tag": tag, "set": "dev", "n_questions": len(dev), "seed": SEED,
        "retrieval": {"chunk_size": CHUNK_SIZE, "chunk_overlap": CHUNK_OVERLAP, "n_chunks": len(chunks),
                      "ranking_length": TOP, "rrf_k": K_RRF, "rrf_depth": DEPTH, "bm25": {"k1": 1.5, "b": 0.75},
                      "dense_model": E5_MODEL, "dense_revision": E5_REVISION, "ks": list(KS)},
        "experiments": EXPERIMENTS, "environment": environment(device), "data": data_fingerprint()})
    print(summary.round(2).to_string(index=False))
    print(f"saved to {out.relative_to(paths.ROOT).as_posix()}")


if __name__ == "__main__":
    main()
