"""Run the M3 systems (E-01..E-11 and the comparison systems) on the 50-question development set.

Run: python scripts/run_experiments_m3.py [--tag v1] [--device cpu|cuda] [--latency-devices cuda cpu]
                                          [--rewrites-dir DIR]

Every rewrite is read from a cached file (tlqr.m3.REWRITERS); no LLM is called. The M3 data files are checked
against data/train/MANIFEST.json first. --rewrites-dir scores files of the same names from another directory
(e.g. a notebook rerun) instead of data/rewrites/students/; the manifest check then covers only the other files.

Writes results/m3_<tag>/ and refuses to overwrite an existing run:
  rankings.jsonl         top-30 chunk ids per system and question, and the reranker scores of reranked systems
  per_question.csv       Recall@1/3/5/10/30 per question for E-01..E-05 and every M3 system
  summary.csv            mean Recall@k per system
  by_type.csv            mean Recall@k per system and question type
  rewrites.csv           every cached rewrite used, with its question
  latency_retrieval.csv  per-question latency of the first stage and of each reranking mode, per device
  run_manifest.json      configuration, environment, git commit and data checksums
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
import pandas as pd

from tlqr import m3, paths
from tlqr.chunking import chunk_corpus
from tlqr.data import TYPE_NAMES, load_corpus, load_dev, read_jsonl
from tlqr.experiments import CHUNK_OVERLAP, CHUNK_SIZE, DEPTH, EXPERIMENTS as M2_EXPERIMENTS, K_RRF, SEED, TOP, rank
from tlqr.metrics import KS, facts, recall_at_k
from tlqr.rerank import BATCH_SIZE, MAX_LENGTH, RERANKER_MODEL, RERANKER_REVISION, Reranker, concat_query
from tlqr.retrieval import E5_MODEL, E5_REVISION, Retriever
from tlqr.runinfo import (check_m3_data, data_fingerprint, environment, m3_fingerprint, next_tag, run_dir,
                          write_json)

STEM = "snowball"
RECALL_COLS = [f"R@{k}" for k in KS]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    import torch
    torch.manual_seed(seed)


def load_rewriters(dev: list[dict], rewrites_dir: Path | None) -> dict[str, dict[str, str]]:
    out = {}
    for key, r in m3.REWRITERS.items():
        path = r["file"]
        if rewrites_dir is not None and path.parent == m3.STUDENTS_DIR:
            path = rewrites_dir / path.name
        rows = {x["id"]: x for x in read_jsonl(path)}
        for q in dev:
            if q["id"] not in rows:
                sys.exit(f"{path}: no rewrite for {q['id']}")
            if rows[q["id"]].get("question", q["question"]) != q["question"]:
                sys.exit(f"{path}: {q['id']} has a different question")
        out[key] = {q["id"]: rows[q["id"]]["rewrite"] for q in dev}
    return out


def hardware(device: str) -> str:
    """Human-readable name of the device the latency was measured on."""
    if device.startswith("cuda"):
        import torch
        return torch.cuda.get_device_name(0)
    import platform
    name = platform.processor()
    if platform.system() == "Windows":
        import subprocess
        try:
            got = subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
                                 capture_output=True, text=True, timeout=30).stdout.strip()
            name = got or name
        except (OSError, subprocess.SubprocessError):
            pass
    elif Path("/proc/cpuinfo").exists():
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                name = line.split(":", 1)[1].strip()
                break
    return f"CPU {name}"


def sync(device: str):
    if device.startswith("cuda"):
        import torch
        torch.cuda.synchronize()


def free_gpu() -> None:
    import gc
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def measure_latency(dev, rewrites, teacher_pools, chunks, device: str, first_stage: dict) -> list[dict]:
    """Per-question wall-clock latency (s) of each reranking mode on one device, on the teacher's fuse pool,
    scored fresh (no cache); one warm-up question first. Runs after the experiment models are freed, so only this
    reranker is in memory. first_stage: per-question times measured in the run."""
    rr = Reranker(device=device)
    hw = hardware(rr.device)
    rows = []
    texts_of = {q["id"]: (teacher_pools[q["id"]], [chunks[i]["text"] for i in teacher_pools[q["id"]]]) for q in dev}
    warm = dev[0]
    rr.scores(warm["question"], texts_of[warm["id"]][1])
    for q in dev:
        pool, texts = texts_of[q["id"]]
        rw = rewrites["teacher"][q["id"]]
        for mode, queries in (("question", [q["question"]]), ("mean", [q["question"], rw]),
                              ("concat", [concat_query(q["question"], rw)])):
            sync(rr.device)
            t0 = time.perf_counter()
            for query in queries:
                rr.scores(query, texts)
            sync(rr.device)
            rows.append({"device": rr.device, "hardware": hw, "stage": f"rerank-{mode}", "id": q["id"], "pairs": len(queries) * len(texts),
                         "latency_s": time.perf_counter() - t0})
    for qid, t in first_stage.items():
        rows.append({"device": device, "hardware": hw, "stage": "first-stage-fuse", "id": qid, "pairs": None, "latency_s": t})
    del rr
    free_gpu()
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", default=None, help="results go to results/m3_<tag> (default: next free vN)")
    parser.add_argument("--device", default=None, help="cpu or cuda (default: cuda if available)")
    parser.add_argument("--latency-devices", nargs="*", default=None,
                        help="devices to time the reranker on (default: the run device only; 'none' to skip)")
    parser.add_argument("--rewrites-dir", type=Path, default=None, help="student rewrite files from another directory")
    args = parser.parse_args()

    tag = args.tag or next_tag("m3")
    out = run_dir(tag, "m3")
    if out.exists():
        sys.exit(f"{out} exists; results are never overwritten. Use a new --tag.")
    if args.rewrites_dir is None:
        check_m3_data()

    seed_everything(SEED)
    dev = load_dev()
    rewrites = load_rewriters(dev, args.rewrites_dir)
    chunks = chunk_corpus(load_corpus(), CHUNK_SIZE, CHUNK_OVERLAP)
    retriever = Retriever(chunks, depth=DEPTH, k_rrf=K_RRF, device=args.device)
    device = str(retriever.model.device)
    reranker = Reranker(device=device)
    if reranker.activation != "Sigmoid":
        sys.exit(f"reranker activation is {reranker.activation}, expected Sigmoid (E-11 averages sigmoid scores)")
    systems = m3.systems()
    print(f"run m3_{tag}: {len(dev)} development questions, {len(chunks)} chunks, {len(systems)} systems, "
          f"device {device}, reranker on {reranker.device}", flush=True)

    rankings, rows, first_stage, teacher_pools = [], [], {}, {}
    t_run = time.time()
    for n, q in enumerate(dev, 1):
        qid, question = q["id"], q["question"]
        row = {"id": qid, "type": TYPE_NAMES[q["type"]], "doc": q["source"].split(",")[0].strip()}

        def score(name, ranked, scores=None):
            texts = [chunks[i]["text"] for i in ranked]
            for k in KS:
                row[f"{name} R@{k}"] = recall_at_k(texts, facts(q), k)
            rec = {"system": name, "id": qid, "ranking": ranked}
            if scores is not None:
                rec["scores"] = [round(s, 6) for s in scores]
            rankings.append(rec)

        for exp in M2_EXPERIMENTS:                      # M2, unchanged
            score(exp["id"], rank(exp, retriever, question, rewrites["teacher"][qid]))

        pools = {}
        pools["question/hybrid"] = retriever.hybrid([question], STEM, TOP)
        for r in m3.REWRITERS:
            rw = rewrites[r][qid]
            pools[f"{r}/rw"] = retriever.hybrid([rw], STEM, TOP)
            sync(device)
            t0 = time.perf_counter()
            pools[f"{r}/fuse"] = retriever.hybrid([question, rw], STEM, TOP)
            sync(device)
            if r == "teacher":
                first_stage[qid] = time.perf_counter() - t0
                teacher_pools[qid] = pools[f"{r}/fuse"]
        for name in systems:
            rewriter, stage = m3.split(name)
            if stage not in m3.RERANK_STAGES:
                score(name, pools[name])
                continue
            pool = pools["question/hybrid"] if rewriter == "question" else pools[f"{rewriter}/fuse"]
            mode = {"pipe": "question", "mean": "mean", "concat": "concat"}[stage]
            ranked, s = reranker.rerank(mode, question, None if rewriter == "question" else rewrites[rewriter][qid],
                                        pool, [chunks[i]["text"] for i in pool])
            score(name, ranked, s)
        rows.append(row)
        print(f"[{n:2}/{len(dev)}] {qid} {time.time() - t_run:.0f} s", flush=True)

    per_q = pd.DataFrame(rows)
    # consistency: the M2 experiments that are also M3 systems must agree; reranking keeps the pool's R@30
    by_key = {(r["system"], r["id"]): r["ranking"] for r in rankings}
    for m2_id, name in m3.M2_ALIASES.items():
        assert all(by_key[(m2_id, q["id"])] == by_key[(name, q["id"])] for q in dev), f"{m2_id} != {name}"
    for name in systems:
        rewriter, stage = m3.split(name)
        if stage in m3.RERANK_STAGES:
            base = "question/hybrid" if rewriter == "question" else f"{rewriter}/fuse"
            assert (per_q[f"{name} R@30"] == per_q[f"{base} R@30"]).all(), f"{name}: R@30 differs from its pool"

    names = [e["id"] for e in M2_EXPERIMENTS] + systems
    summary = pd.DataFrame([{"system": s, "n": len(per_q), **{c: per_q[f"{s} {c}"].mean() for c in RECALL_COLS}}
                            for s in names])
    by_type = pd.DataFrame([{"system": s, "type": t, "n": len(g), **{c: g[f"{s} {c}"].mean() for c in RECALL_COLS}}
                            for s in names for t, g in per_q.groupby("type", sort=False)])
    rw_rows = [{"id": q["id"], "type": TYPE_NAMES[q["type"]], "question": q["question"],
                **{r: rewrites[r][q["id"]] for r in m3.REWRITERS}} for q in dev]

    lat_devices = [device] if args.latency_devices is None else [d for d in args.latency_devices if d != "none"]
    activation, rr_device = reranker.activation, reranker.device
    del reranker, retriever
    free_gpu()
    latency = []
    for d in lat_devices:
        print(f"timing the reranker on {d}", flush=True)
        latency += measure_latency(dev, rewrites, teacher_pools, chunks, d, first_stage if d.split(":")[0] == device.split(":")[0] else {})

    out.mkdir(parents=True)
    with open(out / "rankings.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for r in rankings:
            f.write(json.dumps(r) + "\n")
    per_q.to_csv(out / "per_question.csv", index=False, lineterminator="\n")
    summary.round(4).to_csv(out / "summary.csv", index=False, lineterminator="\n")
    by_type.round(4).to_csv(out / "by_type.csv", index=False, lineterminator="\n")
    pd.DataFrame(rw_rows).to_csv(out / "rewrites.csv", index=False, lineterminator="\n")
    if latency:
        pd.DataFrame(latency).round(4).to_csv(out / "latency_retrieval.csv", index=False, lineterminator="\n")
    write_json(out / "run_manifest.json", {
        "tag": tag, "set": "dev", "n_questions": len(dev), "seed": SEED,
        "retrieval": {"chunk_size": CHUNK_SIZE, "chunk_overlap": CHUNK_OVERLAP, "n_chunks": len(chunks),
                      "ranking_length": TOP, "rrf_k": K_RRF, "rrf_depth": DEPTH, "bm25": {"k1": 1.5, "b": 0.75},
                      "bm25_stemmer": STEM, "dense_model": E5_MODEL, "dense_revision": E5_REVISION, "ks": list(KS)},
        "reranker": {"model": RERANKER_MODEL, "revision": RERANKER_REVISION, "max_length": MAX_LENGTH,
                     "batch_size": BATCH_SIZE, "activation": activation, "device": rr_device,
                     "pool": f"top-{TOP} of the fuse ranking"},
        "rewriters": {k: {**{x: v for x, v in r.items() if x != "file"},
                          "file": (args.rewrites_dir / r["file"].name if args.rewrites_dir and r["file"].parent == m3.STUDENTS_DIR
                                   else r["file"]).as_posix()} for k, r in m3.REWRITERS.items()},
        "systems": systems, "m2_experiments": M2_EXPERIMENTS, "m3_experiments": m3.EXPERIMENTS,
        "latency_devices": lat_devices, "environment": environment(device),
        "data": {**data_fingerprint(), "m3": m3_fingerprint()}, "rewrites_dir": str(args.rewrites_dir) if args.rewrites_dir else None,
        "wall_s": round(time.time() - t_run, 1)})
    show = summary[summary.system.isin([e["id"] for e in M2_EXPERIMENTS] + [e["system"] for e in m3.EXPERIMENTS])]
    print(show.round(2).to_string(index=False))
    print(f"saved to {out.relative_to(paths.ROOT).as_posix()}")


if __name__ == "__main__":
    main()
