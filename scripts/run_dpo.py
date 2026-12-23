"""DPO results (docs/dpo_rule.md). No LLM call.

  python scripts/run_dpo.py import [ZIP]   colab/dpo_v1_results.zip (or dpo_v1_a100_results.zip) -> data/rewrites/dpo_v1/ and training/records/dpo_v1/
  python scripts/run_dpo.py dev            development set, DPO against v2, before and after the reranker
  python scripts/run_dpo.py check          recompute dev and test from the saved rewrites; must equal the saved files
  python scripts/run_dpo.py test           the 50 test questions, once, after dev; descriptive
"""
import argparse
import json
import sys
import zipfile
from pathlib import Path

import _bootstrap  # noqa: F401
import pandas as pd
from run_test_v4 import TEST_V3, TEST_V4, rewrites_for

from tlqr import paths
from tlqr.chunking import chunk_corpus
from tlqr.corpus import sha256_bytes
from tlqr.data import load_corpus, load_dev, read_jsonl
from tlqr.dpo import SourceRanker, choose_epoch, source_recall
from tlqr.experiments import CHUNK_OVERLAP, CHUNK_SIZE, DEPTH, K_RRF, TOP
from tlqr.final_test import STEM, compare
from tlqr.metrics import KS, facts, recall_at_k
from tlqr.rerank import Reranker
from tlqr.retrieval import Retriever
from tlqr.runinfo import environment, write_json

OUT = paths.RESULTS / "final_v1"
RW, REC = paths.DATA / "rewrites/dpo_v1", paths.ROOT / "training/records/dpo_v1"
V2_DEV = paths.DATA / "rewrites/students/rewrites_qlora_v2_llama3.1-8b_dev_v1.jsonl"
LIMIT = 0.06


def verdict(delta: float) -> str:
    return "improvement" if delta >= LIMIT - 1e-9 else "worse" if delta <= -LIMIT + 1e-9 else "noise"


def import_zip(path: Path):
    if RW.exists() or REC.exists():
        sys.exit("data/rewrites/dpo_v1 or training/records/dpo_v1 exists; never overwritten")
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        choice = json.loads(z.read("epoch_choice.json"))
        run = json.loads(z.read("run.json"))
        if run["pairs_sha256"] != sha256_bytes((paths.DATA / "dpo/pairs.jsonl").read_bytes()):
            sys.exit("the zip was trained on other pairs than data/dpo/pairs.jsonl")
        by_epoch = {int(k[5:]): v for k, v in choice["val_R@5"].items() if k.startswith("epoch")}
        best = choose_epoch(by_epoch)
        if sorted(by_epoch) != [1, 2, 3] or best != choice["chosen_epoch"]:
            sys.exit(f"epoch choice does not follow the rule: {choice}")
        want = [f"rewrites/v2_{s}.jsonl" for s in ("dev", "val", "test_v3", "test_v4")]
        want += [f"rewrites/dpo_epoch{e}_val.jsonl" for e in by_epoch]
        want += [f"rewrites/dpo_epoch{best}_{s}.jsonl" for s in ("dev", "test_v3", "test_v4")]
        missing = [n for n in want if n not in names]
        if missing:
            sys.exit(f"missing in the zip: {missing}")
        RW.mkdir(parents=True)
        REC.mkdir(parents=True)
        for n in want:
            (RW / Path(n).name).write_bytes(z.read(n).replace(b"\r\n", b"\n"))
        for n in ("run.json", "epoch_choice.json", "train_record.json", "colab_dpo.log"):
            (REC / n.replace(".log", ".txt")).write_bytes(z.read(n).replace(b"\r\n", b"\n"))
    print(f"imported; epoch {best}, validation R@5 {choice['val_R@5']}")


def score(questions, systems, retriever, reranker, chunks):
    """systems: name -> {question id: rewrite}. Columns '<name>/hybrid R@k' and '<name>/pipe R@k', and the rankings."""
    rows, rankings = [], []
    text = lambda ids: [chunks[i]["text"] for i in ids]  # noqa: E731
    for q in questions:
        row = {"id": q["id"]}
        for name, rw in systems.items():
            pool = retriever.hybrid([q["question"], rw[q["id"]]], STEM, TOP)
            ranked, _ = reranker.rerank("question", q["question"], None, pool, text(pool))
            for stage, ids in (("hybrid", pool), ("pipe", ranked)):
                rankings.append({"id": q["id"], "system": f"{name}/{stage}", "ranking": ids})
                row.update({f"{name}/{stage} R@{k}": recall_at_k(text(ids), facts(q), k) for k in KS})
        rows.append(row)
    return pd.DataFrame(rows), rankings


def save(name, per_q, rankings):
    per_q.to_csv(OUT / f"{name}_per_question.csv", index=False, lineterminator="\n")
    (OUT / f"{name}_rankings.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rankings), encoding="utf-8",
                                               newline="\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["import", "dev", "test", "check"])
    ap.add_argument("zip", nargs="?", type=Path)
    args = ap.parse_args()
    if args.step == "import":
        found = [p for p in (paths.ROOT / "colab/dpo_v1_results.zip", paths.ROOT / "colab/dpo_v1_a100_results.zip",
                             paths.ROOT / "colab/dpo_v1_local_results.zip") if p.exists()]
        if not args.zip and not found:
            sys.exit("no result zip in colab/")
        return import_zip(args.zip or found[0])    # the L4 run is used if both exist (docs/dpo_rule.md)
    OUT.mkdir(parents=True, exist_ok=True)
    if args.step != "check" and (OUT / f"dpo_{args.step}_per_question.csv").exists():
        sys.exit(f"dpo_{args.step} exists in {OUT}: it is run once")
    if args.step == "test" and not (OUT / "dpo_dev.json").exists():
        sys.exit("run dev first")
    choice = json.loads((REC / "epoch_choice.json").read_text(encoding="utf-8"))
    best = choice["chosen_epoch"]
    chunks = chunk_corpus(load_corpus(), CHUNK_SIZE, CHUNK_OVERLAP)
    tools = (Retriever(chunks, depth=DEPTH, k_rrf=K_RRF), Reranker(), chunks)

    if args.step == "check":
        dev, test = load_dev(), read_jsonl(TEST_V4) + read_jsonl(TEST_V3)
        on_l4 = "L4" in json.loads((REC / "run.json").read_text(encoding="utf-8"))["gpu"]
        both = lambda f: {r["id"]: r["rewrite"] for n in ("test_v3", "test_v4") for r in read_jsonl(RW / f"{f}_{n}.jsonl")}  # noqa: E731
        bad = 0
        for name, qs, systems in (
                ("dpo_dev", dev, {"v2": rewrites_for(V2_DEV if on_l4 else RW / "v2_dev.jsonl", dev),
                                  "dpo": rewrites_for(RW / f"dpo_epoch{best}_dev.jsonl", dev)}),
                ("dpo_test", test, {"v2-same-run": both("v2"), "dpo": both(f"dpo_epoch{best}")})):
            got, _ = score(qs, systems, *tools)
            old = pd.read_csv(OUT / f"{name}_per_question.csv").set_index("id").loc[got["id"]]
            cols = [c for c in got if "R@" in c]
            n = int((abs(got[cols].values - old[cols].values) > 1e-9).sum())
            print(f"{name}: {n} of {len(cols) * len(got)} recall values differ from the saved run")
            bad += n
        sys.exit(1 if bad else 0)

    if args.step == "dev":
        # the epoch choice, recomputed here from the validation rewrites
        pool = read_jsonl(paths.DATA / "dpo/pool.jsonl")
        ranker = SourceRanker(Retriever([{"id": i, **c} for i, c in enumerate(pool)], depth=DEPTH, k_rrf=K_RRF), pool)
        val = [p for p in read_jsonl(paths.DATA / "train/pairs_v2.jsonl") if p["split"] == "val"]
        again = {t: source_recall(ranker, val, {r["id"]: r["rewrite"] for r in read_jsonl(RW / f"{f}_val.jsonl")})
                 for t, f in [("v2", "v2"), *((f"epoch{e}", f"dpo_epoch{e}") for e in (1, 2, 3))]}
        dev = load_dev()
        # v2 on the GPU and precision DPO ran on: the committed L4 rewrites, or the ones made in the same A100 / local run
        gpu = json.loads((REC / "run.json").read_text(encoding="utf-8"))["gpu"]
        on_l4 = "L4" in gpu
        systems = {"v2": rewrites_for(V2_DEV if on_l4 else RW / "v2_dev.jsonl", dev), "dpo": rewrites_for(RW / f"dpo_epoch{best}_dev.jsonl", dev)}
        per_q, rankings = score(dev, systems, *tools)
        m3 = pd.read_csv(paths.RESULTS / "m3_v1/per_question.csv").set_index("id").loc[per_q["id"]]
        same = True
        for here, there in (("v2/hybrid", "v2-llama/fuse"), ("v2/pipe", "v2-llama/pipe")):
            for k in KS:
                if (abs(per_q[f"{here} R@{k}"].values - m3[f"{there} R@{k}"].values) > 1e-9).any():
                    same = False
                    if on_l4:
                        sys.exit(f"{here} R@{k} differs from results/m3_v1")
        res = {"environment": environment(tools[0].model.device.type), "gpu": gpu, "epoch": best, "val_R@5_colab": choice["val_R@5"],
               "val_R@5_local": again, "v2_equals_m3_v1": same, "comparisons": {}}
        for stage in ("hybrid", "pipe"):
            c = compare(per_q, f"dpo/{stage}", f"v2/{stage}")
            res["comparisons"][stage] = {"dpo_R@5": per_q[f"dpo/{stage} R@5"].mean(), "v2_R@5": per_q[f"v2/{stage} R@5"].mean(),
                                         **c, "verdict": verdict(c["delta"])}
        save("dpo_dev", per_q, rankings)
        write_json(OUT / "dpo_dev.json", res)
        print(json.dumps(res, indent=1))
        return

    v3, v4 = read_jsonl(TEST_V3), read_jsonl(TEST_V4)
    systems = {n: {**rewrites_for(RW / f"{f}_test_v3.jsonl", v3), **rewrites_for(RW / f"{f}_test_v4.jsonl", v4)}
               for n, f in (("v2-same-run", "v2"), ("dpo", f"dpo_epoch{best}"))}
    per_q, rankings = score(v4 + v3, systems, *tools)
    per_q.insert(0, "set", ["test_v4"] * len(v4) + ["test_v3"] * len(v3))
    save("dpo_test", per_q, rankings)
    print(per_q.groupby("set")[[c for c in per_q if c.endswith("R@5")]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
