"""DPO on a local 10 GB GPU: the same steps as notebooks/dpo.ipynb (docs/dpo_rule.md, last addition). No LLM API call.

Run: python scripts/train_dpo_local.py V2_ADAPTER_DIR [--out colab/dpo_v1_local] [--only-memory-check]
Needs peft, bitsandbytes and accelerate (requirements-colab.txt) and a Hugging Face login with Llama-3.1 access. Resumable:
finished epochs and rewrite files are kept. At the end it writes colab/dpo_v1_local_results.zip for scripts/run_dpo.py.
"""
import argparse
import gc
import json
import subprocess
import sys
import time
import zipfile
from importlib import metadata
from pathlib import Path

import _bootstrap  # noqa: F401

from tlqr import paths
from tlqr.corpus import sha256_bytes
from tlqr.data import read_jsonl
from tlqr.dpo import SourceRanker, choose_epoch, source_recall
from tlqr.experiments import DEPTH, K_RRF
from tlqr.retrieval import Retriever
from tlqr.runinfo import git_commit, write_json

sys.path.insert(0, str(paths.ROOT / "training"))
import dpo  # noqa: E402
import student  # noqa: E402

NAME = "llama3.1-8b"


def main():
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    ap = argparse.ArgumentParser()
    ap.add_argument("v2", type=Path)
    ap.add_argument("--out", type=Path, default=paths.ROOT / "colab/dpo_v1_local")
    ap.add_argument("--zip", type=Path, default=paths.ROOT / "colab/dpo_v1_local_results.zip")
    ap.add_argument("--base", default=student.MODELS[NAME], help="only for a test with a tiny model")
    ap.add_argument("--only-memory-check", action="store_true", help="one step on the 8 longest pairs, nothing kept")
    args = ap.parse_args()
    out = args.out
    committed = json.loads((paths.ROOT / f"training/records/train_record_qlora_v2_{NAME}.json").read_text(encoding="utf-8"))
    if json.loads((args.v2 / "train_record.json").read_text(encoding="utf-8")) != committed:
        sys.exit("this is not the v2 adapter of the recorded training run")
    pairs = read_jsonl(paths.DATA / "dpo/pairs.jsonl")
    cfg = {**dpo.CONFIG, "micro_pairs": 1}
    if args.only_memory_check:
        import tempfile
        longest = sorted(pairs, key=lambda p: -len(p["question"] + p["chosen"] + p["rejected"]))[:8]
        with tempfile.TemporaryDirectory() as d:
            t0 = time.time()
            rec = dpo.train(args.base, args.v2, longest, Path(d), cfg={**cfg, "epochs": 1}, small_gpu=True)
        print(f"one step on the 8 longest pairs: peak {rec['peak_gpu_gb']} GB, step {rec['epoch_min'][0] * 60:.0f} s, "
              f"all {(time.time() - t0) / 60:.1f} min")
        return

    (out / "rewrites").mkdir(parents=True, exist_ok=True)

    def log(msg):
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        with (out / "colab_dpo.log").open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    sha = sha256_bytes((paths.DATA / "dpo/pairs.jsonl").read_bytes())
    if (out / "run.json").exists() and json.loads((out / "run.json").read_text())["pairs_sha256"] != sha:
        sys.exit(f"{out} holds a run with other pairs")
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True,
                         text=True).stdout.strip()
    write_json(out / "run.json", {
        "pairs_sha256": sha, "pairs": len(pairs), "commit": git_commit()["commit"], "gpu": gpu,
        "rewrites": "4-bit NF4 base with the adapter on top, greedy",
        **{p: metadata.version(p) for p in ("torch", "transformers", "peft", "bitsandbytes")},
        "v2_adapter_sha256": sha256_bytes((args.v2 / "adapter_model.safetensors").read_bytes())})
    val = [p for p in read_jsonl(paths.DATA / "train/pairs_v2.jsonl") if p["split"] == "val"]
    sets = {n: [{"id": q["id"], "question": q["question"]} for q in read_jsonl(paths.EVAL / f"{n}.jsonl")]
            for n in ("dev", "test_v3", "test_v4")}
    sets["val"] = [{"id": p["qid"], "question": p["question"]} for p in val]
    warmup = next(p for p in read_jsonl(paths.DATA / "train/pairs_v2.jsonl") if p["split"] == "train")["question"]
    log(f"start: {gpu}, {len(pairs)} pairs")

    def rewrite_sets(tag, adapter, names):
        todo = [n for n in names if not (out / f"rewrites/{tag}_{n}.jsonl").exists()]
        if not todo:
            return log(f"{tag}: {', '.join(names)} already done")
        tok = AutoTokenizer.from_pretrained(args.base)
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                 bnb_4bit_compute_dtype=torch.bfloat16)
        model = AutoModelForCausalLM.from_pretrained(args.base, quantization_config=bnb, dtype=torch.bfloat16, device_map="cuda")
        model = PeftModel.from_pretrained(model, str(adapter)).eval()
        stop = student.stop_ids(tok)
        student.rewrite(model, tok, stop, warmup)
        for n in todo:
            rows = [{"id": q["id"], "question": q["question"], **student.rewrite(model, tok, stop, q["question"])}
                    for q in sets[n]]
            tmp = out / f"rewrites/{tag}_{n}.tmp"
            tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8", newline="\n")
            tmp.replace(out / f"rewrites/{tag}_{n}.jsonl")
            log(f"{tag} {n}: {len(rows)} rewrites, truncated {sum(r['truncated'] for r in rows)}, "
                f"p50 {sorted(r['latency_s'] for r in rows)[len(rows) // 2]} s")
        del model
        gc.collect()
        torch.cuda.empty_cache()

    rewrite_sets("v2", args.v2, ["dev", "val", "test_v3", "test_v4"])
    old = {r["id"]: r["rewrite"] for r in read_jsonl(paths.DATA / f"rewrites/students/rewrites_qlora_v2_{NAME}_dev_v1.jsonl")}
    log(f"v2 dev rewrites identical to the committed bf16 ones: "
        f"{sum(old[r['id']] == r['rewrite'] for r in read_jsonl(out / 'rewrites/v2_dev.jsonl'))} of 50 (4-bit here)")
    dpo.train(args.base, args.v2, pairs, out / "adapter", cfg=cfg, log=log, small_gpu=True)
    gc.collect()
    torch.cuda.empty_cache()
    epochs = list(range(1, cfg["epochs"] + 1))
    for e in epochs:
        rewrite_sets(f"dpo_epoch{e}", out / f"adapter/epoch{e}", ["val"])
    pool = read_jsonl(paths.DATA / "dpo/pool.jsonl")
    ranker = SourceRanker(Retriever([{"id": i, **c} for i, c in enumerate(pool)], depth=DEPTH, k_rrf=K_RRF), pool)
    recall = lambda tag: source_recall(ranker, val, {r["id"]: r["rewrite"]  # noqa: E731
                                                     for r in read_jsonl(out / f"rewrites/{tag}_val.jsonl")})
    by_epoch = {e: recall(f"dpo_epoch{e}") for e in epochs}
    best = choose_epoch(by_epoch)
    choice = {"val_R@5": {"no_rewrite": source_recall(ranker, val, None), "v2": recall("v2"),
                          **{f"epoch{e}": r for e, r in by_epoch.items()}}, "chosen_epoch": best}
    write_json(out / "epoch_choice.json", choice)
    log(f"epoch choice: {choice}")
    del ranker
    gc.collect()
    torch.cuda.empty_cache()
    rewrite_sets(f"dpo_epoch{best}", out / f"adapter/epoch{best}", ["dev", "test_v3", "test_v4"])
    log("ALL DONE")
    with zipfile.ZipFile(args.zip, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted((out / "rewrites").glob("*.jsonl")):
            z.write(p, f"rewrites/{p.name}")
        for name in ("run.json", "epoch_choice.json", "colab_dpo.log"):
            z.write(out / name, name)
        z.write(out / "adapter/train_record.json", "train_record.json")
    print(args.zip)


if __name__ == "__main__":
    main()
