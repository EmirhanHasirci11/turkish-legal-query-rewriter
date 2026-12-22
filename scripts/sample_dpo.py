"""DPO data, step 1: 8 sampled rewrites per training question with student v2 Q6_K on the local GPU. No LLM API call.

Run: python scripts/sample_dpo.py [--slots 4] [--limit N]   (resumable: finished (question, sample) pairs are skipped)

temperature 0.9 then top_p 0.95, every other llama.cpp sampler off. Sample k uses seed 42 + k (one seed for all eight
would return the same text eight times). Everything else is as in scripts/gguf_rewrites.py. Requests run in parallel
slots, so a repeat on other hardware or with other slots can differ in a few words; the samples file is committed.
"""
import argparse
import json
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import _bootstrap  # noqa: F401
from gguf_rewrites import GGUF, PORT, SERVER, get, post, wait_ready

from tlqr import paths
from tlqr.data import read_jsonl
from training import student

OUT = paths.DATA / "dpo/samples_v2_q6k.jsonl"
N, SEED, TEMPERATURE, TOP_P = 8, 42, 0.9, 0.95


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slots", type=int, default=4)
    ap.add_argument("--limit", type=int, help="only the first N questions (a speed check)")
    args = ap.parse_args()
    root = paths.ROOT.parent / "kvkk-rewriter"
    questions = [p for p in read_jsonl(paths.DATA / "train/pairs_v2.jsonl") if p["split"] == "train"]
    assert len(questions) == 1284
    OUT.parent.mkdir(parents=True, exist_ok=True)
    done = {(r["qid"], r["k"]) for r in read_jsonl(OUT)} if OUT.exists() else set()
    todo = [(p, k) for p in questions[:args.limit] for k in range(N) if (p["qid"], k) not in done]
    print(f"{len(done)} done, {len(todo)} to do", flush=True)
    if not todo:
        return
    try:
        get("/health")
        sys.exit(f"port {PORT} is already in use")
    except OSError:
        pass
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(student.MODELS["llama3.1-8b"])
    proc = subprocess.Popen([str((root / SERVER).resolve()), "-m", str((root / GGUF).resolve()), "-ngl", "99",
                             "-c", str(1024 * args.slots), "-np", str(args.slots), "--port", str(PORT),
                             "--host", "127.0.0.1"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    lock, t0, count = threading.Lock(), time.time(), 0
    try:
        wait_ready(proc)
        with open(OUT, "a", encoding="utf-8", newline="\n") as f:
            def one(job):
                nonlocal count
                p, k = job
                ids = tok.apply_chat_template(student.messages(p["question"]), add_generation_prompt=True,
                                              return_dict=True)["input_ids"]
                r = post("/completion", {"prompt": ids, "n_predict": student.MAX_NEW_TOKENS, "seed": SEED + k,
                                         "temperature": TEMPERATURE, "top_p": TOP_P, "top_k": 0, "min_p": 0.0,
                                         "samplers": ["temperature", "top_p"], "cache_prompt": True, "stream": False})
                row = {"qid": p["qid"], "k": k, "rewrite": student.normalize(r["content"]),
                       "new_tokens": r["tokens_predicted"], "truncated": r["stop_type"] == "limit"}
                with lock:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    f.flush()
                    count += 1
                    if count % 200 == 0 or count == len(todo):
                        rate = count / (time.time() - t0)
                        print(f"{count}/{len(todo)}  {rate:.2f}/s  {(len(todo) - count) / rate / 60:.0f} min left", flush=True)

            with ThreadPoolExecutor(args.slots) as ex:
                list(ex.map(one, todo))
    finally:
        proc.terminate()
        proc.wait()


if __name__ == "__main__":
    main()
