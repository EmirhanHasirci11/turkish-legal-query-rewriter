"""Student v2 (GGUF Q6_K) rewrites on the local GPU with llama.cpp. No LLM API call.

Run: python scripts/gguf_rewrites.py QUESTIONS.jsonl OUT.jsonl [--kvkk-rewriter ../kvkk-rewriter]

Same runtime and decoding as kvkk-rewriter's scripts/gguf_rewrites.py (commit fa20e90): llama-server b11696, every layer
on the GPU, the HF chat template sent as token ids, greedy, at most 256 new tokens, prompt cache off, one warm-up
question (the first training pair). The model and the server are read from kvkk-rewriter, nothing is written there.
Writes OUT.jsonl and OUT_meta.json; never overwrites.
"""
import argparse
import hashlib
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np

from tlqr import paths
from tlqr.data import read_jsonl
from training import student

BUILD, PORT = "b11696", 8089
GGUF = "models/qlora_v2_llama3.1-8b-Q6_K.gguf"
SERVER = f"tools/llama.cpp-{BUILD}/llama-server.exe"


def get(path):
    with urllib.request.urlopen(f"http://127.0.0.1:{PORT}{path}", timeout=5) as r:
        return json.loads(r.read())


def post(path, body):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())


def wait_ready(proc, timeout=300):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            sys.exit(f"llama-server exited with code {proc.returncode}")
        try:
            if get("/health").get("status") == "ok":
                return
        except OSError:
            pass
        time.sleep(1)
    sys.exit("llama-server did not become ready")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("questions", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--kvkk-rewriter", type=Path, default=paths.ROOT.parent / "kvkk-rewriter")
    args = ap.parse_args()
    meta_path = args.out.with_name(args.out.stem + "_meta.json")
    if args.out.exists() or meta_path.exists():
        sys.exit(f"{args.out} or its meta file exists; never overwritten")
    gguf, server = args.kvkk_rewriter / GGUF, args.kvkk_rewriter / SERVER
    with open(gguf, "rb") as f:
        if f.read(4) != b"GGUF":
            sys.exit(f"{gguf} is not a GGUF file")
        f.seek(0)
        sha = hashlib.file_digest(f, "sha256").hexdigest()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(student.MODELS["llama3.1-8b"])
    questions = read_jsonl(args.questions)
    warmup = next(p for p in read_jsonl(paths.DATA / "train/pairs_v2.jsonl") if p["split"] == "train")["question"]

    try:
        get("/health")
        sys.exit(f"port {PORT} is already in use")
    except OSError:
        pass
    proc = subprocess.Popen([str(server.resolve()), "-m", str(gguf.resolve()), "-ngl", "99", "-c", "2048", "-np", "1",
                             "--port", str(PORT), "--host", "127.0.0.1"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        wait_ready(proc)

        def rewrite(question):
            ids = tok.apply_chat_template(student.messages(question), add_generation_prompt=True,
                                          return_dict=True)["input_ids"]
            t0 = time.perf_counter()
            r = post("/completion", {"prompt": ids, "n_predict": student.MAX_NEW_TOKENS, "temperature": 0,
                                     "cache_prompt": False, "stream": False})
            latency = time.perf_counter() - t0
            if r["tokens_evaluated"] != len(ids):
                sys.exit(f"server read {r['tokens_evaluated']} tokens, sent {len(ids)}")
            return {"rewrite": student.normalize(r["content"]), "new_tokens": r["tokens_predicted"],
                    "truncated": r["stop_type"] == "limit", "latency_s": round(latency, 3)}

        rewrite(warmup)
        rows = [{"id": q["id"], "question": q["question"], **rewrite(q["question"])} for q in questions]
    finally:
        proc.terminate()
        proc.wait()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8", newline="\n")
    lat = [r["latency_s"] for r in rows]
    meta = {"gguf": gguf.name, "gguf_bytes": gguf.stat().st_size, "gguf_sha256": sha, "llama_cpp": BUILD,
            "gpu": subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True,
                                  text=True).stdout.strip(),
            "date": time.strftime("%Y-%m-%d %H:%M:%S"), "n": len(rows),
            "latency_p50_s": round(float(np.percentile(lat, 50)), 3),
            "latency_p95_s": round(float(np.percentile(lat, 95)), 3), "truncated": sum(r["truncated"] for r in rows)}
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
