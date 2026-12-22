"""Answers and blind grading of the final stage (docs/answer_eval_rule.md). COSTS MONEY; hard limit --max-usd.

Run: python scripts/answer_eval.py {answers,judge,human} [--env PATH/.env] [--max-usd 2.0] [--dry-run]
Needs google-genai and python-dotenv. Every step is resumable; finished requests are not repeated.
  answers  one request per distinct (question, top-5 chunks)  -> results/final_v1/answers.jsonl
  judge    one request per distinct answer, shuffled, without the system name -> results/final_v1/judgements.jsonl
  human    20 random answers without system or score -> results/final_v1/human_check.csv (no request)
"""
import argparse
import csv
import json
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import _bootstrap  # noqa: F401

from tlqr import paths
from tlqr.answering import build_prompt, evidence_text, judge_prompt, labelled_chunks, only_no_info, prompt_file, says_no_info
from tlqr.data import load_corpus, read_jsonl
from tlqr.gemini import PRICE_IN, PRICE_OUT, BudgetReached, Gemini

OUT = paths.RESULTS / "final_v1"
SEED, HUMAN_N = 42, 20
SCHEMA = {"type": "OBJECT", "properties": {"gerekce": {"type": "STRING"}, "dogru": {"type": "INTEGER"},
                                         "dayanak": {"type": "INTEGER"}},
          "required": ["gerekce", "dogru", "dayanak"], "propertyOrdering": ["gerekce", "dogru", "dayanak"]}


def questions():
    return {q["id"]: q for f in ("test_v4", "test_v3") for q in read_jsonl(paths.EVAL / f"{f}.jsonl")}


def requests():
    """Distinct (question, chunks) in a seeded random order; systems lists who uses the answer."""
    jobs = {}
    for r in read_jsonl(OUT / "contexts.jsonl"):
        key = f"{r['id']}|{','.join(map(str, r['chunks']))}"
        jobs.setdefault(key, {"key": key, "id": r["id"], "chunks": r["chunks"], "systems": []})["systems"].append(r["system"])
    jobs = sorted(jobs.values(), key=lambda j: j["key"])
    random.Random(SEED).shuffle(jobs)
    return jobs


def run_all(jobs, out, work):
    done = {r["key"] for r in read_jsonl(out)} if out.exists() else set()
    todo = [j for j in jobs if j["key"] not in done]
    print(f"{len(done)} done, {len(todo)} to do", flush=True)
    failed = []

    def one(job):
        try:
            return work(job)
        except BudgetReached as e:
            failed.append(str(e))
        except Exception as e:
            failed.append(f"{job['key']}: {type(e).__name__}: {e}")

    with open(out, "a", encoding="utf-8", newline="\n") as f, ThreadPoolExecutor(4) as ex:
        for r in ex.map(one, todo):
            if r:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
                f.flush()
    if failed:
        sys.exit(f"{len(failed)} requests not done; first: {failed[0]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["answers", "judge", "human"])
    ap.add_argument("--env", type=Path)
    ap.add_argument("--max-usd", type=float, default=2.0)
    ap.add_argument("--dry-run", action="store_true", help="print the size and an estimate, call nothing")
    args = ap.parse_args()
    qs, jobs = questions(), requests()
    chunks = labelled_chunks(load_corpus(), 192, 48)
    top = lambda j: [chunks[i] for i in j["chunks"]]  # noqa: E731
    answers_path, judge_path = OUT / "answers.jsonl", OUT / "judgements.jsonl"

    if args.step == "human":
        path = OUT / "human_check.csv"
        if path.exists():
            sys.exit(f"{path} exists; never overwritten")
        rows = sorted(read_jsonl(answers_path), key=lambda r: r["key"])
        pick = random.Random(SEED).sample(rows, HUMAN_N)
        with open(path, "w", encoding="utf-8-sig", newline="") as f:    # utf-8-sig: Excel shows Turkish correctly
            w = csv.writer(f)
            w.writerow(["no", "id", "soru", "kanit", "cevap", "puan"])
            for n, r in enumerate(pick, 1):
                w.writerow([n, r["id"], qs[r["id"]]["question"], evidence_text(qs[r["id"]]), r["answer"].strip(), ""])
        print(f"wrote {path}")
        return

    if args.step == "answers":
        system, out = prompt_file("answer_system_v1.txt"), answers_path
        prompts = {j["key"]: build_prompt(qs[j["id"]]["question"], top(j)) for j in jobs}
    else:
        system, out = prompt_file("judge_system.txt"), judge_path
        ans = {r["key"]: r["answer"] for r in read_jsonl(answers_path)}
        if set(ans) != {j["key"] for j in jobs}:
            sys.exit("answers.jsonl is not complete")
        jobs = [j for j in jobs if not only_no_info(ans[j["key"]])]
        random.Random(SEED + 1).shuffle(jobs)
        prompts = {j["key"]: judge_prompt(qs[j["id"]], top(j), ans[j["key"]]) for j in jobs}
    chars = sum(len(p) + len(system) for p in prompts.values())
    est = chars / 3 / 1e6 * PRICE_IN + len(jobs) * 1000 / 1e6 * PRICE_OUT
    print(f"{args.step}: {len(jobs)} requests, estimate ${est:.2f} (3 characters per token, 1,000 output tokens each)")
    if args.dry_run:
        return
    llm = Gemini(args.env, OUT / "llm_usage.csv", args.max_usd)

    def work(j):
        r = llm.generate(args.step, j["id"], prompts[j["key"]], system, SCHEMA if args.step == "judge" else None)
        base = {"key": j["key"], "id": j["id"]}
        cost = {k: r[k] for k in ("input_tokens", "output_tokens", "cost_usd")}
        if args.step == "answers":
            return {**base, "chunks": j["chunks"], "answer": r["text"], "no_info": says_no_info(r["text"]),
                    "only_no_info": only_no_info(r["text"]), **cost}
        g = json.loads(r["text"])
        if g["dogru"] not in (0, 1) or g["dayanak"] not in (0, 1):
            raise ValueError(f"score out of range: {g}")
        return {**base, "correct": g["dogru"], "grounded": g["dayanak"], "reason": g["gerekce"], **cost}

    run_all(jobs, out, work)
    print(f"done; spent ${llm.spent:.4f} of ${args.max_usd:.2f}")


if __name__ == "__main__":
    main()
