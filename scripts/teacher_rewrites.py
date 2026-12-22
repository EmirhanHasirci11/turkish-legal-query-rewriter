"""Gemini teacher rewrites of a question file. COSTS MONEY; stops before the total passes --max-usd.

Run: python scripts/teacher_rewrites.py QUESTIONS.jsonl OUT.jsonl --env PATH/.env --max-usd 0.15 [--dry-run]
Needs google-genai and python-dotenv (not in requirements.txt: nothing else here calls an LLM).

The request is the one that made the development-set rewrites: gemini-3.8-flash, temperature 0, default thinking, the
prompt in data/prompts/teacher_rewrite_system.txt, whitespace normalization only. The key is read only from --env.
Rows are written as they arrive; a restart skips finished questions and counts their cost towards the limit.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import _bootstrap

MODEL = "gemini-3.8-flash"
PRICE_IN, PRICE_OUT = 0.75, 3.75     # USD per 1M tokens until 2026-12-31; thinking tokens are billed as output
CALL_RESERVE_USD = 0.01              # no call starts if the total could pass the limit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("questions", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--env", type=Path, required=True)
    ap.add_argument("--max-usd", type=float, required=True)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    from dotenv import dotenv_values
    from google import genai
    from google.genai import types

    system = (_bootstrap.ROOT / "data/prompts/teacher_rewrite_system.txt").read_text(encoding="utf-8")
    config = types.GenerateContentConfig(
        system_instruction=system, temperature=0,
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True))
    load = lambda p: [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]  # noqa: E731
    questions = load(args.questions)
    done = {r["id"]: r for r in load(args.out)} if args.out.exists() else {}
    todo = [q for q in questions if q["id"] not in done]
    spent = sum(r["cost_usd"] for r in done.values())
    key = dotenv_values(args.env).get("GEMINI_API_KEY")
    if not key:
        sys.exit("GEMINI_API_KEY is missing in --env")
    print(f"{len(todo)} calls to make, {len(done)} done, ${spent:.4f} spent, limit ${args.max_usd:.2f}")
    if args.dry_run:
        return
    client = genai.Client(api_key=key)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "a", encoding="utf-8", newline="\n") as f:
        for q in todo:
            if spent + CALL_RESERVE_USD > args.max_usd:
                sys.exit(f"stopped at ${spent:.4f}: the next call could pass the limit")
            t0 = time.perf_counter()
            resp = client.models.generate_content(model=MODEL, contents=q["question"], config=config)
            latency = time.perf_counter() - t0
            u = resp.usage_metadata
            n_in = u.prompt_token_count or 0
            n_out = (u.candidates_token_count or 0) + (u.thoughts_token_count or 0)
            cost = (n_in * PRICE_IN + n_out * PRICE_OUT) / 1e6
            spent += cost
            text = " ".join((resp.text or "").split())
            if not text:
                sys.exit(f"{q['id']}: empty answer (${cost:.4f} billed, not written)")
            f.write(json.dumps({"id": q["id"], "question": q["question"], "rewrite": text, "model": MODEL,
                                "input_tokens": n_in, "output_tokens": n_out, "cost_usd": round(cost, 7),
                                "latency_s": round(latency, 2)}, ensure_ascii=False) + "\n")
            f.flush()
    print(f"done, ${spent:.4f} in total")


if __name__ == "__main__":
    main()
