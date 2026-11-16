"""Compare the per-question results and rankings of two M2 runs.

Run: python scripts/compare_runs.py --tag v2 [--against v1]

Prints whether Recall@k is identical for every question and experiment, and lists any ranking that differs
(a near tie between two chunk scores can swap ranks without changing recall). Exits 0 either way.
"""
import argparse
import json

import _bootstrap  # noqa: F401
import pandas as pd

from tlqr.runinfo import run_dir


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", required=True)
    parser.add_argument("--against", default="v1")
    args = parser.parse_args()
    a_dir, b_dir = run_dir(args.against), run_dir(args.tag)
    if args.tag == args.against or not (a_dir / "per_question.csv").exists():
        print(f"nothing to compare (no results/m2_{args.against} or same tag)")
        return

    a, b = pd.read_csv(a_dir / "per_question.csv"), pd.read_csv(b_dir / "per_question.csv")
    if a.equals(b):
        print(f"Recall@k: m2_{args.tag} is identical to m2_{args.against} "
              f"({len(b)} questions x {len(b.columns) - 2} values)")
    else:
        diff = (a.set_index("id") != b.set_index("id")).any()
        print(f"Recall@k DIFFERS from m2_{args.against} in: {', '.join(diff[diff].index)}")

    def rankings(d):
        return {(r["exp"], r["id"]): r["ranking"] for r in map(json.loads, open(d / "rankings.jsonl", encoding="utf-8"))}
    ra, rb = rankings(a_dir), rankings(b_dir)
    changed = [key for key in ra if ra[key] != rb.get(key)]
    if not changed:
        print("rankings: identical")
    for exp, qid in changed:
        pos = [i + 1 for i, (x, y) in enumerate(zip(ra[(exp, qid)], rb[(exp, qid)])) if x != y]
        print(f"ranking differs: {exp} {qid} at ranks {pos}")


if __name__ == "__main__":
    main()
