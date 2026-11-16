"""Compare an M2 run with the per-question numbers kvkk-rag saved (reference/kvkk_rag_dev_per_question.csv).

Run: python scripts/check_reproduction.py --tag v1

Also runs two check-only systems that are not M2 experiments: E-04 and E-05 with the 5-letter prefix stemmer
(kvkk-rag's main hybrid and rewrite systems). Writes into results/m2_<tag>/:
  check_prefix5_per_question.csv   Recall@k of the two check-only systems
  reproduction.csv                 every compared (system, question, k) with old value, new value and difference
  reproduction.md                  summary table and the list of differences
Differences are reported, never fatal.
"""
import argparse
import sys

import _bootstrap  # noqa: F401
import pandas as pd

from tlqr import paths
from tlqr.chunking import chunk_corpus
from tlqr.data import load_corpus, load_dev, load_rewrites
from tlqr.experiments import BY_ID, CHUNK_OVERLAP, CHUNK_SIZE, DEPTH, K_RRF, rank
from tlqr.metrics import KS, facts, recall_at_k
from tlqr.retrieval import Retriever
from tlqr.runinfo import run_dir, write_text

CHECKS = {"check-hybrid-prefix5": dict(BY_ID["E-04"], stem="prefix5"),
          "check-fuse-prefix5": dict(BY_ID["E-05"], stem="prefix5")}
TOL = 1e-9


def run_checks(device) -> pd.DataFrame:
    dev, rewrites = load_dev(), load_rewrites()
    chunks = chunk_corpus(load_corpus(), CHUNK_SIZE, CHUNK_OVERLAP)
    retriever = Retriever(chunks, depth=DEPTH, k_rrf=K_RRF, device=device)
    rows = []
    for q in dev:
        row = {"id": q["id"]}
        for name, exp in CHECKS.items():
            texts = [chunks[i]["text"] for i in rank(exp, retriever, q["question"], rewrites[q["id"]])]
            for k in KS:
                row[f"{name} R@{k}"] = recall_at_k(texts, facts(q), k)
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", required=True)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    out = run_dir(args.tag)
    if not (out / "per_question.csv").exists():
        sys.exit(f"no run in {out}; run scripts/run_experiments.py first")

    new = pd.read_csv(out / "per_question.csv")
    checks = run_checks(args.device)
    checks.to_csv(out / "check_prefix5_per_question.csv", index=False, lineterminator="\n")
    new = new.merge(checks, on="id")

    ref = pd.read_csv(paths.REFERENCE / "kvkk_rag_dev_per_question.csv")
    ref["new"] = [new.set_index("id").loc[r.id, f"{r.system} R@{r.k}"] for r in ref.itertuples()]
    ref = ref.rename(columns={"value": "old"})
    ref["diff"] = ref["new"] - ref["old"]
    ref["same"] = ref["diff"].abs() < TOL
    ref[["system", "id", "k", "old", "new", "diff", "same", "source_file", "source_column"]].to_csv(
        out / "reproduction.csv", index=False, lineterminator="\n")

    systems = list(BY_ID) + list(CHECKS)
    lines = [f"# Reproduction of kvkk-rag numbers (run m2_{args.tag})", "",
             "Old values: `reference/kvkk_rag_dev_per_question.csv` (kvkk-rag commit `f03c563`). New values: this run. "
             "A question differs when its Recall@k is not identical. Means over the 50 development questions.", "",
             "| System | k | Old mean | New mean | Questions differing | Status |", "|---|---|---|---|---|---|"]
    n_diff_total = 0
    for system in systems:
        for k in KS:
            sub = ref[(ref.system == system) & (ref.k == k)]
            new_mean = new[f"{system} R@{k}"].mean()
            if sub.empty:
                lines.append(f"| {system} | {k} | - | {new_mean:.2f} | - | no old value (new number) |")
                continue
            bad = sub[~sub.same]
            n_diff_total += len(bad)
            status = "identical" if bad.empty else "differs: " + ", ".join(bad["id"])
            lines.append(f"| {system} | {k} | {sub.old.mean():.2f} | {new_mean:.2f} | {len(bad)} | {status} |")
    n_cmp = len(ref)
    lines += ["", f"Compared values: {n_cmp}; identical: {int(ref.same.sum())}; differing: {n_diff_total}."]
    if n_diff_total:
        lines += ["", "## Differences", "", "| System | Question | k | Old | New |", "|---|---|---|---|---|"]
        lines += [f"| {r.system} | {r.id} | {r.k} | {r.old:.2f} | {r.new:.2f} |" for r in ref[~ref.same].itertuples()]
    write_text(out / "reproduction.md", "\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
