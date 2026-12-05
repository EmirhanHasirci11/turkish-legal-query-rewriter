"""Compare an M3 run with M2 (results/m2_v1) and with the per-question numbers kvkk-rewriter saved
(reference/kvkk_rewriter/kvkk_rewriter_dev_per_question.csv, development set only).

Run: python scripts/check_reproduction_m3.py --tag v1 [--device cpu|cuda]

1. E-01..E-05 of the M3 run against results/m2_v1/per_question.csv: must be identical.
2. Full pipeline with the reranker (question alone, teacher, three v1 students, v2): kvkk-rewriter's gate 6 / 7
   numbers came from this same pipeline (BM25 Snowball), so the M3 values are compared directly.
3. Rewrite alone (rw) and question + rewrite (fuse) without the reranker: kvkk-rewriter scored these with kvkk-rag's
   5-letter prefix stemmer, so this script re-runs them as check-only systems with that stemmer ("check-p5/...").
   The M3 systems themselves use Snowball (as E-05), so their rw / fuse numbers are new, not reproductions.
Writes into results/m3_<tag>/: check_prefix5_per_question.csv, reproduction.csv, reproduction.md.
Differences are reported, never fatal.
"""
import argparse
import sys

import _bootstrap  # noqa: F401
import pandas as pd

from tlqr import m3, paths
from tlqr.chunking import chunk_corpus
from tlqr.data import load_corpus, load_dev, read_jsonl
from tlqr.experiments import CHUNK_OVERLAP, CHUNK_SIZE, DEPTH, K_RRF, TOP
from tlqr.metrics import KS, facts, recall_at_k
from tlqr.retrieval import Retriever
from tlqr.runinfo import run_dir, write_text

TOL = 1e-9
REFERENCE = paths.REFERENCE / "kvkk_rewriter" / "kvkk_rewriter_dev_per_question.csv"


def run_prefix5(device) -> pd.DataFrame:
    dev = load_dev()
    rewrites = {k: {r["id"]: r["rewrite"] for r in read_jsonl(v["file"])} for k, v in m3.REWRITERS.items()}
    chunks = chunk_corpus(load_corpus(), CHUNK_SIZE, CHUNK_OVERLAP)
    retriever = Retriever(chunks, depth=DEPTH, k_rrf=K_RRF, device=device)
    rows = []
    for q in dev:
        row = {"id": q["id"]}
        queries = {"check-p5/question/hybrid": [q["question"]]}
        for r in m3.REWRITERS:
            queries[f"check-p5/{r}/rw"] = [rewrites[r][q["id"]]]
            queries[f"check-p5/{r}/fuse"] = [q["question"], rewrites[r][q["id"]]]
        for name, qs in queries.items():
            texts = [chunks[i]["text"] for i in retriever.hybrid(qs, "prefix5", TOP)]
            for k in KS:
                row[f"{name} R@{k}"] = recall_at_k(texts, facts(q), k)
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", required=True)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    out = run_dir(args.tag, "m3")
    if not (out / "per_question.csv").exists():
        sys.exit(f"no run in {out}; run scripts/run_experiments_m3.py first")
    new = pd.read_csv(out / "per_question.csv")

    # 1. M2
    m2 = pd.read_csv(run_dir("v1") / "per_question.csv").set_index("id")
    m2_cols = [c for c in m2.columns if c.startswith("E-")]
    m2_diff = (new.set_index("id").loc[m2.index, m2_cols] != m2[m2_cols])
    n_m2_diff = int(m2_diff.to_numpy().sum())

    # 2 and 3. kvkk-rewriter
    checks = run_prefix5(args.device)
    checks.to_csv(out / "check_prefix5_per_question.csv", index=False, lineterminator="\n")
    merged = new.merge(checks, on="id").set_index("id")
    ref = pd.read_csv(REFERENCE).rename(columns={"value": "old"})
    ref["new"] = [merged.loc[r.id, f"{r.system} R@{r.k}"] for r in ref.itertuples()]
    ref["diff"] = ref["new"] - ref["old"]
    ref["same"] = ref["diff"].abs() < TOL
    ref[["system", "id", "k", "old", "new", "diff", "same", "source_file", "source_column"]].to_csv(
        out / "reproduction.csv", index=False, lineterminator="\n")

    lines = [f"# Reproduction check (run m3_{args.tag})", "",
             "## M2 experiments", "",
             f"E-01..E-05 against `results/m2_v1/per_question.csv`: {m2_diff.size} values, "
             + ("all identical." if n_m2_diff == 0 else f"{n_m2_diff} differ."), "",
             "## kvkk-rewriter (development set)", "",
             "Old values: `reference/kvkk_rewriter/kvkk_rewriter_dev_per_question.csv` (kvkk-rewriter commit `fa20e90`). "
             "Means over the 50 development questions; a question differs when its Recall@k is not identical. "
             "`check-p5/...` systems use kvkk-rag's 5-letter prefix stemmer, as kvkk-rewriter's rw / fuse scoring did; "
             "they are run only for this check.", "",
             "| System | k | Old mean | New mean | Questions differing | Status |", "|---|---|---|---|---|---|"]
    n_diff = 0
    for system in dict.fromkeys(ref.system):
        for k in sorted(ref[ref.system == system].k.unique()):
            sub = ref[(ref.system == system) & (ref.k == k)]
            bad = sub[~sub.same]
            n_diff += len(bad)
            status = "identical" if bad.empty else "differs: " + ", ".join(bad["id"])
            lines.append(f"| {system} | {k} | {sub.old.mean():.2f} | {sub.new.mean():.2f} | {len(bad)} | {status} |")
    lines += ["", f"Compared values: {len(ref)}; identical: {int(ref.same.sum())}; differing: {n_diff}."]
    if n_diff:
        lines += ["", "### Differences", "", "| System | Question | k | Old | New |", "|---|---|---|---|---|"]
        lines += [f"| {r.system} | {r.id} | {r.k} | {r.old:.2f} | {r.new:.2f} |" for r in ref[~ref.same].itertuples()]
    write_text(out / "reproduction.md", "\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
