"""Experiment table of an M2 run: Exp-ID, Model, Config, Seed, Recall@5 (dev), Notes.

Run: python scripts/make_table.py --tag v1

Reads results/m2_<tag>/summary.csv and, if present, reproduction.csv (scripts/check_reproduction.py) for the
notes. Writes results/m2_<tag>/experiments.csv and experiments.md (the table plus Recall@1/3/5/10/30).
"""
import argparse

import _bootstrap  # noqa: F401
import pandas as pd

from tlqr.experiments import CHUNK_OVERLAP, CHUNK_SIZE, DETERMINISTIC, EXPERIMENTS, SEED
from tlqr.metrics import KS
from tlqr.runinfo import run_dir, write_text


def reproduction_note(rep: pd.DataFrame | None, exp_id: str) -> str:
    if rep is None:
        return ""
    sub = rep[rep.system == exp_id]
    if sub.empty:
        return "No kvkk-rag number to compare."
    old_ks = sorted(sub.k.unique())
    new_ks = [k for k in KS if k not in old_ks]
    same = bool(sub.same.all())
    ks = "/".join(map(str, old_ks))
    head = (f"R@{ks} identical to kvkk-rag on all {sub.id.nunique()} questions." if same else
            f"R@{ks} differs from kvkk-rag on {sub[~sub.same].id.nunique()} questions (see reproduction.md).")
    tail = f" R@{'/'.join(map(str, new_ks))} not saved by kvkk-rag." if new_ks else ""
    return head + tail


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", required=True)
    args = parser.parse_args()
    out = run_dir(args.tag)
    summary = pd.read_csv(out / "summary.csv").set_index("exp")
    rep_path = out / "reproduction.csv"
    rep = pd.read_csv(rep_path) if rep_path.exists() else None

    rows = []
    for e in EXPERIMENTS:
        notes = " ".join(n for n in (e["note"], reproduction_note(rep, e["id"]), DETERMINISTIC) if n)
        rows.append({"Exp-ID": e["id"], "Model": e["model"],
                     "Config": f"{CHUNK_SIZE}/{CHUNK_OVERLAP}-word chunks; {e['config']}",
                     "Seed": SEED, "Recall@5 (dev)": round(summary.loc[e["id"], "R@5"], 2), "Notes": notes})
    table = pd.DataFrame(rows)
    table.to_csv(out / "experiments.csv", index=False, lineterminator="\n")

    def md(df):
        lines = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
        lines += ["| " + " | ".join(f"{v:.2f}" if isinstance(v, float) else str(v) for v in r) + " |"
                  for r in df.itertuples(index=False)]
        return lines

    recall = summary.reset_index()[["exp", "model"] + [f"R@{k}" for k in KS]].rename(columns={"exp": "Exp-ID", "model": "Model"})
    text = [f"# M2 experiments (run m2_{args.tag})", "",
            "Development set, 50 questions. Recall@k = share of evidence facts found verbatim in the top-k chunks.", ""]
    text += md(table)
    text += ["", "## Recall@1/3/5/10/30 (dev)", ""] + md(recall)
    write_text(out / "experiments.md", "\n".join(text) + "\n")
    print("\n".join(text))


if __name__ == "__main__":
    main()
