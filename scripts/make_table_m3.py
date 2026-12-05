"""M3 experiment table, Recall@k tables, comparison table and the E-11 decision.

Run: python scripts/make_table_m3.py --tag v1

Reads results/m3_<tag>/summary.csv, by_type.csv, per_question.csv and, if present, reproduction.csv. Writes
results/m3_<tag>/experiments.csv, experiments.md and e11_decision.md. The E-11 rule is docs/m3_e11_rule.md
(written before the run); this script only applies it.
"""
import argparse
import math

import _bootstrap  # noqa: F401
import pandas as pd

from tlqr import m3
from tlqr.experiments import CHUNK_OVERLAP, CHUNK_SIZE, DETERMINISTIC, EXPERIMENTS as M2_EXPERIMENTS, SEED
from tlqr.metrics import KS
from tlqr.runinfo import run_dir, write_text

THRESHOLD = 0.06
TOL = 1e-9
E11_PAIRS = [("E-11-T", "E-06"), ("E-11-S", "E-10")]
E11B_PAIRS = [("E-11b-T", "E-06"), ("E-11b-S", "E-10")]
TYPES = ["paraphrase", "scenario", "direct", "multi-fact"]


def md(df: pd.DataFrame) -> list[str]:
    lines = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(f"{v:.2f}" if isinstance(v, float) else str(v) for v in r) + " |"
              for r in df.itertuples(index=False)]
    return lines


def sign_test(wins: int, losses: int) -> float:
    """Exact two-sided sign test p-value."""
    n = wins + losses
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(wins, losses) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def verdict(delta: float) -> str:
    if delta >= THRESHOLD - TOL:
        return "improvement"
    if delta <= -THRESHOLD + TOL:
        return "worse"
    return "noise (no difference claimed)"


def compare(per_q: pd.DataFrame, a: str, b: str) -> dict:
    d = per_q[f"{a} R@5"] - per_q[f"{b} R@5"]
    wins, losses = per_q.loc[d > TOL, "id"].tolist(), per_q.loc[d < -TOL, "id"].tolist()
    return {"delta": d.sum() / len(per_q), "wins": wins, "losses": losses, "p": sign_test(len(wins), len(losses)),
            **{f"d@{k}": (per_q[f"{a} R@{k}"] - per_q[f"{b} R@{k}"]).mean() for k in KS}}


def repro_note(rep: pd.DataFrame | None, system: str, what: str) -> str:
    if rep is None:
        return ""
    sub = rep[rep.system == system]
    if sub.empty:
        return ""
    ks = "/".join(map(str, sorted(sub.k.unique())))
    n_bad = sub[~sub.same].id.nunique()
    return (f"{what} R@{ks} identical to kvkk-rewriter on all {sub.id.nunique()} questions." if n_bad == 0 else
            f"{what} R@{ks} differs from kvkk-rewriter on {n_bad} questions (reproduction.md).")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", required=True)
    args = parser.parse_args()
    out = run_dir(args.tag, "m3")
    summary = pd.read_csv(out / "summary.csv").set_index("system")
    by_type = pd.read_csv(out / "by_type.csv")
    per_q = pd.read_csv(out / "per_question.csv")
    rep_path = out / "reproduction.csv"
    rep = pd.read_csv(rep_path) if rep_path.exists() else None
    m2_table = pd.read_csv(run_dir("v1") / "experiments.csv")

    # --- experiment table ------------------------------------------------------------------------------------
    rows = []
    for r in m2_table.itertuples(index=False):
        rows.append({"Exp-ID": r[0], "Model": r[1], "Config": r[2], "Seed": SEED,
                     "Recall@5 (dev)": round(summary.loc[r[0], "R@5"], 2),
                     "Notes": f"M2 experiment, re-run unchanged (identical to results/m2_v1). {r[5]}"})
    for e in m3.EXPERIMENTS:
        rewriter, stage = m3.split(e["system"])
        notes = [e["note"]]
        if stage == "pipe":
            notes.append(repro_note(rep, e["system"], "Full pipeline"))
        if stage == "fuse" and rewriter != "teacher":
            notes.append("New number (Snowball BM25); kvkk-rewriter's own number used the prefix-5 stemmer: "
                         + repro_note(rep, f"check-p5/{rewriter}/fuse", "that prefix-5 fuse"))
        if stage == "mean":
            notes.append("Decided by docs/m3_e11_rule.md (e11_decision.md).")
        notes.append(DETERMINISTIC.replace("retrieval", "retrieval and reranking"))
        rows.append({"Exp-ID": e["id"], "Model": e["model"], "Config": e["config"], "Seed": SEED,
                     "Recall@5 (dev)": round(summary.loc[e["system"], "R@5"], 2),
                     "Notes": " ".join(n for n in notes if n)})
    table = pd.DataFrame(rows)
    table.to_csv(out / "experiments.csv", index=False, lineterminator="\n")

    exp_system = {e["id"]: e["id"] for e in M2_EXPERIMENTS} | {e["id"]: e["system"] for e in m3.EXPERIMENTS}
    recall = pd.DataFrame([{"Exp-ID": i, "System": s, **{f"R@{k}": summary.loc[s, f"R@{k}"] for k in KS}}
                           for i, s in exp_system.items()])
    bt = by_type.set_index(["system", "type"])
    type_n = per_q.groupby("type").size()
    by_type_tbl = pd.DataFrame([{"Exp-ID": i, **{f"{t} ({type_n[t]})": bt.loc[(s, t), "R@5"] for t in TYPES}}
                                for i, s in exp_system.items()])

    # --- comparison: every rewriter at every stage -------------------------------------------------------------
    comp = []
    q_pipe = summary.loc["question/pipe"]
    comp.append({"Rewriter": "none (question alone)", "Kind": "-", "rw R@5": "-",
                 "fuse R@5": summary.loc["question/hybrid", "R@5"], "fuse R@10": summary.loc["question/hybrid", "R@10"],
                 "pipe R@1": q_pipe["R@1"], "pipe R@5": q_pipe["R@5"], "pipe R@10": q_pipe["R@10"],
                 "pool R@30": q_pipe["R@30"]})
    for key, r in m3.REWRITERS.items():
        comp.append({"Rewriter": r["label"], "Kind": r["kind"], "rw R@5": summary.loc[f"{key}/rw", "R@5"],
                     "fuse R@5": summary.loc[f"{key}/fuse", "R@5"], "fuse R@10": summary.loc[f"{key}/fuse", "R@10"],
                     "pipe R@1": summary.loc[f"{key}/pipe", "R@1"], "pipe R@5": summary.loc[f"{key}/pipe", "R@5"],
                     "pipe R@10": summary.loc[f"{key}/pipe", "R@10"], "pool R@30": summary.loc[f"{key}/fuse", "R@30"]})
    comp = pd.DataFrame(comp)
    comp.to_csv(out / "comparison.csv", index=False, lineterminator="\n")

    # --- E-11 decision -------------------------------------------------------------------------------------------
    dec_lines = [f"# E-11 decision (run m3_{args.tag})", "",
                 "Rule: `docs/m3_e11_rule.md`, committed before any E-11 run. Δ = R@5(E-11) − R@5(baseline) over the 50 "
                 f"development questions; Δ ≥ +{THRESHOLD:.2f} improvement, Δ ≤ −{THRESHOLD:.2f} worse, otherwise noise.", "",
                 "| Comparison | Baseline R@5 | E-11 R@5 | Δ R@5 | Verdict | Δ R@1 | Δ R@3 | Δ R@10 | Gained at R@5 | Lost at R@5 | Sign test p |",
                 "|---|---|---|---|---|---|---|---|---|---|---|"]
    verdicts = []
    for pairs, decided in ((E11_PAIRS, True), (E11B_PAIRS, False)):
        for a, b in pairs:
            sa, sb = exp_system[a], exp_system[b]
            c = compare(per_q, sa, sb)
            v = verdict(c["delta"]) if decided else f"(not decided) {verdict(c['delta'])}"
            if decided:
                verdicts.append((a, verdict(c["delta"])))
            dec_lines.append(f"| {a} vs {b} | {summary.loc[sb, 'R@5']:.2f} | {summary.loc[sa, 'R@5']:.2f} | "
                             f"{c["delta"]:+.3f} | {v} | {c['d@1']:+.2f} | {c['d@3']:+.2f} | {c['d@10']:+.2f} | "
                             f"{', '.join(c['wins']) or '-'} | {', '.join(c['losses']) or '-'} | {c['p']:.2f} |")
    kinds = {v for _, v in verdicts}
    if kinds == {"improvement"}:
        conclusion = "Both comparisons are an improvement: **E-11 improves the reranking**."
    elif "improvement" in kinds:
        conclusion = ("Only " + ", ".join(a for a, v in verdicts if v == "improvement") +
                      " is an improvement: the result is specific to that rewriter; no general claim.")
    else:
        conclusion = "Neither comparison is an improvement: **no claim that E-11 improves the reranking**."
    if "worse" in kinds:
        conclusion += " Worse: " + ", ".join(a for a, v in verdicts if v == "worse") + "."
    dec_lines += ["", conclusion, "",
                  "R@30 is identical to the baseline in every comparison (same pool; checked in the run)."]
    write_text(out / "e11_decision.md", "\n".join(dec_lines) + "\n")

    text = [f"# M3 experiments (run m3_{args.tag})", "",
            "Development set, 50 questions. Recall@k = share of evidence facts found verbatim in the top-k chunks; one "
            f"question is 0.02. {CHUNK_SIZE}/{CHUNK_OVERLAP}-word chunks, 153 chunks. Every rewrite is read from a cached "
            "file; no LLM is called.", ""]
    text += md(table)
    text += ["", "## Recall@1/3/5/10/30 (dev)", ""] + md(recall)
    text += ["", "## Recall@5 by question type (dev; number of questions in brackets)", ""] + md(by_type_tbl)
    text += ["", "## All rewriters (dev)", "",
             "rw: rewrite alone; fuse: question + rewrite (as E-05); pipe: top 30 of fuse reranked by the question "
             "(as E-06); pool R@30: the candidate pool the reranker sees. All with BM25 Snowball + e5.", ""] + md(comp)
    text += ["", "## E-11 decision", ""] + dec_lines[2:]
    write_text(out / "experiments.md", "\n".join(text) + "\n")
    print("\n".join(text))


if __name__ == "__main__":
    main()
