"""Tables of the final test from results/test_v4/per_question.csv: summary.csv, wins_losses.csv, by_type.csv, report.md."""
import _bootstrap  # noqa: F401
import pandas as pd

from tlqr import paths
from tlqr.final_test import COMPARISONS, LABELS, SYSTEMS, compare, verdict
from tlqr.metrics import KS

OUT = paths.RESULTS / "test_v4"
ROWS = [("30 new (test_v4)", ["test_v4"]), ("20 old (test_v3)", ["test_v3"]), ("50 total", ["test_v4", "test_v3"])]


def md(header, rows):
    return "\n".join(["| " + " | ".join(header) + " |", "|" + "---|" * len(header),
                      *("| " + " | ".join(map(str, r)) + " |" for r in rows)])


def main():
    pq = pd.read_csv(OUT / "per_question.csv")
    parts = {name: pq[pq["set"].isin(sets)] for name, sets in ROWS}
    summary = pd.DataFrame([{"set": n, "n": len(d), "system": s, **{f"R@{k}": d[f"{s} R@{k}"].mean() for k in KS}}
                            for n, d in parts.items() for s in SYSTEMS])
    summary.round(4).to_csv(OUT / "summary.csv", index=False, lineterminator="\n")
    pd.DataFrame([{"set": n, "type": t, "n": len(g), "system": s, "R@5": g[f"{s} R@5"].mean()}
                  for n, d in parts.items() for t, g in d.groupby("type") for s in SYSTEMS]).round(4).to_csv(
        OUT / "by_type.csv", index=False, lineterminator="\n")
    comps = [{"set": n, **compare(d, a, b)} for n, d in parts.items() for a, b in COMPARISONS]
    pd.DataFrame([{**c, "gained": " ".join(c["gained"]), "lost": " ".join(c["lost"])} for c in comps]).round(4).to_csv(
        OUT / "wins_losses.csv", index=False, lineterminator="\n")

    main_name = ROWS[0][0]
    text = ["# Final test (docs/test_v4_rule.md)", "", "Recall@5. The rule applies to the 30 new questions only; the "
            "other rows are descriptive. test_v3's three reranker columns are the saved results of 2026-10-20; its other "
            "four columns were run with this test.", "",
            md(["Set", "n", *(LABELS[s] for s in SYSTEMS)],
               [[n, len(d), *(f"{d[f'{s} R@5'].mean():.2f}" for s in SYSTEMS)] for n, d in parts.items()]), "",
            "## Questions gained and lost at Recall@5", "",
            md(["Set", "System", "Against", "Gained", "Lost", "Net", "Δ R@5", "Sign test p", "Rule"],
               [[c["set"], LABELS[c["system"]], LABELS[c["baseline"]], ", ".join(c["gained"]) or "-",
                 ", ".join(c["lost"]) or "-", f"{c['net']:+d}", f"{c['delta']:+.3f}", f"{c['sign_test_p']:.3f}",
                 verdict(c["net"]) if c["set"] == main_name and (c["system"], c["baseline"]) in COMPARISONS[:2] else "-"]
                for c in comps]), ""]
    for n in parts:
        text += [f"## {n}: Recall@k", "", md(["System", *(f"R@{k}" for k in KS)],
                 [[LABELS[r["system"]], *(f"{r[f'R@{k}']:.2f}" for k in KS)] for r in summary[summary["set"] == n].to_dict("records")]), ""]
    (OUT / "report.md").write_text("\n".join(text), encoding="utf-8", newline="\n")
    print("\n".join(text))


if __name__ == "__main__":
    main()
