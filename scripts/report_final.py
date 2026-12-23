"""Tables and figures of the final stage from the saved files in results/final_v1/. No model and no LLM call.

Writes results/final_v1/{answer_summary,answer_comparisons,answer_scores}.csv, dpo_summary.csv, dpo_comparisons.csv,
report.md, and figures/final_v1/*.png. Parts whose inputs do not exist yet are left out.
"""
import csv
import json
from collections import defaultdict

import _bootstrap  # noqa: F401
import pandas as pd

from tlqr import paths
from tlqr.answering import SYSTEMS
from tlqr.data import read_jsonl
from tlqr.final_test import compare
from tlqr.plots import NEUTRAL, SERIES, TEXT, TEXT_2, plt, save, setup

OUT, FIG = paths.RESULTS / "final_v1", paths.FIGURES / "final_v1"
SETS = [("30 new (test_v4)", ["test_v4"]), ("20 old (test_v3)", ["test_v3"]), ("50 total", ["test_v4", "test_v3"])]
PAIRS = [("pipe-student", "pipe-none"), ("pipe-student", "pipe-teacher"), ("pipe-teacher", "pipe-none")]


def md(header, rows):
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header),
            *("| " + " | ".join(map(str, r)) + " |" for r in rows), ""]


def to_csv(df, name):
    df.to_csv(OUT / name, index=False, lineterminator="\n")


def bars(name, groups, series, title, ylabel):
    """groups: labels; series: [(label, values, colour)]"""
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    w = 0.8 / len(series)
    for i, (label, vals, colour) in enumerate(series):
        x = [g + (i - (len(series) - 1) / 2) * w for g in range(len(groups))]
        ax.bar(x, vals, width=w * 0.92, color=colour, label=label)
        for a, v in zip(x, vals):
            ax.text(a, v + 0.012, f"{v:.2f}", ha="center", fontsize=8.5, color=TEXT)
    ax.set_xticks(range(len(groups)), groups)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left")
    ax.legend(frameon=False, ncols=len(series), loc="upper center", bbox_to_anchor=(0.5, -0.1), labelcolor=TEXT_2)
    save(fig, FIG / f"{name}.png")


def answers_part():
    answers = {r["key"]: r for r in read_jsonl(OUT / "answers.jsonl")}
    judged = {r["key"]: r for r in read_jsonl(OUT / "judgements.jsonl")}
    rows = []
    for c in read_jsonl(OUT / "contexts.jsonl"):
        key = f"{c['id']}|{','.join(map(str, c['chunks']))}"
        a, j = answers[key], judged.get(key)
        if j is None and not a["only_no_info"]:
            raise SystemExit(f"{key} is not judged")
        rows.append({"set": c["set"], "id": c["id"], "system": c["system"], "correct": j["correct"] if j else 0,
                     "grounded": j["grounded"] if j else None, "no_info": int(a["no_info"]),
                     "only_no_info": int(a["only_no_info"])})
    d = pd.DataFrame(rows)
    to_csv(d.astype({"grounded": "Int64"}), "answer_scores.csv")
    summary, comps = [], []
    for name, sets in SETS:
        part = d[d["set"].isin(sets)]
        for s in SYSTEMS:
            g = part[part["system"] == s]
            made = g["grounded"].dropna()
            summary.append({"set": name, "system": SYSTEMS[s], "n": len(g), "correct": int(g["correct"].sum()),
                            "correct_share": g["correct"].mean(), "grounded": int(made.sum()), "grounded_n": len(made),
                            "grounded_share": made.mean(), "no_info": int(g["no_info"].sum()),
                            "only_no_info": int(g["only_no_info"].sum())})
        wide = part.pivot(index="id", columns="system", values="correct").rename(columns=lambda s: f"{s} R@5").reset_index()
        comps += [{"set": name, **compare(wide, a, b)} for a, b in PAIRS]
    summary = pd.DataFrame(summary)
    to_csv(summary.round(4), "answer_summary.csv")
    to_csv(pd.DataFrame([{**c, "gained": " ".join(c["gained"]), "lost": " ".join(c["lost"])} for c in comps]).round(4),
           "answer_comparisons.csv")
    usage = defaultdict(lambda: [0, 0.0])
    with open(OUT / "llm_usage.csv", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            usage[r["step"]][0] += 1
            usage[r["step"]][1] += float(r["cost_usd"])
    text = ["## Answers (docs/answer_eval_rule.md)", "", "Written by gemini-3.8-flash from each pipeline's top 5 chunks, graded "
            "blind by the same model. Grounded is over the answers that are not only the \"no information\" sentence.", ""]
    text += md(["Set", "System", "n", "Correct", "Grounded", "\"No information\" (only that sentence)"],
               [[r.set, r.system, r.n, f"{r.correct_share:.2f} ({r.correct})",
                 f"{r.grounded_share:.2f} ({r.grounded}/{r.grounded_n})", f"{r.no_info} ({r.only_no_info})"]
                for r in summary.itertuples()])
    text += md(["Set", "System", "Against", "Gained (correct)", "Lost (correct)", "Net", "Sign test p", "Reading"],
               [[c["set"], SYSTEMS[c["system"]], SYSTEMS[c["baseline"]], ", ".join(c["gained"]) or "-",
                 ", ".join(c["lost"]) or "-", f"{c['net']:+d}", f"{c['sign_test_p']:.3f}",
                 ("noise" if abs(c["net"]) <= 3 else "difference" + (", significant" if c["sign_test_p"] < 0.05 else
                                                                       ", not significant"))
                 if c["set"] == "50 total" else "-"] for c in comps])
    total = sum(v[1] for v in usage.values())
    text += ["Gemini cost: " + ", ".join(f"{k} ${v[1]:.3f} ({v[0]} calls)" for k, v in usage.items()) + f"; total ${total:.3f}.", ""]
    whole = summary[summary["set"] == "50 total"]
    bars("answers", ["Correct", "Grounded"],
         [(r.system, [r.correct_share, r.grounded_share], c) for r, c in zip(whole.itertuples(), (NEUTRAL, SERIES[1], SERIES[0]))],
         "Answers on the 50 test questions", "Share of answers")
    return text


def dpo_part():
    s = json.loads((paths.DATA / "dpo/summary.json").read_text(encoding="utf-8"))
    text = ["## DPO (docs/dpo_rule.md)", "", f"Pairs: {s['pairs']} from {s['questions_with_pairs']} questions"
            + (" with the relaxed rank condition" if s["relaxed"] else "") + f" (strict condition: {s['pairs_strict']}). "
            f"{s['dropped_questions']} of {s['train_questions']} training questions were dropped because their source chunk is "
            "close to the evidence of a test question.", ""]
    if not s["train_dpo"]:
        return text + ["Fewer than 200 pairs after relaxing the condition once: DPO was not trained.", ""]
    if not (OUT / "dpo_dev.json").exists():
        return text
    dev = json.loads((OUT / "dpo_dev.json").read_text(encoding="utf-8"))
    text += [f"Trained on {dev['gpu']}; DPO and v2 rewrites made on the same card with the same precision ("
             "training/records/dpo_v1/run.json).", "",
             f"Epoch {dev['epoch']} was chosen on the 63 validation questions. Validation R@5: "
             + ", ".join(f"{k} {v:.3f}" for k, v in dev["val_R@5_colab"].items()) + ".", "", "Development set (50 questions), Recall@5:", ""]
    names = {"hybrid": "before the reranker", "pipe": "full pipeline"}
    text += md(["Stage", "Student v2", "DPO", "Difference", "Gained", "Lost", "Sign test p", "Rule (0.06)"],
               [[names[k], f"{c['v2_R@5']:.2f}", f"{c['dpo_R@5']:.2f}", f"{c['delta']:+.2f}", ", ".join(c["gained"]) or "-",
                 ", ".join(c["lost"]) or "-", f"{c['sign_test_p']:.3f}", c["verdict"]] for k, c in dev["comparisons"].items()])
    bars("dpo_dev", ["Before the reranker", "Full pipeline"],
         [("Student v2", [c["v2_R@5"] for c in dev["comparisons"].values()], NEUTRAL),
          ("DPO", [c["dpo_R@5"] for c in dev["comparisons"].values()], SERIES[0])],
         "DPO against student v2 on the development set", "Recall@5")
    if not (OUT / "dpo_test_per_question.csv").exists():
        return text
    t = pd.read_csv(OUT / "dpo_test_per_question.csv")
    old = pd.read_csv(paths.RESULTS / "test_v4/per_question.csv")
    d = t.merge(old.drop(columns="set"), on="id", validate="one_to_one")
    cols = [("no rewrite", "pipe-none"), ("teacher", "pipe-teacher"), ("student v2 Q6_K", "pipe-student"),
            ("student v2, same run as DPO", "v2-same-run/pipe"), ("**DPO (descriptive)**", "dpo/pipe")]
    rows, comps, summ = [], [], []
    for name, sets in SETS:
        p = d[d["set"].isin(sets)]
        rows.append([name, len(p), *(f"{p[f'{c} R@5'].mean():.2f}" for _, c in cols)])
        summ += [{"set": name, "system": c, **{f"R@{k}": p[f"{c} R@{k}"].mean() for k in (1, 3, 5, 10, 30)}}
                 for c in [c for _, c in cols] + ["v2-same-run/hybrid", "dpo/hybrid"]]
        comps += [{"set": name, **compare(p, "dpo/pipe", b)} for b in ("v2-same-run/pipe", "pipe-student", "pipe-teacher", "pipe-none")]
    to_csv(pd.DataFrame(summ).round(4), "dpo_summary.csv")
    to_csv(pd.DataFrame([{**c, "gained": " ".join(c["gained"]), "lost": " ".join(c["lost"])} for c in comps]).round(4),
           "dpo_comparisons.csv")
    text += ["Test questions, full pipeline, Recall@5. The other systems' results were known before DPO was trained, so this is "
             "**descriptive** and no decision is based on it.", ""]
    text += md(["Set", "n", *(n for n, _ in cols)], rows)
    text += md(["Set", "DPO against", "Gained", "Lost", "Net", "Sign test p"],
               [[c["set"], c["baseline"], ", ".join(c["gained"]) or "-", ", ".join(c["lost"]) or "-", f"{c['net']:+d}",
                 f"{c['sign_test_p']:.3f}"] for c in comps])
    return text


def main():
    setup()
    FIG.mkdir(parents=True, exist_ok=True)
    text = ["# Final stage: DPO and answer evaluation", ""]
    if (paths.DATA / "dpo/summary.json").exists():
        text += dpo_part()
    if (OUT / "judgements.jsonl").exists():
        text += answers_part()
    checks = [("first sheet: the spreadsheet showed only the first lines of the answers", "human_agreement.json"),
              ("second sheet: 20 other answers, shown in full", "human_agreement_2.json")]
    checks = [(n, json.loads((OUT / f).read_text(encoding="utf-8"))) for n, f in checks if (OUT / f).exists()]
    if checks:
        text += ["## Human check of the grader (Correct, 0/1)", ""]
        text += md(["Check", "n", "Agreement", "Cohen's kappa", "Correct: human", "Correct: grader", "Different"],
                   [[n, h["n"], f"{h['agreement']:.2f}", h["cohen_kappa"], h["human_correct"], h["llm_correct"],
                     ", ".join(d["id"] for d in h["different"]) or "-"] for n, h in checks])
    (OUT / "report.md").write_text("\n".join(text), encoding="utf-8", newline="\n")
    print("\n".join(text))


if __name__ == "__main__":
    main()
