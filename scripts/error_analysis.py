"""Error analysis of an M2 run: the questions E-04 misses, and which experiment wins or loses by question type.

Run: python scripts/error_analysis.py --tag v1

Writes into results/m2_<tag>/:
  e04_misses.csv        development questions with E-04 Recall@5 < 1, where the evidence first appears in the
                        E-04 ranking, and which experiments retrieve it in their top 5
  wins_losses.csv       per experiment and question type: questions gained / lost at Recall@5 against E-04
  error_analysis.md     the tables above with question text, Recall@5 by type, best experiment per type
and figures/m2_<tag>/recall5_by_type.png (Recall@5 by question type and experiment).
"""
import argparse
import json

import _bootstrap  # noqa: F401
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from tlqr import plots
from tlqr.chunking import chunk_corpus
from tlqr.data import TYPE_NAMES, load_corpus, load_dev, load_rewrites
from tlqr.experiments import BY_ID, CHUNK_OVERLAP, CHUNK_SIZE, EXPERIMENTS, TOP
from tlqr.metrics import facts, recall_at_k
from tlqr.plots import plt
from tlqr.runinfo import figures_dir, run_dir, write_text

BASE = "E-04"
K = 5
TYPE_ORDER = ["paraphrase", "scenario", "direct", "multi-fact"]
EXP_IDS = [e["id"] for e in EXPERIMENTS]


def first_hit(texts: list[str], fact_list) -> int | None:
    """1-based rank at which the first evidence fact appears, None if not in the ranking."""
    for k in range(1, len(texts) + 1):
        if recall_at_k(texts, fact_list, k) > 0:
            return k
    return None


def full_hit(texts: list[str], fact_list) -> int | None:
    """1-based rank at which all evidence facts have appeared, None if not within the ranking."""
    for k in range(1, len(texts) + 1):
        if recall_at_k(texts, fact_list, k) == 1:
            return k
    return None


def fig_by_type(table: pd.DataFrame, counts: dict, path):
    cmap = LinearSegmentedColormap.from_list("seq_blue", plots.SEQ_BLUE)
    values = table.to_numpy()
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    ax.pcolormesh(values, cmap=cmap, vmin=0, vmax=1, edgecolors=plots.SURFACE, linewidth=2)
    for (i, j), v in np.ndenumerate(values):
        r, g, b, _ = cmap(v)
        dark = 0.2126 * r + 0.7152 * g + 0.0722 * b < 0.5      # luminance of the cell color
        ax.text(j + 0.5, i + 0.5, f"{v:.2f}", ha="center", va="center", fontsize=10,
                color="#ffffff" if dark else plots.TEXT)
    ax.set_xticks(np.arange(len(table.columns)) + 0.5, [e + "\n" + BY_ID[e]["short"] for e in table.columns])
    ax.set_yticks(np.arange(len(table.index)) + 0.5, [f"{t} (n={counts[t]})" for t in table.index])
    ax.invert_yaxis()
    ax.tick_params(length=0)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("Recall@5 by question type (development set)")
    ax.text(0.0, -0.3, "One question is 0.25 to 0.33 of the direct and multi-fact rows; read them as anecdotes.",
            transform=ax.transAxes, color=plots.TEXT_2, fontsize=8.5)
    plots.save(fig, path)


def md_table(df: pd.DataFrame) -> list[str]:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return lines


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", required=True)
    args = parser.parse_args()
    out, figs = run_dir(args.tag), figures_dir(args.tag)
    plots.setup()

    dev = {q["id"]: q for q in load_dev()}
    rewrites = load_rewrites()
    per_q = pd.read_csv(out / "per_question.csv").set_index("id")
    chunks = chunk_corpus(load_corpus(), CHUNK_SIZE, CHUNK_OVERLAP)
    saved = pd.read_csv(out / "chunks.csv")
    if saved[["id", "doc", "words"]].values.tolist() != [[c["id"], c["doc"], len(c["text"].split())] for c in chunks]:
        raise SystemExit(f"the corpus chunks differ from the ones run m2_{args.tag} used ({out}/chunks.csv)")
    rankings = {(r["exp"], r["id"]): r["ranking"] for r in map(json.loads, open(out / "rankings.jsonl", encoding="utf-8"))}
    r5 = per_q[[f"{e} R@{K}" for e in EXP_IDS]].set_axis(EXP_IDS, axis=1)

    # 1. questions E-04 misses at k = 5
    miss_rows = []
    for qid in per_q.index[per_q[f"{BASE} R@{K}"] < 1]:
        q = dev[qid]
        texts = [chunks[i]["text"] for i in rankings[(BASE, qid)]]
        hit, full = first_hit(texts, facts(q)), full_hit(texts, facts(q))
        found_by = [e for e in EXP_IDS if e != BASE and r5.loc[qid, e] == 1]
        none_30 = all(per_q.loc[qid, f"{e} R@{TOP}"] == 0 for e in EXP_IDS)
        miss_rows.append({"id": qid, "type": TYPE_NAMES[q["type"]], "source": q["source"],
                          f"{BASE} R@5": per_q.loc[qid, f"{BASE} R@5"], f"{BASE} R@10": per_q.loc[qid, f"{BASE} R@10"],
                          f"{BASE} R@30": per_q.loc[qid, f"{BASE} R@30"],
                          "first_evidence_rank": hit, "all_evidence_rank": full,
                          "top5_in": ", ".join(found_by) or "none",
                          "missed_by_all_in_top30": none_30, "question": q["question"],
                          "rewrite": rewrites[qid]})
    misses = pd.DataFrame(miss_rows)
    misses.to_csv(out / "e04_misses.csv", index=False, lineterminator="\n")

    # 2. Recall@5 by type
    types = per_q["type"]
    counts = types.value_counts().to_dict()
    by_type = r5.groupby(types).mean().reindex(TYPE_ORDER)
    fig_by_type(by_type, counts, figs / "recall5_by_type.png")

    # 3. wins and losses against E-04, per type
    wl_rows = []
    for e in EXP_IDS:
        if e == BASE:
            continue
        for t in TYPE_ORDER + ["all"]:
            ids = per_q.index if t == "all" else per_q.index[types == t]
            gained = [i for i in ids if r5.loc[i, e] > r5.loc[i, BASE]]
            lost = [i for i in ids if r5.loc[i, e] < r5.loc[i, BASE]]
            wl_rows.append({"exp": e, "type": t, "n": len(ids), "gained": len(gained), "lost": len(lost),
                            "net": len(gained) - len(lost), "gained_ids": " ".join(gained), "lost_ids": " ".join(lost)})
    wl = pd.DataFrame(wl_rows)
    wl.to_csv(out / "wins_losses.csv", index=False, lineterminator="\n")

    # report
    n_miss = len(misses)
    never = misses[misses["missed_by_all_in_top30"]]
    rescued_by_05 = misses[misses["top5_in"].str.contains("E-05")]
    md = [f"# Error analysis (m2_{args.tag})", "",
          f"Recall@{K} on the 50-question development set. One question is 0.02 overall; the direct (n=4) and "
          "multi-fact (n=3) types are too small for conclusions.", "",
          f"## Questions E-04 misses at Recall@{K}", "",
          f"E-04 (BM25 Snowball + e5, RRF) has Recall@{K} < 1 on {n_miss} of 50 questions "
          f"({int((misses[f'{BASE} R@5'] == 0).sum())} with no evidence in the top 5, "
          f"{int(((misses[f'{BASE} R@5'] > 0) & (misses[f'{BASE} R@5'] < 1)).sum())} multi-fact with part of it). "
          f"{int(misses[f'{BASE} R@30'].eq(0).sum())} have no evidence in the E-04 top 30. "
          f"E-05 (with the rewrite) retrieves {len(rescued_by_05)} of them in its top 5. "
          + (f"Not in the top 30 of any experiment: {', '.join(never['id'])}." if len(never) else
           "Every one of them is in the top 30 of at least one experiment."), "",
          "First / all evidence rank: where in the E-04 top 30 the first / every evidence fact appears (- = not in top 30). "
          "Top 5 in: other experiments with Recall@5 = 1 on the question.", ""]
    show = misses.assign(**{c: misses[c].map(lambda v: f"{v:.2f}") for c in (f"{BASE} R@5", f"{BASE} R@10", f"{BASE} R@30")},
                         first_evidence_rank=misses["first_evidence_rank"].map(lambda v: "-" if pd.isna(v) else int(v)),
                         all_evidence_rank=misses["all_evidence_rank"].map(lambda v: "-" if pd.isna(v) else int(v)))
    md += md_table(show[["id", "type", "source", f"{BASE} R@5", f"{BASE} R@10", f"{BASE} R@30",
                         "first_evidence_rank", "all_evidence_rank", "top5_in"]])
    md += ["", "Missed by E-04 per type: " + ", ".join(
        f"{t} {int((misses['type'] == t).sum())}/{counts[t]}" for t in TYPE_ORDER) + ".", "",
        "### Question text (Turkish, from the data) and the cached Gemini rewrite", ""]
    md += [f"- **{r.id}** ({r.type}): {r.question}  \n  rewrite: {r.rewrite}" for r in misses.itertuples()]

    md += ["", f"## Recall@{K} by question type", ""]
    bt = by_type.copy()
    bt.insert(0, "n", [counts[t] for t in TYPE_ORDER])
    bt = pd.concat([bt, pd.DataFrame([{"n": 50, **r5.mean().to_dict()}], index=["all"])])
    bt_show = bt.reset_index(names="type")
    for e in EXP_IDS:
        bt_show[e] = bt_show[e].map(lambda v: f"{v:.2f}")
    bt_show["best"] = [", ".join(e for e in EXP_IDS if np.isclose(bt.loc[t, e], bt.loc[t, EXP_IDS].max()))
                       for t in bt.index]
    md += md_table(bt_show)
    md += ["", "Figure: `figures/m2_" + args.tag + "/recall5_by_type.png`.", "",
           f"## Wins and losses against E-04 at Recall@{K}", "",
           "Gained: questions where the experiment's Recall@5 is higher than E-04's; lost: lower.", ""]
    wl_show = wl.copy()
    wl_show["gained_ids"] = wl_show["gained_ids"].replace("", "-")
    wl_show["lost_ids"] = wl_show["lost_ids"].replace("", "-")
    md += md_table(wl_show)
    write_text(out / "error_analysis.md", "\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
