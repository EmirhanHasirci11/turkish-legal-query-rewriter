"""M3 error and bias analysis, and the M3 figures.

Run: python scripts/error_analysis_m3.py --tag v1

Reads results/m3_<tag>/ (per_question.csv, by_type.csv, summary.csv, rewrites.csv) and the training records.
Writes into results/m3_<tag>/:
  wins_losses.csv          students against the teacher at R@5 and R@10, per question type (E-08, E-09 vs E-05; E-10 vs E-06)
  doc_recall.csv           Recall@5 per evidence document and system
  rewrite_quality.csv      per rewriter: length, answer-like rewrites, added numbers / durations / article numbers
  rewrite_flags.csv        every rewrite with its flags (for checking the rules by hand)
  missing_terms.csv        questions a student loses against the teacher: evidence terms the teacher's rewrite has
                           and the student's does not
  error_analysis_m3.md     all of the above, readable
and the figures into figures/m3_<tag>/.
"""
import argparse
import json

import _bootstrap  # noqa: F401
import numpy as np
import pandas as pd

from tlqr import m3, paths
from tlqr.data import load_dev
from tlqr.metrics import facts
from tlqr.plots import GRID, NEUTRAL, SEQ_BLUE, SERIES, TEXT, TEXT_2, plt, save, setup
from tlqr.rewrite_analysis import analyse
from tlqr.runinfo import figures_dir, run_dir, write_text
from tlqr.textproc import tokenize

TOL = 1e-9
TYPES = ["paraphrase", "scenario", "direct", "multi-fact"]
# (student system, teacher system, label)
VERSUS = [("v1-llama/fuse", "teacher/fuse", "E-08 vs E-05 (fuse, student v1)"),
          ("v2-llama/fuse", "teacher/fuse", "E-09 vs E-05 (fuse, student v2)"),
          ("v2-llama/pipe", "teacher/pipe", "E-10 vs E-06 (full pipeline, student v2)")]
# for the missing-term examples also the v1 student in the full pipeline (kvkk-rewriter gate 6)
VERSUS_TERMS = VERSUS + [("v1-llama/pipe", "teacher/pipe", "student v1 full pipeline vs E-06")]
GENERIC = {"kişis", "veril", "veriy", "veris", "verin", "ilgil", "yerin", "hukuk", "kapsa"}
MAIN = [("E-04", "question/hybrid"), ("E-05", "teacher/fuse"), ("E-06", "teacher/pipe"), ("E-09", "v2-llama/fuse"),
        ("E-10", "v2-llama/pipe")]
DOC_SYSTEMS = MAIN + [("E-11-T", "teacher/mean"), ("E-11-S", "v2-llama/mean")]
QUALITY = ["teacher", "zs-llama", "v1-llama", "v2-llama", "zs-qwen", "v1-qwen", "zs-kumru", "v1-kumru"]
DOC_SHORT = {"kvkk_kanun_6698": "Law 6698", "yonetmelik_silme_yok_etme_anonim": "Erasure regulation",
             "teblig_aydinlatma": "Notice communiqué", "rehber_veri_guvenligi": "Data security guide",
             "rehber_ozel_nitelikli": "Special categories guide"}
STOP = {"ve", "ile", "için", "veya", "bir", "bu", "olarak", "kapsamında", "hangi", "gibi", "olan", "nelerdir",
        "nedir", "mıdır", "midir", "durum", "halinde", "hâlinde", "göre", "ilişkin", "dair", "yönelik", "tarafından",
        "gerekli", "gerek", "olup", "ise", "da", "de", "ki", "şekilde", "üzere", "kadar", "her", "dolayı"}


def md(df: pd.DataFrame) -> list[str]:
    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(f"{v:.2f}" if isinstance(v, float) else str(v) for v in r) + " |"
              for r in df.itertuples(index=False)]
    return lines


def stems(text: str) -> dict[str, str]:
    """5-letter prefix -> first surface word, for content words of 5+ letters. A prefix matches Turkish word forms
    that Snowball keeps apart ("maskelenmesi" / "maskeleme"); very general words of the domain are left out."""
    out = {}
    for surface, stem in zip(tokenize(text, "none"), tokenize(text, "prefix5")):
        if len(surface) >= 5 and surface not in STOP and not surface.isdigit() and stem not in GENERIC:
            out.setdefault(stem, surface)
    return out


def wins_losses(per_q: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for student, teacher, label in VERSUS:
        for k in (5, 10):
            d = per_q[f"{student} R@{k}"] - per_q[f"{teacher} R@{k}"]
            for t in TYPES + ["all"]:
                m = per_q["type"].eq(t) if t != "all" else pd.Series(True, index=per_q.index)
                rows.append({"comparison": label, "k": k, "type": t, "n": int(m.sum()),
                             "gained": int((d[m] > TOL).sum()), "lost": int((d[m] < -TOL).sum()),
                             "net_recall": round(float(d[m].sum()), 2),
                             "gained_ids": " ".join(per_q.loc[m & (d > TOL), "id"]),
                             "lost_ids": " ".join(per_q.loc[m & (d < -TOL), "id"])})
    return pd.DataFrame(rows)


def doc_recall(per_q: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for doc, g in per_q.groupby("doc"):
        rows.append({"doc": doc, "document": DOC_SHORT.get(doc, doc), "n": len(g),
                     **{eid: g[f"{s} R@5"].mean() for eid, s in DOC_SYSTEMS}})
    return pd.DataFrame(rows).sort_values("n", ascending=False)


def rewrite_quality(rw: pd.DataFrame, dev: list[dict]):
    flags, rows = [], []
    for r in rw.itertuples(index=False):
        for key in QUALITY:
            a = analyse(r.question, getattr(r, key.replace("-", "_")))
            flags.append({"rewriter": key, "id": r.id, "type": r.type, "question": r.question,
                          "rewrite": getattr(r, key.replace("-", "_")), **a,
                          "numbers_added": " ".join(a["numbers_added"]), "duration_added": " ".join(a["duration_added"]),
                          "article_added": " ".join(a["article_added"])})
    flags = pd.DataFrame(flags)
    for key in QUALITY:
        f = flags[flags.rewriter == key]
        rows.append({"rewriter": key, "label": m3.REWRITERS[key]["label"], "n": len(f),
                     "median chars": int(f.chars.median()), "median words": int(f.words.median()),
                     "max chars": int(f.chars.max()),
                     "answer-like": int(f.answer_like.sum()), "echoes the prompt": int(f.echoes_prompt.sum()),
                     "adds a number": int(f.numbers_added.ne("").sum()),
                     "adds a duration": int(f.duration_added.ne("").sum()),
                     "adds an article no.": int(f.article_added.ne("").sum()),
                     "adds '6698'": int(f.law_number_added.sum())})
    return pd.DataFrame(rows), flags


def missing_terms(per_q: pd.DataFrame, rw: pd.DataFrame, dev: list[dict]) -> pd.DataFrame:
    by_id = {q["id"]: q for q in dev}
    rwi = rw.set_index("id")
    rows = []
    pq = per_q.set_index("id")
    for student, teacher, label in VERSUS_TERMS:
        skey = m3.split(student)[0]
        d5 = pq[f"{student} R@5"] - pq[f"{teacher} R@5"]
        d10 = pq[f"{student} R@10"] - pq[f"{teacher} R@10"]
        for qid in d5[(d5 < -TOL) | (d10 < -TOL)].index:
            q = by_id[qid]
            ev = " ".join(alt for alts in facts(q) for alt in alts)
            t_rw, s_rw = rwi.loc[qid, "teacher"], rwi.loc[qid, skey.replace("-", "_")]
            ev_st, t_st, s_st, q_st = stems(ev), stems(t_rw), stems(s_rw), stems(q["question"])
            missing = [t_st[s] for s in t_st if s in ev_st and s not in s_st and s not in q_st]
            student_only = [s_st[s] for s in s_st if s in ev_st and s not in t_st and s not in q_st]
            rows.append({"comparison": label, "id": qid, "lost_at": "R@5" if d5[qid] < -TOL else "R@10",
                         "type": rwi.loc[qid, "type"], "question": q["question"],
                         "teacher_rewrite": t_rw, "student_rewrite": s_rw,
                         "evidence_terms_only_teacher": ", ".join(missing),
                         "evidence_terms_only_student": ", ".join(student_only)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- figures
def fig_recall_at_k(summary, out):
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ks = [1, 3, 5, 10, 30]
    for (eid, s), color in zip(MAIN, SERIES):
        y = [summary.loc[s, f"R@{k}"] for k in ks]
        ax.plot(range(len(ks)), y, color=color, lw=2, marker="o", ms=4, label=eid)
    ax.set_xticks(range(len(ks)), [f"R@{k}" for k in ks])
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("Recall (dev, 50 questions)")
    ax.set_title("Recall@k: question alone, teacher and student v2, with and without the reranker")
    ax.legend(ncol=5, loc="lower right", fontsize=8)
    save(fig, out / "recall_at_k.png")


def fig_by_type(by_type, per_q, out):
    bt = by_type.set_index(["system", "type"])
    n = per_q.groupby("type").size()
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    w = 0.16
    for j, ((eid, s), color) in enumerate(zip(MAIN, SERIES)):
        x = np.arange(len(TYPES)) + (j - 2) * w
        ax.bar(x, [bt.loc[(s, t), "R@5"] for t in TYPES], width=w - 0.02, color=color, label=eid)
    ax.set_xticks(range(len(TYPES)), [f"{t}\n(n={n[t]})" for t in TYPES])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Recall@5 (dev)")
    ax.set_title("Recall@5 by question type (direct and multi-fact are too small to read alone)")
    ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=8)
    save(fig, out / "recall5_by_type.png")


def fig_wins_losses(wl, out):
    sub = wl[(wl.k == 5) & (wl.type != "all")]
    comps = list(dict.fromkeys(sub.comparison))
    fig, axes = plt.subplots(1, len(comps), figsize=(9.6, 3.2), sharey=True)
    for ax, comp in zip(axes, comps):
        s = sub[sub.comparison == comp].set_index("type").loc[TYPES]
        y = np.arange(len(TYPES))
        ax.barh(y, s.gained, color=SERIES[2], height=0.6, label="gained")
        ax.barh(y, -s.lost, color=SERIES[1], height=0.6, label="lost")
        for yi, g, lo in zip(y, s.gained, s.lost):
            if g:
                ax.text(g + 0.1, yi, str(g), va="center", fontsize=8, color=TEXT_2)
            if lo:
                ax.text(-lo - 0.1, yi, str(lo), va="center", ha="right", fontsize=8, color=TEXT_2)
        ax.axvline(0, color=TEXT_2, lw=0.8)
        ax.set_yticks(y, TYPES)
        ax.set_xlim(-5, 5)
        ax.set_xticks(range(-4, 5, 2), [str(abs(v)) for v in range(-4, 5, 2)])
        ax.set_title(comp, fontsize=9)
        ax.set_xlabel("questions lost | gained at R@5")
    axes[0].invert_yaxis()
    axes[-1].legend(loc="lower right", fontsize=8)
    fig.suptitle("Students against the teacher, per question type (R@5)", x=0.01, y=1.04, ha="left",
                 fontweight="bold", fontsize=11)
    save(fig, out / "wins_losses_by_type.png")


def heatmap(ax, values, rows, cols, fmt="{:.2f}", vmax=1.0):
    cmap = plt.matplotlib.colors.LinearSegmentedColormap.from_list("seq", ["#f2f7fd"] + SEQ_BLUE)
    ax.imshow(values, cmap=cmap, vmin=0, vmax=vmax, aspect="auto")
    for i in range(len(rows)):
        for j in range(len(cols)):
            v = values[i][j]
            ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=8,
                    color="white" if v / vmax > 0.6 else TEXT)
    ax.set_xticks(range(len(cols)), cols)
    ax.set_yticks(range(len(rows)), rows)
    ax.grid(False)
    # 2px surface gap between cells
    ax.set_xticks(np.arange(-0.5, len(cols)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(rows)), minor=True)
    ax.grid(which="minor", color=plt.rcParams["axes.facecolor"], linewidth=2)
    ax.tick_params(which="minor", length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)


def fig_doc_recall(dr, out):
    cols = [e for e, _ in DOC_SYSTEMS]
    fig, ax = plt.subplots(figsize=(7.2, 2.8))
    heatmap(ax, dr[cols].to_numpy(), [f"{d} (n={n})" for d, n in zip(dr.document, dr.n)], cols)
    ax.set_title("Recall@5 per evidence document (dev)")
    save(fig, out / "doc_recall.png")


def fig_rewrite_length(flags, out):
    fig, ax = plt.subplots(figsize=(7.6, 3.4))
    data = [flags[flags.rewriter == k].chars.to_numpy() for k in QUALITY]
    bp = ax.boxplot(data, orientation="vertical", patch_artist=True, widths=0.55, showfliers=True,
                    medianprops={"color": TEXT, "lw": 1.5}, flierprops={"marker": "o", "ms": 3, "mfc": NEUTRAL,
                                                                         "mec": NEUTRAL})
    for i, patch in enumerate(bp["boxes"]):
        patch.set_facecolor(SERIES[0] if QUALITY[i] == "teacher" else "#dfe9f6")
        patch.set_edgecolor(SERIES[0])
    for el in ("whiskers", "caps"):
        for line in bp[el]:
            line.set_color(TEXT_2)
    ax.set_xticks(range(1, len(QUALITY) + 1), [m3.REWRITERS[k]["label"].replace(" ", "\n", 1) for k in QUALITY],
                  fontsize=8)
    ax.set_ylabel("rewrite length (characters)")
    ax.set_title("Rewrite length per rewriter (dev, 50 rewrites each; teacher filled)")
    save(fig, out / "rewrite_length.png")


def fig_rewrite_flags(q, out):
    cols = ["answer-like", "echoes the prompt", "adds a number", "adds a duration", "adds an article no.", "adds '6698'"]
    fig, ax = plt.subplots(figsize=(8.2, 3.6))
    heatmap(ax, q[cols].to_numpy(), list(q.label), [c.replace(" a ", " a\n").replace(" an ", " an\n") for c in cols],
            fmt="{:.0f}", vmax=50)
    ax.set_title("Rewrites that break the prompt's rules (count of 50, rule-based flags)")
    save(fig, out / "rewrite_flags.png")


def fig_val_loss(out):
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    runs = [("qlora_v1_kumru-2b", "Kumru-2B v1"), ("qlora_v1_qwen3-4b", "Qwen3-4B v1"),
            ("qlora_v1_llama3.1-8b", "Llama-3.1-8B v1"), ("qlora_v2_llama3.1-8b", "Llama-3.1-8B v2")]
    for (name, label), color in zip(runs, SERIES):
        rec = json.loads((paths.ROOT / f"training/records/train_record_{name}.json").read_text(encoding="utf-8"))
        v = rec["val_loss"]
        ax.plot(range(len(v)), v, color=color, lw=2, marker="o", ms=4, label=label)
        used = rec.get("best_epoch", len(v) - 1)
        ax.plot([used], [v[used]], marker="o", ms=9, mfc="none", mec=color, mew=1.5)
        ax.annotate(label, (len(v) - 1, v[-1]), xytext=(6, 0), textcoords="offset points", va="center",
                    fontsize=8, color=TEXT_2)
    ax.set_xticks(range(4), ["before", "epoch 1", "epoch 2", "epoch 3"])
    ax.set_xlim(-0.2, 3.9)
    ax.set_ylabel("validation loss (val split)")
    ax.set_title("QLoRA validation loss; ring = adapter used (v1 last epoch, v2 best)")
    ax.legend(fontsize=8, loc="upper right")
    save(fig, out / "val_loss.png")


def fig_train_loss(out):
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    runs = [("qlora_v1_llama3.1-8b", "Llama-3.1-8B v1"), ("qlora_v2_llama3.1-8b", "Llama-3.1-8B v2")]
    for (name, label), color in zip(runs, [SERIES[2], SERIES[3]]):
        rec = json.loads((paths.ROOT / f"training/records/train_record_{name}.json").read_text(encoding="utf-8"))
        t = np.array(rec["train_loss"])
        x = np.arange(1, len(t) + 1) / (len(t) / rec["config"]["epochs"])
        smooth = pd.Series(t).rolling(10, min_periods=1).mean()
        ax.plot(x, t, color=color, lw=0.6, alpha=0.35)
        ax.plot(x, smooth, color=color, lw=2, label=f"{label} (10-step mean)")
    ax.set_xlabel("epoch")
    ax.set_ylabel("training loss")
    ax.set_title("QLoRA training loss per optimizer step (Llama-3.1-8B)")
    ax.legend(fontsize=8)
    save(fig, out / "train_loss.png")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", required=True)
    args = parser.parse_args()
    out, fig_out = run_dir(args.tag, "m3"), figures_dir(args.tag, "m3")
    per_q = pd.read_csv(out / "per_question.csv")
    summary = pd.read_csv(out / "summary.csv").set_index("system")
    by_type = pd.read_csv(out / "by_type.csv")
    rw = pd.read_csv(out / "rewrites.csv")
    rw.columns = [c.replace("-", "_") for c in rw.columns]
    dev = load_dev()

    wl = wins_losses(per_q)
    dr = doc_recall(per_q)
    quality, flags = rewrite_quality(rw, dev)
    mt = missing_terms(per_q, rw, dev)
    for name, df in (("wins_losses", wl), ("doc_recall", dr.round(4)), ("rewrite_quality", quality),
                     ("rewrite_flags", flags), ("missing_terms", mt)):
        df.to_csv(out / f"{name}.csv", index=False, lineterminator="\n")

    setup()
    fig_recall_at_k(summary, fig_out)
    fig_by_type(by_type, per_q, fig_out)
    fig_wins_losses(wl, fig_out)
    fig_doc_recall(dr, fig_out)
    fig_rewrite_length(flags, fig_out)
    fig_rewrite_flags(quality, fig_out)
    fig_val_loss(fig_out)
    fig_train_loss(fig_out)

    lines = [f"# M3 error and bias analysis (run m3_{args.tag})", "",
             "Development set, 50 questions; one question is 0.02 of a mean. Types: paraphrase 21, scenario 22, "
             "direct 4, multi-fact 3 (direct and multi-fact are too small to read alone).", "",
             "## Students against the teacher, per question type", "",
             "A question is gained (lost) when the student's Recall@k is higher (lower) than the teacher's at the same "
             "stage. net = sum of the per-question differences (multi-fact questions count fractions).", ""]
    for label in dict.fromkeys(wl.comparison):
        for k in (5, 10):
            s = wl[(wl.comparison == label) & (wl.k == k)][["type", "n", "gained", "lost", "net_recall", "gained_ids",
                                                             "lost_ids"]]
            lines += [f"**{label}, R@{k}**", ""] + md(s) + [""]
    lines += ["## Recall@5 per evidence document", "",
              "Questions grouped by the document their evidence is in.", ""] + md(dr.drop(columns="doc")) + [""]
    lines += ["## Rewrite quality", "",
              "Rule-based flags (`tlqr/rewrite_analysis.py`), counts out of 50 rewrites. *answer-like*: a statement "
              "instead of a question or search phrase (no question mark or interrogative, ends in a finite predicate); "
              "*echoes the prompt*: repeats a sentence of the rewrite prompt; *adds a number / duration / article no.*: not "
              "in the question (list markers such as '1.' are not numbers; '6698', the Law's number, counted separately). Every flagged rewrite is in `rewrite_flags.csv` and listed below for checking by hand.", ""]
    lines += md(quality.drop(columns="rewriter")) + [""]
    for key in ("teacher", "zs-llama", "v1-llama", "v2-llama"):
        f = flags[(flags.rewriter == key) & (flags.answer_like | flags.echoes_prompt | flags.numbers_added.ne("")
                                            | flags.duration_added.ne("") | flags.article_added.ne(""))]
        lines += [f"### Flagged: {m3.REWRITERS[key]['label']} ({len(f)})", ""]
        if f.empty:
            lines += ["None.", ""]
            continue
        lines += ["| id | flags | rewrite |", "|---|---|---|"]
        for r in f.itertuples(index=False):
            fl = ", ".join(x for x in (
                "answer-like" if r.answer_like else "", "echoes the prompt" if r.echoes_prompt else "",
                f"number {r.numbers_added}" if r.numbers_added else "",
                f"duration {r.duration_added}" if r.duration_added else "",
                f"article {r.article_added}" if r.article_added else "") if x)
            lines.append(f"| {r.id} | {fl} | {r.rewrite} |")
        lines.append("")
    lines += ["## Questions the student loses: evidence terms the teacher's rewrite names and the student's does not", "",
              "Questions the student loses at R@5 or R@10. Content words (5+ letters, matched by their first five "
              "letters; the domain's most general words such as kişisel / veri / ilgili left out) that are in the "
              "evidence sentence and in the teacher's rewrite but in neither the student's rewrite nor the question, "
              "and the other way round. A heuristic: a missing word is not always the reason for the loss.", ""]
    for label in dict.fromkeys(mt.comparison):
        s = mt[mt.comparison == label]
        lines += [f"**{label}** ({len(s)} questions lost at R@5 or R@10)", "",
                  "| id | lost at | type | question | teacher rewrite | student rewrite | only in teacher's rewrite | only in student's |",
                  "|---|---|---|---|---|---|---|---|"]
        lines += [f"| {r.id} | {r.lost_at} | {r.type} | {r.question} | {r.teacher_rewrite} | {r.student_rewrite} | "
                  f"{r.evidence_terms_only_teacher or '-'} | {r.evidence_terms_only_student or '-'} |"
                  for r in s.itertuples(index=False)]
        lines.append("")
    write_text(out / "error_analysis_m3.md", "\n".join(lines) + "\n")
    print("\n".join(lines[:60]))
    print(f"figures: {fig_out.relative_to(paths.ROOT).as_posix()}")


if __name__ == "__main__":
    main()
