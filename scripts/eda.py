"""Exploratory analysis of the corpus chunks and the question sets.

Run: python scripts/eda.py --tag v1

Figures (figures/m2_<tag>/):
  chunk_lengths.png           chunk length in e5 tokens against the 512-token limit (words are fixed at 192)
  chunks_per_document.png     number of chunks per document
  question_types.png          question types in the development set, and the abstention set size
  question_evidence_overlap.png   word overlap between each development question and its evidence,
                                  without and with Snowball stemming, by question type
Tables (results/m2_<tag>/): eda_chunks.csv, eda_overlap.csv, eda.md (summary statistics).

Word overlap = |Q & E| / |Q|: the share of the question's distinct tokens that also occur in the evidence,
with the BM25 tokenizer (Turkish lowercasing, letters and digits). E is the first alternative of every evidence
fact. No stopword removal. The abstention set has no evidence, so it only appears in the type distribution.
"""
import argparse

import _bootstrap  # noqa: F401
import numpy as np
import pandas as pd

from tlqr import plots
from tlqr.plots import plt
from tlqr.chunking import chunk_corpus
from tlqr.data import TYPE_NAMES, load_abstention, load_corpus, load_dev
from tlqr.experiments import CHUNK_OVERLAP, CHUNK_SIZE
from tlqr.metrics import facts
from tlqr.retrieval import E5_MODEL, E5_REVISION
from tlqr.runinfo import figures_dir, run_dir, write_text
from tlqr.textproc import tokenize

TYPE_ORDER = ["paraphrase", "scenario", "direct", "multi-fact"]
STEMS = {"none": "No stemming", "snowball": "Snowball stemming"}
E5_MAX_TOKENS = 512


def overlap(question: str, evidence: str, stem: str) -> float:
    q = set(tokenize(question, stem))
    e = set(tokenize(evidence, stem))
    return len(q & e) / len(q) if q else 0.0


def e5_token_counts(texts: list[str]) -> list[int]:
    """Length of each chunk in e5 tokens, as the model sees it ("passage: " prefix, special tokens included)."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(E5_MODEL, revision=E5_REVISION)
    return [len(tok("passage: " + t)["input_ids"]) for t in texts]


def fig_chunk_lengths(chunks: pd.DataFrame, path):
    """Word length is fixed by design (all but the last chunk of each document have 192 words), so the
    distribution worth plotting is the length in e5 tokens, against the model's 512-token input limit."""
    full = int((chunks["words"] == CHUNK_SIZE).sum())
    short = chunks[chunks["words"] < CHUNK_SIZE]
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    bins = np.arange(0, E5_MAX_TOKENS + 21, 20)
    ax.hist(chunks["e5_tokens"], bins=bins, color=plots.SERIES[0], edgecolor=plots.SURFACE, linewidth=2)
    ax.axvline(E5_MAX_TOKENS, color=plots.TEXT_2, linestyle="--", linewidth=1.2)
    ax.text(E5_MAX_TOKENS - 6, ax.get_ylim()[1] * 0.95, f"e5 input limit\n{E5_MAX_TOKENS} tokens", ha="right",
            va="top", color=plots.TEXT_2, fontsize=9)
    ax.set_xlabel("Chunk length (e5 tokens, with the 'passage: ' prefix)")
    ax.set_ylabel("Chunks")
    over = int((chunks["e5_tokens"] > E5_MAX_TOKENS).sum())
    ax.set_title(f"Chunk length: {full} of {len(chunks)} chunks have {CHUNK_SIZE} words; "
                 f"{'none' if not over else over} over {E5_MAX_TOKENS} tokens (max {chunks['e5_tokens'].max()})")
    ax.text(0.0, -0.24, f"The {len(short)} shorter chunks ({', '.join(map(str, sorted(short['words'])))} words) "
            "are the last chunk of each document.", transform=ax.transAxes, color=plots.TEXT_2, fontsize=8.5)
    ax.grid(axis="x", visible=False)
    plots.save(fig, path)


def fig_chunks_per_doc(chunks: pd.DataFrame, path):
    counts = chunks.groupby("doc").size().sort_values()
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.barh(counts.index, counts.values, color=plots.SERIES[0], height=0.6)
    for y, v in enumerate(counts.values):
        ax.text(v + 0.8, y, str(v), va="center", color=plots.TEXT_2, fontsize=9)
    ax.set_xlabel("Chunks")
    ax.set_title(f"Chunks per document ({len(chunks)} in total)")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, counts.max() * 1.12)
    plots.save(fig, path)


def fig_question_types(dev_types: pd.Series, n_abstention: int, path):
    labels = TYPE_ORDER + ["abstention set"]
    values = [int((dev_types == t).sum()) for t in TYPE_ORDER] + [n_abstention]
    colors = [plots.SERIES[0]] * len(TYPE_ORDER) + [plots.NEUTRAL]
    fig, ax = plt.subplots(figsize=(7, 3.2))
    y = np.arange(len(labels))[::-1]
    ax.barh(y, values, color=colors, height=0.6)
    for yi, v in zip(y, values):
        ax.text(v + 0.3, yi, str(v), va="center", color=plots.TEXT_2, fontsize=9)
    ax.set_yticks(y, [f"{lab} (dev)" if lab in TYPE_ORDER else "abstention (separate set)" for lab in labels])
    ax.set_xlabel("Questions")
    ax.set_title(f"Question types: {len(dev_types)} development questions, {n_abstention} abstention questions")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, max(values) * 1.12)
    plots.save(fig, path)


def fig_overlap(ov: pd.DataFrame, path):
    fig, ax = plt.subplots(figsize=(7.5, 4))
    rng = np.random.default_rng(42)  # jitter only
    offsets = {"none": -0.17, "snowball": 0.17}
    for s_i, (stem, label) in enumerate(STEMS.items()):
        color = plots.SERIES[s_i]
        for t_i, t in enumerate(TYPE_ORDER):
            vals = ov.loc[ov["type"] == t, f"overlap_{stem}"].to_numpy()
            x = t_i + offsets[stem] + rng.uniform(-0.06, 0.06, len(vals))
            ax.scatter(x, vals, s=22, color=color, alpha=0.75, edgecolors=plots.SURFACE, linewidths=1,
                       label=label if t_i == 0 else None, zorder=3)
            ax.hlines(vals.mean(), t_i + offsets[stem] - 0.12, t_i + offsets[stem] + 0.12, color=plots.TEXT,
                      linewidth=2, zorder=4)
    ax.set_xticks(range(len(TYPE_ORDER)),
                  [f"{t}\n(n={int((ov['type'] == t).sum())})" for t in TYPE_ORDER])
    ax.set_ylim(-0.03, 1.03)
    ax.set_ylabel("Share of question words in the evidence")
    means = {s: ov[f"overlap_{s}"].mean() for s in STEMS}
    ax.set_title(f"Question-evidence word overlap (mean {means['none']:.2f} without, "
                 f"{means['snowball']:.2f} with stemming)")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right", ncols=2, fontsize=9, handletextpad=0.3)
    ax.text(0.0, -0.2, "Each dot is one question; black bars are type means.", transform=ax.transAxes,
            color=plots.TEXT_2, fontsize=8.5)
    plots.save(fig, path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", required=True)
    args = parser.parse_args()
    out, figs = run_dir(args.tag), figures_dir(args.tag)
    out.mkdir(parents=True, exist_ok=True)
    plots.setup()

    chunks = pd.DataFrame(chunk_corpus(load_corpus(), CHUNK_SIZE, CHUNK_OVERLAP))
    chunks["words"] = chunks["text"].str.split().str.len()
    chunks["e5_tokens"] = e5_token_counts(chunks["text"].tolist())
    chunks[["id", "doc", "words", "e5_tokens"]].to_csv(out / "eda_chunks.csv", index=False, lineterminator="\n")

    dev, abst = load_dev(), load_abstention()
    rows = []
    for q in dev:
        evidence = " ".join(alts[0] for alts in facts(q))
        rows.append({"id": q["id"], "type": TYPE_NAMES[q["type"]],
                     "question_words": len(q["question"].split()), "evidence_words": len(evidence.split()),
                     **{f"overlap_{s}": overlap(q["question"], evidence, s) for s in STEMS}})
    ov = pd.DataFrame(rows)
    ov.round(4).to_csv(out / "eda_overlap.csv", index=False, lineterminator="\n")

    fig_chunk_lengths(chunks, figs / "chunk_lengths.png")
    fig_chunks_per_doc(chunks, figs / "chunks_per_document.png")
    fig_question_types(ov["type"], len(abst), figs / "question_types.png")
    fig_overlap(ov, figs / "question_evidence_overlap.png")

    per_doc = chunks.groupby("doc").agg(chunks=("id", "size"), words=("words", "sum"))
    by_type = ov.groupby("type").agg(n=("id", "size"), overlap_none=("overlap_none", "mean"),
                                     overlap_snowball=("overlap_snowball", "mean")).reindex(TYPE_ORDER)
    zero = {s: int((ov[f"overlap_{s}"] == 0).sum()) for s in STEMS}
    abst_words = [len(q["question"].split()) for q in abst]
    md = [f"# Exploratory analysis (m2_{args.tag})", "",
          "## Chunks", "",
          f"- {len(chunks)} chunks of at most {CHUNK_SIZE} words with {CHUNK_OVERLAP}-word overlap, cut per document.",
          f"- Length: median {chunks.words.median():.0f}, min {chunks.words.min()}, "
          f"{int((chunks.words == CHUNK_SIZE).sum())} chunks have the full {CHUNK_SIZE} words.",
          f"- Length in e5 tokens: median {chunks.e5_tokens.median():.0f}, max {chunks.e5_tokens.max()}; "
          f"{int((chunks.e5_tokens > E5_MAX_TOKENS).sum())} chunks exceed the {E5_MAX_TOKENS}-token input limit, "
          "so the dense model sees every chunk in full.", "",
          "| Document | Chunks | Words in chunks (with overlap) |", "|---|---|---|"]
    md += [f"| {d} | {r.chunks} | {r.words} |" for d, r in per_doc.sort_values("chunks", ascending=False).iterrows()]
    md += ["", "## Questions", "",
           f"- Development set: {len(dev)} questions; question length median "
           f"{ov.question_words.median():.0f} words (range {ov.question_words.min()}-{ov.question_words.max()}); "
           f"evidence length median {ov.evidence_words.median():.0f} words.",
           f"- Abstention set: {len(abst)} questions, median length {np.median(abst_words):.0f} words.", "",
           "## Question-evidence word overlap (development set)", "",
           "Share of a question's distinct tokens that occur in its evidence (first alternative of each fact).", "",
           "| Type | n | Mean overlap, no stemming | Mean overlap, Snowball |", "|---|---|---|---|"]
    md += [f"| {t} | {int(r.n)} | {r.overlap_none:.2f} | {r.overlap_snowball:.2f} |" for t, r in by_type.iterrows()]
    md += [f"| all | {len(ov)} | {ov.overlap_none.mean():.2f} | {ov.overlap_snowball.mean():.2f} |", "",
           f"Questions with no shared token: {zero['none']} without stemming, {zero['snowball']} with Snowball."]
    write_text(out / "eda.md", "\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
