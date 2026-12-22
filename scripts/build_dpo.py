"""DPO data, step 2: exclusion, ranks and pairs from the samples (docs/dpo_rule.md). No LLM call.

Run: python scripts/build_dpo.py [--pool-only]
Reads data/dpo/samples_v2_q6k.jsonl; the guide chunk texts are read from kvkk-rewriter (data/chunks_v3.jsonl).
Writes data/dpo/pool.jsonl (texts, git-ignored), ranks.jsonl, pairs.jsonl and summary.json.
"""
import argparse
import json
import statistics
import sys

import _bootstrap  # noqa: F401

from tlqr import paths
from tlqr.chunking import chunk_corpus
from tlqr.data import load_corpus, read_jsonl
from tlqr.dpo import (CHOSEN_MAX, REJECTED_MIN, SourceRanker, allowed_as_chosen, answers, make_pairs, new_number,
                      tr_lower)
from tlqr.experiments import CHUNK_OVERLAP, CHUNK_SIZE, DEPTH, K_RRF
from tlqr.metrics import facts, norm
from tlqr.retrieval import Retriever
from tlqr.runinfo import write_json

D = paths.DATA / "dpo"
COSINE_MAX, SHARED_WORDS, MIN_PAIRS, N = 0.8846, 8, 200, 8


def dump(path, rows):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8", newline="\n")


def build_pool(train_pairs):
    guide = {c["chunk_id"]: c for c in read_jsonl(paths.ROOT.parent / "kvkk-rewriter/data/chunks_v3.jsonl")}
    count, pool = {}, []
    for c in chunk_corpus(load_corpus(), CHUNK_SIZE, CHUNK_OVERLAP):
        n = count[c["doc"]] = count.get(c["doc"], -1) + 1
        pool.append({"chunk_id": f"c{c['id']:03d}", "doc": c["doc"], "n": n, "text": c["text"]})
    used = {p["chunk_id"] for p in train_pairs}
    for c in pool:
        if c["chunk_id"] in used:
            assert norm(c["text"]) == norm(guide[c["chunk_id"]]["text"]), c["chunk_id"]
    pool += [{"chunk_id": i, "doc": guide[i]["doc"], "n": int(i.split("-")[1]), "text": guide[i]["text"]}
             for i in sorted(used) if guide[i]["source"] == "gen"]
    assert used <= {c["chunk_id"] for c in pool}
    return pool


def grams(text):
    w = tr_lower(norm(text)).split()
    return {tuple(w[i:i + SHARED_WORDS]) for i in range(len(w) - SHARED_WORDS + 1)}


def close_chunks(model, pool, used):
    """Source chunk id -> reason, for chunks too close to the evidence of the 50 test questions."""
    ev = [a for f in ("test_v3", "test_v4") for q in read_jsonl(paths.EVAL / f"{f}.jsonl") for alts in facts(q) for a in alts]
    eg = set().union(*(grams(a) for a in ev))
    src = [c for c in pool if c["chunk_id"] in used]
    enc = lambda xs: model.encode(["passage: " + x for x in xs], normalize_embeddings=True, batch_size=16,  # noqa: E731
                                  show_progress_bar=False)
    cos = (enc([c["text"] for c in src]) @ enc(ev).T).max(1)
    out = {}
    for c, s in zip(src, cos):
        if grams(c["text"]) & eg:
            out[c["chunk_id"]] = "8-word sequence"
        elif s >= COSINE_MAX:
            out[c["chunk_id"]] = f"cosine {s:.4f}"
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool-only", action="store_true")
    ap.add_argument("--device")
    args = ap.parse_args()
    pairs = read_jsonl(paths.DATA / "train/pairs_v2.jsonl")
    pool = build_pool(pairs)
    D.mkdir(exist_ok=True)
    dump(D / "pool.jsonl", pool)
    print(f"pool: {len(pool)} chunks")
    if args.pool_only:
        return
    if (D / "pairs.jsonl").exists():
        sys.exit("data/dpo/pairs.jsonl exists; never overwritten")
    train = [p for p in pairs if p["split"] == "train"]
    by_q = {}
    for s in read_jsonl(D / "samples_v2_q6k.jsonl"):
        by_q.setdefault(s["qid"], []).append(s)
    missing = [p["qid"] for p in train if len(by_q.get(p["qid"], [])) != N]
    if missing:
        sys.exit(f"{len(missing)} questions do not have {N} samples")

    retriever = Retriever([{"id": i, **c} for i, c in enumerate(pool)], depth=DEPTH, k_rrf=K_RRF, device=args.device)
    ranker = SourceRanker(retriever, pool)
    close = close_chunks(retriever.model, pool, {p["chunk_id"] for p in train})
    kept = [p for p in train if p["chunk_id"] not in close]
    print(f"dropped {len(train) - len(kept)} questions from {len(close)} chunks close to test evidence", flush=True)

    rows = []
    for n, p in enumerate(kept, 1):
        base = ranker.rank(p["chunk_id"], p["question"], None)[0]
        ss = []
        for s in sorted(by_q[p["qid"]], key=lambda s: s["k"]):
            rank, found = ranker.rank(p["chunk_id"], p["question"], s["rewrite"])
            ss.append({**s, "rank": rank, "found": found})
        rows.append({"qid": p["qid"], "chunk_id": p["chunk_id"], "question": p["question"], "rank_no_rewrite": base,
                     "samples": ss})
        if n % 200 == 0:
            print(f"{n}/{len(kept)}", flush=True)
    dump(D / "ranks.jsonl", [{"qid": r["qid"], "rank_no_rewrite": r["rank_no_rewrite"],
                              "ranks": [s["rank"] for s in r["samples"]], "found": [s["found"] for s in r["samples"]],
                              "allowed": [allowed_as_chosen(r["question"], s) for s in r["samples"]]} for r in rows])

    def build(relaxed):
        return [{"qid": r["qid"], "chunk_id": r["chunk_id"], "question": r["question"], "chosen": c["rewrite"],
                 "rejected": j["rewrite"], "chosen_rank": c["rank"], "rejected_rank": j["rank"],
                 "chosen_k": c["k"], "rejected_k": j["k"]}
                for r in rows for c, j in make_pairs(r["question"], r["samples"], relaxed)]
    strict = build(False)
    out, relaxed = strict, False
    if len(strict) < MIN_PAIRS:
        out, relaxed = build(True), True
    ok = len(out) >= MIN_PAIRS
    dump(D / "pairs.jsonl", out)
    S = [(r, s) for r in rows for s in r["samples"]]
    words = lambda k: round(statistics.mean(len(p[k].split()) for p in out), 1) if out else None  # noqa: E731
    write_json(D / "summary.json", {
        "train_questions": len(train), "dropped_questions": len(train) - len(kept), "dropped_chunks": close,
        "kept_questions": len(kept), "samples": len(S), "pool_chunks": len(pool),
        "source_in_top5": {"no_rewrite": sum(r["rank_no_rewrite"] <= CHOSEN_MAX for r in rows) / len(rows),
                           "samples": sum(s["found"] and s["rank"] <= CHOSEN_MAX for _, s in S) / len(S)},
        "samples_rank_over_10": sum(not s["found"] or s["rank"] > REJECTED_MIN for _, s in S) / len(S),
        "not_allowed_as_chosen": {"new_number": sum(new_number(r["question"], s["rewrite"]) for r, s in S),
                                  "answers": sum(answers(s["rewrite"]) for _, s in S),
                                  "truncated": sum(s["truncated"] for _, s in S)},
        "pairs_strict": len(strict), "relaxed": relaxed, "pairs": len(out),
        "questions_with_pairs": len({p["qid"] for p in out}), "mean_words": {"chosen": words("chosen"),
                                                                              "rejected": words("rejected")},
        "train_dpo": ok})
    print((D / "summary.json").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
