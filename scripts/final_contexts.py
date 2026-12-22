"""The top-5 chunks of the three pipelines on the 50 test questions -> results/final_v1/contexts.jsonl (chunk ids).

test_v4: read from results/test_v4/rankings.jsonl. test_v3: its rankings were not saved on 2026-10-20, so they are
recomputed from the saved rewrites, and every Recall@k must equal the saved value. No LLM call.
"""
import json
import sys

import _bootstrap  # noqa: F401
import pandas as pd
from run_test_v4 import REF, TEST_V3, TEST_V4, rewrites_for, run, saved_v3

from tlqr import paths
from tlqr.answering import SYSTEMS, TOP_K
from tlqr.chunking import chunk_corpus
from tlqr.data import load_corpus, read_jsonl
from tlqr.experiments import CHUNK_OVERLAP, CHUNK_SIZE, DEPTH, K_RRF
from tlqr.metrics import KS
from tlqr.rerank import Reranker
from tlqr.retrieval import Retriever

OUT = paths.RESULTS / "final_v1/contexts.jsonl"


def main():
    if OUT.exists():
        sys.exit(f"{OUT} exists")
    v3 = read_jsonl(TEST_V3)
    chunks = chunk_corpus(load_corpus(), CHUNK_SIZE, CHUNK_OVERLAP)
    tools = (Retriever(chunks, depth=DEPTH, k_rrf=K_RRF), Reranker(), chunks)
    rewrites = {"teacher": rewrites_for(REF / "rewrites_teacher_test_v3.jsonl", v3),
                "student": rewrites_for(REF / "rewrites_v2_q6k_test_v3.jsonl", v3)}
    got, r3 = run(v3, list(SYSTEMS), tools, rewrites)
    saved = saved_v3().set_index("id").loc[got["id"]]
    cols = [f"{s} R@{k}" for s in SYSTEMS for k in KS]
    differs = int(((got.set_index("id")[cols] - saved[cols]).abs() > 1e-9).sum().sum())
    print(f"test_v3: {differs} of {len(cols) * len(v3)} recall values differ from the saved run")
    if differs:
        sys.exit("the recomputed test_v3 rankings are not the saved run")
    r4 = pd.read_json(paths.RESULTS / "test_v4/rankings.jsonl", lines=True)
    r4 = r4[(r4["set"] == "test_v4") & r4["system"].isin(SYSTEMS)]
    rows = [{"set": "test_v4", "id": r.id, "system": r.system, "chunks": list(r.ranking)[:TOP_K]} for r in r4.itertuples()]
    rows += [{"set": "test_v3", "id": r["id"], "system": r["system"], "chunks": r["ranking"][:TOP_K]} for r in r3]
    assert len(rows) == 150 and len(read_jsonl(TEST_V4)) == 30
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8", newline="\n")
    print(f"{len(rows)} contexts, {len({(r['id'], tuple(r['chunks'])) for r in rows})} distinct requests")


if __name__ == "__main__":
    main()
