"""The final test, run once (docs/test_v4_rule.md).

  python scripts/run_test_v4.py --check-dev STUDENT_DEV.jsonl   the same code on the development set, against saved numbers
  python scripts/run_test_v4.py                                 test_v4 (seven systems) and the missing test_v3 baselines

The test run needs a clean git tree, results/test_v4/rewrites_{teacher,student_v2_q6k}.jsonl, and no earlier scores. The
test_v3 pipeline numbers are not re-run: they are the saved ones of 2026-10-20 (kvkk-rewriter, commit 977dd14).
"""
import argparse
import sys
from pathlib import Path

import _bootstrap  # noqa: F401
import pandas as pd

from tlqr import paths
from tlqr.chunking import chunk_corpus
from tlqr.corpus import sha256_bytes
from tlqr.data import TYPE_NAMES, load_corpus, load_dev, load_rewrites, read_jsonl
from tlqr.experiments import CHUNK_OVERLAP, CHUNK_SIZE, DEPTH, K_RRF
from tlqr.final_test import BASELINES, SYSTEMS, score_question
from tlqr.metrics import KS
from tlqr.rerank import RERANKER_MODEL, RERANKER_REVISION, Reranker
from tlqr.retrieval import E5_MODEL, E5_REVISION, Retriever
from tlqr.runinfo import check_m3_data, environment, write_json

OUT = paths.RESULTS / "test_v4"
TEST_V4, TEST_V3 = paths.EVAL / "test_v4.jsonl", paths.EVAL / "test_v3.jsonl"
SHA = {TEST_V4: "52e21394310ef2c95c39a748e79c29a591948fa91304629d866756f225285b14",
       TEST_V3: "cc24b16babb581eca6fd7339c9816301f8b4b9112906738762a8b6746ea699f1"}
REF = paths.REFERENCE / "kvkk_rewriter"
SAVED_V3 = REF / "pipeline_v2_test_v3_per_question.csv"
SAVED_NAMES = {"pipe-none": "orig", "pipe-teacher": "teacher", "pipe-student": "llama3.1-8b v2 Q6_K"}


def saved_v3() -> pd.DataFrame:
    s = pd.read_csv(SAVED_V3)
    return pd.DataFrame({"id": s["id"], **{f"{new} R@{k}": s[f"{old} R@{k}"] for new, old in SAVED_NAMES.items() for k in KS}})


def run(questions, systems, tools, rewrites):
    rows, rankings = [], []
    for q in questions:
        row, r = score_question(q, systems, *tools, rewrites)
        rows.append({"id": q["id"], "type": TYPE_NAMES[q["type"]], "doc": q["source"].split(",")[0].strip(),
                     **{k: v for k, v in row.items() if k != "id"}})
        rankings += r
    return pd.DataFrame(rows), rankings


def rewrites_for(path: Path, questions) -> dict[str, str]:
    rows = {r["id"]: r for r in read_jsonl(path)}
    for q in questions:
        if rows.get(q["id"], {}).get("question") != q["question"] or not rows[q["id"]]["rewrite"]:
            sys.exit(f"{path}: no rewrite for {q['id']}, or a different question")
    return {q["id"]: rows[q["id"]]["rewrite"] for q in questions}


def check_dev(tools, student_path):
    dev = load_dev()
    got, _ = run(dev, SYSTEMS, tools, {"teacher": load_rewrites(), "student": rewrites_for(student_path, dev)})
    m3 = pd.read_csv(paths.RESULTS / "m3_v1/per_question.csv")
    q6k = pd.read_csv(REF / "pipeline_v2_q6k_dev_per_question.csv")
    col = next(c[:-4] for c in q6k.columns if "Q6_K" in c and c.endswith(" R@5"))
    want = {**{s: (m3, e) for s, e in BASELINES.items()}, "pipe-none": (m3, "question/pipe"),
            "pipe-teacher": (m3, "teacher/pipe"), "pipe-student": (q6k, col)}
    bad = 0
    for s, (df, name) in want.items():
        df = df.set_index("id").loc[got["id"]]
        diff = sum(int(((got.set_index("id")[f"{s} R@{k}"] - df[f"{name} R@{k}"]).abs() > 1e-9).sum()) for k in KS)
        bad += diff
        print(f"{s:14} R@5 {got[f'{s} R@5'].mean():.2f}  values that differ from the saved run: {diff} of {len(got) * len(KS)}")
    sys.exit(1 if bad else 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-dev", type=Path, metavar="STUDENT_DEV.jsonl")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    check_m3_data()
    if not args.check_dev:
        if (OUT / "per_question.csv").exists():
            sys.exit(f"{OUT}/per_question.csv exists: the final test runs once")
        for p, sha in SHA.items():
            if sha256_bytes(p.read_bytes()) != sha:
                sys.exit(f"{p.name}: sha256 differs from the committed one")
        env = environment(args.device)
        if env["git"]["dirty"] or not env["git"]["commit"]:
            sys.exit("commit the code and the rewrites first (git tree is not clean)")
        v4, v3 = read_jsonl(TEST_V4), read_jsonl(TEST_V3)
        files = {"teacher": OUT / "rewrites_teacher.jsonl", "student": OUT / "rewrites_student_v2_q6k.jsonl"}
        rewrites = {k: rewrites_for(p, v4) for k, p in files.items()}

    chunks = chunk_corpus(load_corpus(), CHUNK_SIZE, CHUNK_OVERLAP)
    retriever = Retriever(chunks, depth=DEPTH, k_rrf=K_RRF, device=args.device)
    tools = (retriever, Reranker(device=args.device), chunks)
    if args.check_dev:
        check_dev(tools, args.check_dev)

    pq4, r4 = run(v4, SYSTEMS, tools, rewrites)
    base3, r3 = run(v3, list(BASELINES), tools, {})
    pq3 = base3.merge(saved_v3(), on="id", validate="one_to_one")
    pool_differs = pq3.loc[(pq3["hybrid R@30"] - pq3["pipe-none R@30"]).abs() > 1e-9, "id"].tolist()
    per_q = pd.concat([pq4.assign(set="test_v4"), pq3.assign(set="test_v3")], ignore_index=True)
    per_q.insert(0, "set", per_q.pop("set"))
    per_q.to_csv(OUT / "per_question.csv", index=False, lineterminator="\n")
    pd.DataFrame([{"set": s, **r} for s, rs in (("test_v4", r4), ("test_v3", r3)) for r in rs]).to_json(
        OUT / "rankings.jsonl", orient="records", lines=True, force_ascii=False)
    write_json(OUT / "run_manifest.json", {
        "rule": "docs/test_v4_rule.md", "environment": env,
        "settings": {"chunk_size": CHUNK_SIZE, "chunk_overlap": CHUNK_OVERLAP, "n_chunks": len(chunks), "rrf_k": K_RRF,
                     "rrf_depth": DEPTH, "e5": [E5_MODEL, E5_REVISION], "reranker": [RERANKER_MODEL, RERANKER_REVISION]},
        "test_v3": {"run_now": list(BASELINES), "saved": {"systems": list(SAVED_NAMES), "date": "2026-10-20",
                    "source": "kvkk-rewriter commit 977dd14, results/pipeline_v2_test_v3_per_question.csv"},
                    "hybrid_R@30_differs_from_saved_pool": pool_differs},
        "sha256": {p.relative_to(paths.ROOT).as_posix(): sha256_bytes(p.read_bytes())
                   for p in (TEST_V4, TEST_V3, SAVED_V3, *files.values())}})
    print(f"saved to {OUT}; test_v3 pool check, differing questions: {pool_differs}")


if __name__ == "__main__":
    main()
