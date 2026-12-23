"""Agreement between the filled-in results/final_v1/human_check.csv (column puan: 0 or 1 = Correct) and the LLM grader.

Run: python scripts/human_agreement.py [NAME]     default human_check: human_check.csv -> human_agreement.json;
     human_check_2: human_check_2.csv -> human_agreement_2.json (docs/final_decisions.md, 18)
"""
import csv
import io
import sys

import _bootstrap  # noqa: F401

from tlqr import paths
from tlqr.data import read_jsonl
from tlqr.runinfo import write_json

OUT = paths.RESULTS / "final_v1"


def kappa(pairs):
    n = len(pairs)
    po = sum(a == b for a, b in pairs) / n
    a1, b1 = sum(a for a, _ in pairs) / n, sum(b for _, b in pairs) / n
    pe = a1 * b1 + (1 - a1) * (1 - b1)
    return None if pe == 1 else (po - pe) / (1 - pe)


def read_check(path):
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("cp1254")    # Excel's Turkish "CSV"
    first = text.splitlines()[0]
    return list(csv.DictReader(io.StringIO(text, newline=""), delimiter=";" if first.count(";") > first.count(",") else ","))


def main(name="human_check"):
    norm = lambda s: " ".join(s.split())  # noqa: E731
    judged = {r["key"]: r["correct"] for r in read_jsonl(OUT / "judgements.jsonl")}
    llm = {(r["id"], norm(r["answer"])): judged.get(r["key"], 0) for r in read_jsonl(OUT / "answers.jsonl")}
    rows = read_check(OUT / f"{name}.csv")
    empty = [r["no"] for r in rows if (r["puan"] or "").strip() not in ("0", "1")]
    if empty:
        sys.exit(f"puan must be 0 or 1; missing or different in rows: {', '.join(empty)}")
    pairs, differ = [], []
    for r in rows:
        key = (r["id"], norm(r["cevap"]))
        if key not in llm:
            sys.exit(f"row {r['no']}: the answer text was changed, it matches no saved answer")
        pairs.append((int(r["puan"]), llm[key]))
        if pairs[-1][0] != pairs[-1][1]:
            differ.append({"no": r["no"], "id": r["id"], "human": pairs[-1][0], "llm": pairs[-1][1]})
    k = kappa(pairs)
    res = {"n": len(pairs), "agreement": sum(a == b for a, b in pairs) / len(pairs),
           "cohen_kappa": None if k is None else round(k, 3), "human_correct": sum(a for a, _ in pairs),
           "llm_correct": sum(b for _, b in pairs), "different": differ}
    write_json(OUT / f"{name.replace('check', 'agreement')}.json", res)
    print(res)


if __name__ == "__main__":
    main(*sys.argv[1:2])
