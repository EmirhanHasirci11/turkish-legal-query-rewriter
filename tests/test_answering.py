import csv
import json
import sys
from pathlib import Path

import pytest

from tlqr.answering import NO_INFO, labelled_chunks, only_no_info, prompt_file, says_no_info
from tlqr.data import load_corpus

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


def test_no_info():
    assert only_no_info(NO_INFO + "\n") and says_no_info(NO_INFO)
    mixed = "Genel hüküm şudur. " + NO_INFO
    assert says_no_info(mixed) and not only_no_info(mixed)


def test_prompt_and_labels():
    p = prompt_file("answer_system_v1.txt")
    assert p.startswith("Sen KVKK") and NO_INFO in p and "{" not in p
    try:
        texts = load_corpus()
    except FileNotFoundError:
        pytest.skip("corpus text not built")
    c = labelled_chunks(texts, 192, 48)
    assert len(c) == 153 and any("Madde 12" in x["sections"] for x in c)


def test_same_as_kvkk_rag():
    src = ROOT.parent / "kvkk-rag/results/answers_v4.jsonl"
    if not src.exists():
        pytest.skip("kvkk-rag is not next to this repository")
    chunks = {c["text"]: c for c in labelled_chunks(load_corpus(), 192, 48)}
    for line in src.read_text(encoding="utf-8").splitlines():
        for r in json.loads(line)["retrieved"]:
            c = chunks[r["text"]]
            assert (c["doc"], c["section"], c["sections"]) == (r["doc"], r["section"], r["sections"])


def test_human_agreement(tmp_path, monkeypatch):
    import human_agreement as h
    dump = lambda n, rows: (tmp_path / n).write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")  # noqa: E731
    dump("answers.jsonl", [{"key": str(i), "id": f"q{i}", "answer": f"a {i}\nb"} for i in range(4)])
    dump("judgements.jsonl", [{"key": str(i), "correct": int(i < 2)} for i in range(3)])    # 3: only "no information"
    with open(tmp_path / "human_check.csv", "w", encoding="cp1254", newline="") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["no", "id", "soru", "kanit", "cevap", "puan"])
        for i, s in enumerate((1, 0, 0, 0)):
            w.writerow([i + 1, f"q{i}", "ş", "ğ", f"a {i}\nb", s])
    monkeypatch.setattr(h, "OUT", tmp_path)
    h.main()
    r = json.loads((tmp_path / "human_agreement.json").read_text())
    assert r["agreement"] == 0.75 and r["cohen_kappa"] == 0.5 and [d["id"] for d in r["different"]] == ["q1"]
