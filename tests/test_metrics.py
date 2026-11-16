"""Verbatim-evidence Recall@k."""
import pytest

from tlqr.metrics import facts, recall_at_k

CHUNKS = ["birinci  metin\nveri sorumlusu", "ikinci metin açık rıza", "üçüncü metin"]


def test_evidence_shapes():
    assert facts({"evidence": "a"}) == [["a"]]
    assert facts({"evidence": ["a", "b"]}) == [["a"], ["b"]]
    assert facts({"evidence": [["a", "a2"], "b"]}) == [["a", "a2"], ["b"]]


def test_whitespace_is_normalized():
    assert recall_at_k(CHUNKS, [["metin veri sorumlusu"]], 1) == 1.0


def test_k_cuts_the_ranking():
    assert recall_at_k(CHUNKS, [["açık rıza"]], 1) == 0.0
    assert recall_at_k(CHUNKS, [["açık rıza"]], 2) == 1.0


def test_alternatives_and_partial_credit():
    assert recall_at_k(CHUNKS, [["yok", "açık rıza"]], 3) == 1.0
    assert recall_at_k(CHUNKS, [["açık rıza"], ["yok"]], 3) == pytest.approx(0.5)


def test_evidence_split_across_chunks_does_not_count():
    assert recall_at_k(CHUNKS, [["veri sorumlusu ikinci"]], 3) == 0.0
