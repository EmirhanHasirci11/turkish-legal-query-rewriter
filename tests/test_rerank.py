"""Score combination and ordering of the reranking step (tlqr.rerank). No model is loaded."""
import pytest

from tlqr import m3
from tlqr.rerank import concat_query, mean_scores, order_by


def test_order_by_sorts_descending_and_keeps_pool_order_on_ties():
    assert order_by([0.1, 0.9, 0.5], [7, 3, 5]) == [3, 5, 7]
    assert order_by([0.5, 0.9, 0.5], [7, 3, 5]) == [3, 7, 5]


def test_order_by_needs_one_score_per_candidate():
    with pytest.raises(ValueError):
        order_by([0.1], [1, 2])


def test_mean_scores_is_the_equal_weight_mean():
    assert mean_scores([0.2, 1.0], [0.6, 0.0]) == pytest.approx([0.4, 0.5])
    with pytest.raises(ValueError):
        mean_scores([0.1], [0.1, 0.2])


def test_mean_can_reorder_what_the_question_alone_ranks():
    q, r = [0.9, 0.8, 0.1], [0.0, 0.7, 0.9]
    assert order_by(q, [0, 1, 2]) == [0, 1, 2]
    assert order_by(mean_scores(q, r), [0, 1, 2]) == [1, 2, 0]


def test_concat_query():
    assert concat_query("soru?", "yeniden yazım") == "soru? yeniden yazım"


def test_m3_systems_and_experiments():
    systems = m3.systems()
    assert len(systems) == len(set(systems))
    for e in m3.EXPERIMENTS:
        assert e["system"] in systems
    assert {e["id"] for e in m3.EXPERIMENTS} >= {"E-06", "E-07", "E-08", "E-09", "E-10", "E-11-T", "E-11-S"}
    for r in m3.REWRITERS.values():
        assert r["file"].exists()
