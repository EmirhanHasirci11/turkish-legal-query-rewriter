import pandas as pd

from tlqr.final_test import compare, sign_test, verdict


def test_sign_test():
    assert sign_test(0, 0) == 1.0
    assert sign_test(3, 0) == 0.25
    assert sign_test(0, 4) == 0.125
    assert sign_test(6, 0) == 0.03125
    assert sign_test(2, 2) == 1.0


def test_rule_boundary():
    assert [verdict(n) for n in (-4, -3, 0, 3, 4)] == ["worse", "noise", "noise", "noise", "better"]


def test_compare():
    d = pd.DataFrame({"id": ["a", "b", "c"], "x R@5": [1.0, 0.0, 1.0], "y R@5": [0.0, 1.0, 1.0]})
    c = compare(d, "x", "y")
    assert (c["gained"], c["lost"], c["net"]) == (["a"], ["b"], 0)
