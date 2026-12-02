import math

import pytest

from casmi.metrics import mean_and_se, mrr_at_k, paired_gain, reciprocal_rank


def test_reciprocal_rank_positions():
    ranked = ["A", "B", "C"]
    assert reciprocal_rank(ranked, "A") == 1.0
    assert reciprocal_rank(ranked, "C") == pytest.approx(1 / 3)
    assert reciprocal_rank(ranked, "Z") == 0.0


def test_cutoff_at_k():
    ranked = [f"K{i}" for i in range(30)]
    assert reciprocal_rank(ranked, "K24", k=25) == pytest.approx(1 / 25)
    assert reciprocal_rank(ranked, "K25", k=25) == 0.0


def test_mrr_hand_example():
    # Truth at ranks 1, 2 and missing: (1 + 0.5 + 0) / 3
    rankings = [["A", "B"], ["X", "B"], ["X", "Y"]]
    truths = ["A", "B", "C"]
    assert mrr_at_k(rankings, truths) == pytest.approx(0.5)


def test_mrr_input_checks():
    with pytest.raises(ValueError):
        mrr_at_k([["A"]], ["A", "B"])
    with pytest.raises(ValueError):
        mrr_at_k([], [])


def test_mean_and_se():
    mean, se = mean_and_se([1.0, 2.0, 3.0, 4.0])
    assert mean == pytest.approx(2.5)
    assert se == pytest.approx(math.sqrt(5 / 3) / 2)


def test_paired_gain_counts():
    new = [1.0, 0.5, 0.0, 1.0]
    base = [0.5, 0.5, 1.0, 0.25]
    out = paired_gain(new, base)
    assert out["gain"] == pytest.approx((0.5 + 0 - 1.0 + 0.75) / 4)
    assert out["better"] == 2
    assert out["worse"] == 1
