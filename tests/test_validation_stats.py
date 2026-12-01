"""Tests for validation/stats.py (pure math, no I/O)."""


import pytest

from acheron.validation import stats


def test_wilson_known_value():
    lo, hi = stats.wilson_interval(8, 10)
    assert lo == pytest.approx(0.4902, abs=1e-3)
    assert hi == pytest.approx(0.9433, abs=1e-3)


def test_wilson_edges():
    assert stats.wilson_interval(0, 0) is None
    lo, hi = stats.wilson_interval(0, 5)
    assert lo == 0.0 and 0 < hi < 1
    with pytest.raises(ValueError):
        stats.wilson_interval(6, 5)


def test_bootstrap_is_seeded_and_brackets_mean():
    vals = [0, 1, 1, 0, 1, 1, 1, 0, 1, 1]
    a = stats.bootstrap_ci(vals, seed=3)
    assert a == stats.bootstrap_ci(vals, seed=3)
    assert a[0] <= sum(vals) / len(vals) <= a[1]
    assert stats.bootstrap_ci([]) is None


def test_brier():
    assert stats.brier_score([1.0, 0.0], [1, 0]) == 0.0
    assert stats.brier_score([0.5, 0.5], [1, 0]) == 0.25
    assert stats.brier_score([], []) is None
    with pytest.raises(ValueError):
        stats.brier_score([0.1], [1, 0])


def test_reliability_and_tier_ordering():
    rel = stats.reliability_by_group(
        ["high", "high", "low", "low"], [True, True, False, True], [0.9, 0.8, 0.1, 0.2]
    )
    assert rel["high"]["accuracy"] == 1.0
    assert rel["low"]["accuracy"] == 0.5
    assert stats.tier_ordering_holds(rel) is True
    assert stats.tier_ordering_holds({"high": rel["high"]}) is None
    inverted = stats.reliability_by_group(["high", "low"], [False, True], [0.9, 0.1])
    assert stats.tier_ordering_holds(inverted) is False


def test_kappa():
    assert stats.cohens_kappa([True, False, True, False], [True, False, True, False]) == 1.0
    assert stats.cohens_kappa([True, False], [False, True]) == -1.0
    assert stats.cohens_kappa([True, True], [True, True]) is None  # chance agreement 1.0
    assert stats.cohens_kappa([], []) is None


def test_precision_recall():
    assert stats.precision_recall(3, 1, 1) == {"precision": 0.75, "recall": 0.75}
    out = stats.precision_recall(0, 0, 0)
    assert out["precision"] is None and out["recall"] is None
