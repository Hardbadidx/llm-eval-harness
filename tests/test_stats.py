import pytest

from evalharness.stats import bootstrap_ci, detection_metrics, pass_rates_by_category


def test_bootstrap_contains_mean_and_is_deterministic():
    vals = [1.0] * 30 + [0.0] * 10
    a = bootstrap_ci(vals, n_boot=1000, seed=1)
    b = bootstrap_ci(vals, n_boot=1000, seed=1)
    assert a == b
    mean, lo, hi = a
    assert mean == 0.75 and lo <= mean <= hi and 0.5 < lo < hi < 1.0


def test_bootstrap_degenerate_and_empty():
    assert bootstrap_ci([1.0] * 10) == (1.0, 1.0, 1.0)
    with pytest.raises(ValueError):
        bootstrap_ci([])


def test_bootstrap_interval_narrows_with_more_data():
    small = bootstrap_ci([1.0, 0.0] * 10, n_boot=1000)
    big = bootstrap_ci([1.0, 0.0] * 200, n_boot=1000)
    assert (big[2] - big[1]) < (small[2] - small[1])


def test_pass_rates_by_category():
    rows = [{"category": "a", "passed": True}, {"category": "a", "passed": False},
            {"category": "b", "passed": True}]
    r = pass_rates_by_category(rows, n_boot=200)
    assert list(r) == ["a", "b", "ALL"]
    assert r["a"]["pass_rate"] == 0.5 and r["ALL"]["n"] == 3


def test_detection_metrics():
    rows = [
        {"planted_flaw": "x", "passed": False},  # caught
        {"planted_flaw": "x", "passed": True},   # missed
        {"planted_flaw": None, "passed": True},  # clean ok
        {"planted_flaw": None, "passed": False}, # false alarm
    ]
    d = detection_metrics(rows)
    assert d["detection_rate"] == 0.5 and d["false_alarm_rate"] == 0.5 and d["precision"] == 0.5
    assert d["by_flaw"]["x"] == {"n": 2, "detected": 1, "detection_rate": 0.5}
