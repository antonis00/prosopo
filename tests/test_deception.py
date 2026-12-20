import numpy as np

from prosopo.experimental.deception.evaluate import grouped_cv_evaluation
from prosopo.experimental.deception.features import summarize


def test_summarize_shapes():
    assert summarize(np.random.rand(20, 10)).shape == (60,)
    assert np.isnan(summarize(np.zeros((0, 10)))).all()


def test_no_signal_is_not_significant():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(120, 12))
    y = rng.integers(0, 2, 120)
    groups = np.repeat(np.arange(40), 3)
    r = grouped_cv_evaluation(X, y, groups, n_permutations=50, n_bootstrap=100)
    assert not r["significant_at_0.05"]
    assert "not a reliable indicator" in r["warning"]


def test_real_signal_is_detected():
    rng = np.random.default_rng(0)
    y = np.tile([0, 1], 60)
    X = rng.normal(size=(120, 5)) + y[:, None] * 1.5
    groups = np.repeat(np.arange(40), 3)
    r = grouped_cv_evaluation(X, y, groups, n_permutations=50, n_bootstrap=100)
    assert r["accuracy"] > 0.8
    assert r["significant_at_0.05"]
