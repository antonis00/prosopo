import os
import time

import numpy as np
import pytest

from prosopo.experimental.deception.evaluate import (
    cluster_bootstrap,
    encode_labels,
    features_cache_key,
    grouped_cv_evaluation,
    permute_labels,
)
from prosopo.experimental.deception.features import summarize


def test_summarize_shapes():
    assert summarize(np.random.rand(20, 10), 10).shape == (60,)
    empty = summarize(np.zeros((0, 10)), 10)
    assert empty.shape == (60,) and np.isnan(empty).all()
    # A clip with no detected face can come back as a shapeless empty array.
    shapeless = summarize(np.asarray([], dtype=np.float32), 10)
    assert shapeless.shape == (60,) and np.isnan(shapeless).all()
    with pytest.raises(ValueError):
        summarize(np.random.rand(5, 9), 10)


def test_encode_labels_positive_is_deceptive():
    assert encode_labels(np.array(["Deceptive", "truthful", "lie", "truth"])).tolist() == [
        1,
        0,
        1,
        0,
    ]
    assert encode_labels(np.array([1, 0, 1])).tolist() == [1, 0, 1]
    for bad in (np.array(["true", "false"]), np.array(["decptive"]), np.array([0, 2])):
        with pytest.raises(ValueError):
            encode_labels(bad)


def test_permutation_is_subject_level_when_subjects_have_one_label():
    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(10), [1, 2, 3, 4, 5, 1, 2, 3, 4, 5])
    y = (groups % 2).astype(int)
    seen = set()
    for _ in range(50):
        yp = permute_labels(y, groups, rng)
        for g in np.unique(groups):
            assert len(set(yp[groups == g])) == 1  # a subject's clips stay together
        seen.add(tuple(yp))
    assert len(seen) > 1
    # mixed-label subjects -> global permutation (label counts preserved)
    y2 = np.tile([0, 1], len(groups) // 2 + 1)[: len(groups)]
    yp = permute_labels(y2, groups, rng)
    assert sorted(yp) == sorted(y2)


def test_cluster_bootstrap_resamples_subjects():
    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(4), 5)
    y = np.zeros(20, int)
    pred = np.repeat([0, 0, 0, 1], 5)  # subject 3 always wrong
    accs = cluster_bootstrap(y, pred, groups, 500, rng)
    # Accuracies move in steps of whole subjects (multiples of 1/4 when sizes are equal).
    assert set(np.round(np.array(accs) * 4, 6)) <= {0.0, 1.0, 2.0, 3.0, 4.0}


def test_no_signal_is_not_significant():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(120, 12))
    y = rng.integers(0, 2, 120)
    groups = np.repeat(np.arange(40), 3)
    r = grouped_cv_evaluation(X, y, groups, n_permutations=50, n_bootstrap=100)
    assert not r["significant_at_0.05"]
    assert r["permutation_scheme"] == "global"
    assert "not a reliable indicator" in r["warning"]


def test_real_signal_is_detected():
    rng = np.random.default_rng(0)
    y = np.tile([0, 1], 60)
    X = rng.normal(size=(120, 5)) + y[:, None] * 1.5
    groups = np.repeat(np.arange(40), 3)
    r = grouped_cv_evaluation(X, y, groups, n_permutations=50, n_bootstrap=100)
    assert r["accuracy"] > 0.8
    assert r["significant_at_0.05"]


def test_subject_identity_confound_is_not_significant():
    """Each subject is only truthful or only deceptive, and features identify the subject but
    carry no deception signal. Grouped folds + subject-level permutations must not call this
    significant."""
    rng = np.random.default_rng(1)
    n_subj, per = 24, 5
    groups = np.repeat(np.arange(n_subj), per)
    y_subj = rng.permutation(np.tile(["truthful", "deceptive"], n_subj // 2))
    y = y_subj[groups]
    X = rng.normal(size=(n_subj, 8))[groups] + rng.normal(scale=0.1, size=(n_subj * per, 8))
    r = grouped_cv_evaluation(X, y, groups, n_permutations=60, n_bootstrap=100)
    assert r["permutation_scheme"] == "subject-level"
    assert not r["significant_at_0.05"]
    assert r["positive_class"].startswith("deceptive")


def test_features_cache_key_changes_with_checkpoint_and_clips(tmp_path):
    ck = tmp_path / "a.ckpt"
    ck.write_bytes(b"x")
    k1 = features_cache_key(ck, ["a.mp4", "b.mp4"], 5.0)
    assert k1 == features_cache_key(ck, ["a.mp4", "b.mp4"], 5.0)
    assert k1 != features_cache_key(ck, ["a.mp4"], 5.0)
    assert k1 != features_cache_key(ck, ["a.mp4", "b.mp4"], 2.0)
    t = time.time() + 10
    os.utime(ck, (t, t))
    assert k1 != features_cache_key(ck, ["a.mp4", "b.mp4"], 5.0)
