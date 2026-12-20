"""QA: metric correctness against scikit-learn / reference implementations on random data."""

from __future__ import annotations

import itertools

import numpy as np
import pytest
import torch
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    recall_score,
)

from prosopo.labels import EXPRESSIONS, expression_probs_to_sentiment
from prosopo.metrics import classification_metrics, full_report
from prosopo.models.losses import ccc, expression_loss


def _random(n: int, c: int, seed: int, temp: float = 2.0):
    g = torch.Generator().manual_seed(seed)
    labels = torch.randint(0, c, (n,), generator=g)
    # Correlate probs with labels so metrics are not all ~1/C.
    logits = torch.randn(n, c, generator=g) * temp
    logits[torch.arange(n), labels] += 1.5
    return logits.softmax(-1), labels


def _ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    conf, pred = probs.max(1), probs.argmax(1)
    correct = (pred == labels).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in itertools.pairwise(edges):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return ece


@pytest.mark.parametrize("c", [7, 8])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_point_metrics_match_sklearn(c, seed):
    probs, labels = _random(500, c, seed)
    y, p = labels.numpy(), probs.argmax(-1).numpy()
    assert set(y) == set(range(c))
    r = full_report(probs, labels, n_bootstrap=20)
    assert r["n"] == 500
    assert r["acc"] == pytest.approx(accuracy_score(y, p), abs=1e-6)
    assert r["balanced_acc"] == pytest.approx(balanced_accuracy_score(y, p), abs=1e-6)
    assert r["macro_f1"] == pytest.approx(f1_score(y, p, average="macro"), abs=1e-6)
    assert r["ece"] == pytest.approx(_ece(probs.numpy(), y), abs=1e-5)
    np.testing.assert_array_equal(
        np.array(r["confusion_matrix"]), confusion_matrix(y, p, labels=range(c))
    )
    f1s = f1_score(y, p, average=None, labels=range(c), zero_division=0)
    recs = recall_score(y, p, average=None, labels=range(c), zero_division=0)
    assert list(r["per_class"]) == list(EXPRESSIONS[:c])
    for i, name in enumerate(EXPRESSIONS[:c]):
        assert r["per_class"][name]["f1"] == pytest.approx(f1s[i], abs=1e-6)
        assert r["per_class"][name]["recall"] == pytest.approx(recs[i], abs=1e-6)
        assert r["per_class"][name]["support"] == int((y == i).sum())


def test_sentiment_acc_matches_manual():
    probs, labels = _random(300, 8, 5)
    r = full_report(probs, labels, n_bootstrap=5)
    st = expression_probs_to_sentiment(torch.eye(8))[labels].argmax(-1)
    sp = expression_probs_to_sentiment(probs).argmax(-1)
    assert r["sentiment_acc"] == pytest.approx(float((st == sp).float().mean()))


def test_bootstrap_ci_contains_point_and_is_seeded():
    probs, labels = _random(400, 7, 3)
    a = full_report(probs, labels, n_bootstrap=200, seed=1)
    b = full_report(probs, labels, n_bootstrap=200, seed=1)
    assert a["ci95"] == b["ci95"]
    for k in ("acc", "macro_f1"):
        lo, hi = a["ci95"][k]
        assert lo <= a[k] <= hi
        assert hi - lo < 0.2


def test_bootstrap_ci_matches_sklearn_resampling():
    probs, labels = _random(200, 7, 4)
    y, p = labels.numpy(), probs.argmax(-1).numpy()
    r = full_report(probs, labels, n_bootstrap=100, seed=9)
    rng = np.random.default_rng(9)
    accs = []
    for _ in range(100):
        idx = rng.integers(0, len(y), len(y))
        accs.append(accuracy_score(y[idx], p[idx]))
    assert r["ci95"]["acc"] == pytest.approx([np.percentile(accs, 2.5), np.percentile(accs, 97.5)])


def test_va_metrics_match_numpy():
    g = torch.Generator().manual_seed(0)
    probs, labels = _random(100, 8, 0)
    va_true = torch.rand(100, 2, generator=g) * 2 - 1
    va_pred = (va_true + 0.3 * torch.randn(100, 2, generator=g)).clamp(-1, 1)
    va_true[:10] = float("nan")
    r = full_report(probs, labels, va_pred, va_true, n_bootstrap=5)
    t, p = va_true[10:].numpy().astype(np.float64), va_pred[10:].numpy().astype(np.float64)
    for j, k in enumerate(("valence", "arousal")):
        ref = (
            2
            * np.cov(p[:, j], t[:, j], bias=True)[0, 1]
            / (p[:, j].var() + t[:, j].var() + (p[:, j].mean() - t[:, j].mean()) ** 2)
        )
        assert r[f"{k}_ccc"] == pytest.approx(ref, abs=1e-5)
        assert r[f"{k}_rmse"] == pytest.approx(np.sqrt(((p[:, j] - t[:, j]) ** 2).mean()), abs=1e-5)


def test_va_metrics_absent_when_all_nan():
    probs, labels = _random(50, 8, 0)
    r = full_report(
        probs, labels, torch.zeros(50, 2), torch.full((50, 2), float("nan")), n_bootstrap=5
    )
    assert "valence_ccc" not in r


def test_ccc_properties():
    x = torch.randn(200, 2, dtype=torch.float64)
    x = x - x.mean(0)  # perfect anti-concordance requires equal (zero) means
    assert torch.allclose(ccc(x, -x), -torch.ones(2, dtype=torch.float64), atol=1e-6)
    # CCC penalises bias, unlike Pearson correlation.
    assert (ccc(x + 1.0, x) < 0.9).all()


def test_expression_loss_matches_torch_cross_entropy():
    g = torch.Generator().manual_seed(0)
    logits = torch.randn(16, 7, generator=g)
    labels = torch.randint(0, 7, (16,), generator=g)
    ours = expression_loss(logits, labels, None, label_smoothing=0.1)
    ref = torch.nn.functional.cross_entropy(logits, labels, label_smoothing=0.1)
    assert ours == pytest.approx(float(ref), abs=1e-6)


def test_expression_loss_soft_targets_truncated_for_seven_classes():
    logits = torch.zeros(1, 7)
    soft = torch.tensor([[0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5]])  # half the mass on contempt
    loss = expression_loss(logits, torch.tensor([1]), soft, 0.0)
    # Remaining mass is renormalised onto the 7 classes: target is one-hot on "happy".
    assert loss == pytest.approx(float(np.log(7)), abs=1e-6)


def test_balanced_acc_ignores_classes_absent_from_ground_truth():
    probs, labels = _random(500, 8, 0, temp=3.0)
    keep = labels < 7  # 7-class ground truth, 8-class model
    probs, labels = probs[keep], labels[keep]
    y, p = labels.numpy(), probs.argmax(-1).numpy()
    assert 7 in set(p)
    r = full_report(probs, labels, n_bootstrap=5)
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref = balanced_accuracy_score(y, p)
    assert r["balanced_acc"] == pytest.approx(ref, abs=1e-6)
    # Bootstrap and validation-time metrics follow the same rule.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref_f1 = f1_score(y, p, average="macro", labels=sorted(set(y)))
    assert r["macro_f1"] == pytest.approx(ref_f1, abs=1e-6)
    lo, hi = r["ci95"]["macro_f1"]
    assert lo <= ref_f1 + 0.05 and hi >= ref_f1 - 0.05
    m = classification_metrics(8)
    for chunk in torch.split(torch.arange(len(labels)), 64):  # batched, like validation
        m.update(probs[chunk], labels[chunk])
    out = m.compute()
    assert float(out["balanced_acc"]) == pytest.approx(ref, abs=1e-6)
    assert float(out["macro_f1"]) == pytest.approx(ref_f1, abs=1e-6)
