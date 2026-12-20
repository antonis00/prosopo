"""Evaluation metrics and reports.

Macro-averaged metrics (``balanced_acc``, ``macro_f1``) average only over the classes that occur
in the ground-truth labels, like :func:`sklearn.metrics.balanced_accuracy_score`. This matters
when an 8-class model is evaluated on 7-class data (e.g. RAF-DB has no contempt): a class that
is predicted but never true would otherwise enter the average as a 0 and understate the score
by a factor 7/8. For macro F1 this equals ``sklearn.metrics.f1_score(average="macro",
labels=<classes present in y_true>)``; sklearn's default also includes classes that are only
predicted. Per-class scores are still reported for every class, with their support.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torchmetrics import MetricCollection
from torchmetrics.classification import (
    MulticlassAccuracy,
    MulticlassCalibrationError,
    MulticlassConfusionMatrix,
    MulticlassF1Score,
)

from prosopo.labels import EXPRESSIONS, expression_probs_to_sentiment
from prosopo.models.losses import ccc


def macro_from_confusion(cm: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(balanced accuracy, macro F1) from a (C, C) confusion matrix with rows = true class,
    averaged over the classes with non-zero support. Returns NaNs if there are no labels."""
    cm = cm.double()
    tp = cm.diagonal()
    support = cm.sum(1)  # true count per class
    predicted = cm.sum(0)
    present = support > 0
    if not present.any():
        nan = torch.tensor(float("nan"), dtype=torch.float64)
        return nan, nan
    recall = tp[present] / support[present]
    denom = support[present] + predicted[present]  # 2TP + FP + FN
    f1 = 2 * tp[present] / denom  # denom > 0 because support > 0
    return recall.mean(), f1.mean()


class _PresentClassMacro(MulticlassConfusionMatrix):
    """Accumulates a confusion matrix; computes a macro metric over ground-truth classes."""

    higher_is_better = True
    _index = 0

    def compute(self) -> torch.Tensor:
        return macro_from_confusion(self.confmat)[self._index].float()


class PresentClassBalancedAccuracy(_PresentClassMacro):
    """Mean per-class recall over classes present in the targets (sklearn semantics)."""

    _index = 0


class PresentClassMacroF1(_PresentClassMacro):
    """Mean per-class F1 over classes present in the targets."""

    _index = 1


def classification_metrics(num_classes: int) -> MetricCollection:
    return MetricCollection(
        {
            "acc": MulticlassAccuracy(num_classes, average="micro"),
            # Mean per-class recall; the headline metric on AffectNet's balanced test set.
            "balanced_acc": PresentClassBalancedAccuracy(num_classes),
            "macro_f1": PresentClassMacroF1(num_classes),
            "ece": MulticlassCalibrationError(num_classes, n_bins=15),
        }
    )


def point_metrics(probs: torch.Tensor, labels: torch.Tensor) -> dict[str, float]:
    """acc, balanced_acc, macro_f1 and ece without bootstrap or per-class detail."""
    return {k: float(v) for k, v in classification_metrics(probs.shape[-1])(probs, labels).items()}


def _confusion_np(preds: np.ndarray, labels: np.ndarray, num_classes: int) -> np.ndarray:
    return np.bincount(labels * num_classes + preds, minlength=num_classes**2).reshape(
        num_classes, num_classes
    )


def full_report(
    probs: torch.Tensor,
    labels: torch.Tensor,
    va_pred: torch.Tensor | None = None,
    va_true: torch.Tensor | None = None,
    n_bootstrap: int = 1000,
    seed: int = 0,
) -> dict:
    """Metrics with 95% bootstrap confidence intervals, per-class scores, confusion matrix."""
    num_classes = probs.shape[-1]
    preds = probs.argmax(-1)
    point = point_metrics(probs, labels)

    rng = np.random.default_rng(seed)
    n = len(labels)
    boot: dict[str, list[float]] = {"acc": [], "macro_f1": []}
    p_np, y_np = preds.numpy().astype(np.int64), labels.numpy().astype(np.int64)
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, n)
        cm_b = _confusion_np(p_np[idx], y_np[idx], num_classes)
        boot["acc"].append(float(np.trace(cm_b) / n))
        boot["macro_f1"].append(float(macro_from_confusion(torch.from_numpy(cm_b))[1]))
    ci = {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in boot.items()}

    per_class_f1 = MulticlassF1Score(num_classes, average=None)(preds, labels)
    per_class_recall = MulticlassAccuracy(num_classes, average=None)(preds, labels)
    cm = MulticlassConfusionMatrix(num_classes)(preds, labels)

    sent_true = expression_probs_to_sentiment(
        torch.nn.functional.one_hot(labels, num_classes).float()
    ).argmax(-1)
    sent_pred = expression_probs_to_sentiment(probs).argmax(-1)

    report = {
        "n": n,
        **point,
        "ci95": ci,
        "per_class": {
            EXPRESSIONS[i]: {
                "f1": float(per_class_f1[i]),
                "recall": float(per_class_recall[i]),
                "support": int((labels == i).sum()),
            }
            for i in range(num_classes)
        },
        "confusion_matrix": cm.tolist(),
        "sentiment_acc": float((sent_true == sent_pred).float().mean()),
    }
    if va_pred is not None and va_true is not None:
        mask = ~torch.isnan(va_true).any(-1)
        if mask.sum() > 1:
            c = ccc(va_pred[mask], va_true[mask])
            rmse = ((va_pred[mask] - va_true[mask]) ** 2).mean(0).sqrt()
            report["valence_ccc"], report["arousal_ccc"] = float(c[0]), float(c[1])
            report["valence_rmse"], report["arousal_rmse"] = float(rmse[0]), float(rmse[1])
    return report


def save_report(report: dict, out_dir: Path, title: str = "") -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(report, indent=2))
    plot_confusion_matrix(
        np.array(report["confusion_matrix"]), out_dir / "confusion_matrix.png", title
    )


def plot_confusion_matrix(cm: np.ndarray, path: Path, title: str = "") -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = EXPRESSIONS[: cm.shape[0]]
    norm = cm / cm.sum(1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(names)), names, rotation=45, ha="right")
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    if title:
        ax.set_title(title)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(
                j,
                i,
                f"{norm[i, j]:.2f}",
                ha="center",
                va="center",
                color="white" if norm[i, j] > 0.5 else "black",
                fontsize=8,
            )
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
