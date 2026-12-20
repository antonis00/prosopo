"""Evaluation metrics and reports."""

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


def classification_metrics(num_classes: int) -> MetricCollection:
    return MetricCollection(
        {
            "acc": MulticlassAccuracy(num_classes, average="micro"),
            # Mean per-class recall; the headline metric on AffectNet's balanced test set.
            "balanced_acc": MulticlassAccuracy(num_classes, average="macro"),
            "macro_f1": MulticlassF1Score(num_classes, average="macro"),
            "ece": MulticlassCalibrationError(num_classes, n_bins=15),
        }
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
    metrics = classification_metrics(num_classes)
    point = {k: float(v) for k, v in metrics(probs, labels).items()}

    rng = np.random.default_rng(seed)
    n = len(labels)
    boot: dict[str, list[float]] = {"acc": [], "macro_f1": []}
    acc_fn = MulticlassAccuracy(num_classes, average="micro")
    f1_fn = MulticlassF1Score(num_classes, average="macro")
    for _ in range(n_bootstrap):
        idx = torch.from_numpy(rng.integers(0, n, n))
        boot["acc"].append(float(acc_fn(preds[idx], labels[idx])))
        boot["macro_f1"].append(float(f1_fn(preds[idx], labels[idx])))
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
