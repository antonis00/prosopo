"""Losses."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def expression_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    soft: torch.Tensor | None = None,
    label_smoothing: float = 0.1,
    class_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Cross-entropy against soft targets where available (FER+ votes), else smoothed hard labels.

    Soft targets come from crowd votes and already encode annotator ambiguity, so they are not
    smoothed further.
    """
    n = logits.shape[-1]
    target = F.one_hot(labels, n).float() * (1 - label_smoothing) + label_smoothing / n
    if soft is not None:
        has_soft = soft[:, 0] >= 0
        if has_soft.any():
            target = target.clone()
            target[has_soft] = soft[has_soft, :n] / soft[has_soft, :n].sum(-1, keepdim=True)
    log_p = F.log_softmax(logits, dim=-1)
    loss = -(target * log_p)
    if class_weights is not None:
        loss = loss * class_weights.to(loss)
    return loss.sum(-1).mean()


def ccc(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Concordance correlation coefficient per column. Inputs (N, K); returns (K,)."""
    pm, tm = pred.mean(0), target.mean(0)
    pv, tv = pred.var(0, unbiased=False), target.var(0, unbiased=False)
    cov = ((pred - pm) * (target - tm)).mean(0)
    return 2 * cov / (pv + tv + (pm - tm) ** 2 + eps)


def va_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """(1 - CCC) + MSE on samples with valence/arousal labels; zero if none in the batch."""
    mask = ~torch.isnan(target).any(-1)
    if mask.sum() < 2:
        return pred.sum() * 0.0
    p, t = pred[mask], target[mask]
    return (1 - ccc(p, t)).mean() + F.mse_loss(p, t)
