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
    """Concordance correlation coefficient per column. Inputs (N, K); returns (K,).

    Computed in at least float32 with autocast disabled (float64 inputs stay float64): with
    bf16 activations the means, variances and covariance lose most of their precision, and
    ``eps`` is below bf16 resolution."""
    with torch.autocast(device_type=pred.device.type, enabled=False):
        return _ccc(_at_least_fp32(pred), _at_least_fp32(target), eps)


def _at_least_fp32(x: torch.Tensor) -> torch.Tensor:
    return x.to(torch.promote_types(x.dtype, torch.float32))


def _ccc(pred: torch.Tensor, target: torch.Tensor, eps: float) -> torch.Tensor:
    pm, tm = pred.mean(0), target.mean(0)
    pv, tv = pred.var(0, unbiased=False), target.var(0, unbiased=False)
    cov = ((pred - pm) * (target - tm)).mean(0)
    return 2 * cov / (pv + tv + (pm - tm) ** 2 + eps)


def va_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """(1 - CCC) + MSE on samples with valence/arousal labels; zero if none in the batch.
    Computed in float32 regardless of autocast."""
    mask = ~torch.isnan(target).any(-1)
    if mask.sum() < 2:
        return pred.float().sum() * 0.0
    with torch.autocast(device_type=pred.device.type, enabled=False):
        p, t = _at_least_fp32(pred[mask]), _at_least_fp32(target[mask])
        return (1 - _ccc(p, t, 1e-8)).mean() + F.mse_loss(p, t)
