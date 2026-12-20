"""Training callbacks."""

from __future__ import annotations

from typing import Any

import torch
from lightning.pytorch.callbacks import WeightAveraging


def ema_decay_at(decay: float, num_updates: int, warmup: bool = True) -> float:
    """EMA decay after ``num_updates`` previous updates. With ``warmup`` the decay ramps up as
    ``(1 + n) / (10 + n)`` until it reaches ``decay`` (the "num_updates" schedule of TF's
    ExponentialMovingAverage), so early in training the average is not dominated by the
    initial weights (with a fixed 0.9998 the randomly initialised heads would still hold ~37%
    of the average after 5000 steps)."""
    if not warmup:
        return decay
    return min(decay, (1.0 + num_updates) / (10.0 + num_updates))


class EMAWithWarmup(WeightAveraging):
    """Exponential moving average of the weights, updated after every optimizer step.

    Built on Lightning's :class:`~lightning.pytorch.callbacks.WeightAveraging` (the base of
    ``EMAWeightAveraging``, which has no decay warm-up), so it inherits its behaviour:

    * validation runs on the EMA weights (they are swapped in for each validation epoch), so
      the monitored metric, early stopping and best-checkpoint selection all see EMA weights;
    * every checkpoint stores the EMA weights under ``state_dict`` (what
      ``load_from_checkpoint`` and :func:`prosopo.evaluate.load_module` read) and the raw
      training weights under ``current_model_state`` for resuming;
    * at the end of training the EMA weights are copied into the module.

    Integer buffers (BatchNorm's ``num_batches_tracked``) are copied, not averaged.
    """

    def __init__(self, decay: float = 0.9998, warmup: bool = True, **kwargs: Any) -> None:
        if not 0.0 <= decay < 1.0:
            raise ValueError(f"EMA decay must be in [0, 1), got {decay}")
        self.decay = decay
        self.warmup = warmup

        @torch.no_grad()
        def multi_avg_fn(
            averaged: list[torch.Tensor], current: list[torch.Tensor], num_averaged: torch.Tensor
        ) -> None:
            # Called once per (device, dtype) group, so the tensors share a dtype.
            if not averaged[0].is_floating_point():
                for a, c in zip(averaged, current, strict=True):
                    a.copy_(c)
                return
            d = ema_decay_at(decay, int(num_averaged), warmup)
            torch._foreach_lerp_(averaged, current, 1.0 - d)

        super().__init__(multi_avg_fn=multi_avg_fn, **kwargs)
