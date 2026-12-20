"""LightningModule: optimisation, logging and evaluation loop."""

from __future__ import annotations

import math
from typing import Any

import lightning as L
import torch
from torchmetrics import MetricCollection

from prosopo.metrics import classification_metrics
from prosopo.models.classifier import ExpressionNet
from prosopo.models.losses import expression_loss, va_loss


class ExpressionModule(L.LightningModule):
    def __init__(
        self,
        backbone: str = "vit_base_patch16_clip_quickgelu_224.openai",
        num_classes: int = 8,
        pretrained: bool = True,
        img_size: int | None = None,
        drop_rate: float = 0.1,
        drop_path_rate: float = 0.1,
        lr: float = 3e-4,
        backbone_lr_mult: float = 0.1,
        layer_decay: float | None = None,
        weight_decay: float = 0.05,
        warmup_epochs: float = 1.0,
        label_smoothing: float = 0.1,
        va_weight: float = 0.5,
        class_weights: list[float] | None = None,
        tta_flip: bool = True,
    ) -> None:
        super().__init__()
        self.save_hyperparameters()
        self.model = ExpressionNet(
            backbone, num_classes, pretrained, drop_rate, drop_path_rate, img_size
        )
        self.class_weights: torch.Tensor
        self.register_buffer(
            "class_weights",
            torch.tensor(class_weights) if class_weights else torch.empty(0),
            persistent=False,
        )
        self.val_metrics = classification_metrics(num_classes).clone(prefix="val/")
        self.test_metrics = classification_metrics(num_classes).clone(prefix="test/")

    def hp(self, key: str) -> Any:
        """Typed accessor for a saved hyperparameter (``self.hparams`` is an untyped mapping)."""
        return self.hparams[key]

    @property
    def num_classes(self) -> int:
        return int(self.hp("num_classes"))

    @property
    def img_size(self) -> int:
        """Input resolution: the configured ``img_size`` or the backbone's default."""
        size = self.hp("img_size")
        return int(size) if size else int(self.model.data_config["input_size"][-1])

    def forward(self, x: torch.Tensor):
        return self.model(x)

    @torch.no_grad()
    def predict_probs(
        self, x: torch.Tensor, tta_flip: bool | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Class probabilities and valence/arousal. ``tta_flip`` (default: the ``tta_flip``
        hyperparameter) averages with the horizontally flipped input."""
        if tta_flip is None:
            tta_flip = bool(self.hp("tta_flip"))
        out = self.model(x)
        probs, va = out.logits.softmax(-1), out.va
        if tta_flip:
            out_f = self.model(torch.flip(x, dims=[-1]))
            probs = (probs + out_f.logits.softmax(-1)) / 2
            va = (va + out_f.va) / 2
        return probs, va

    def training_step(self, batch: dict, _: int) -> torch.Tensor:
        out = self.model(batch["image"])
        cw = self.class_weights if self.class_weights.numel() else None
        l_expr = expression_loss(
            out.logits, batch["label"], batch["soft"], float(self.hp("label_smoothing")), cw
        )
        l_va = va_loss(out.va, batch["va"])
        loss = l_expr + float(self.hp("va_weight")) * l_va
        self.log_dict(
            {"train/loss": loss, "train/loss_expr": l_expr, "train/loss_va": l_va},
            on_step=True,
            on_epoch=True,
            prog_bar=True,
            batch_size=len(batch["label"]),
        )
        return loss

    def _eval_step(self, batch: dict, metrics: MetricCollection) -> None:
        probs, _ = self.predict_probs(batch["image"])
        metrics.update(probs, batch["label"])

    def validation_step(self, batch: dict, _: int) -> None:
        self._eval_step(batch, self.val_metrics)

    def on_validation_epoch_end(self) -> None:
        self.log_dict(self.val_metrics.compute(), prog_bar=True)
        self.val_metrics.reset()

    def test_step(self, batch: dict, _: int) -> None:
        self._eval_step(batch, self.test_metrics)

    def on_test_epoch_end(self) -> None:
        self.log_dict(self.test_metrics.compute())
        self.test_metrics.reset()

    def configure_optimizers(self):
        lr = float(self.hp("lr"))
        groups = self.model.param_groups(
            lr,
            float(self.hp("backbone_lr_mult")),
            float(self.hp("weight_decay")),
            self.hparams.get("layer_decay"),  # absent in checkpoints from older versions
        )
        opt = torch.optim.AdamW(groups, lr=lr)
        total = max(1, int(self.trainer.estimated_stepping_batches))
        steps_per_epoch = total / max(1, self.trainer.max_epochs or 1)
        warmup = int(float(self.hp("warmup_epochs")) * steps_per_epoch)

        def schedule(step: int) -> float:
            if step < warmup:
                return (step + 1) / max(1, warmup)
            progress = (step - warmup) / max(1, total - warmup)
            return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, schedule)
        return {"optimizer": opt, "lr_scheduler": {"scheduler": sched, "interval": "step"}}
