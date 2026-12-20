"""LightningModule: optimisation, logging and evaluation loop."""

from __future__ import annotations

import math

import lightning as L
import torch

from prosopo.metrics import classification_metrics
from prosopo.models.classifier import ExpressionNet
from prosopo.models.losses import expression_loss, va_loss


class ExpressionModule(L.LightningModule):
    def __init__(
        self,
        backbone: str = "vit_base_patch16_clip_224.openai",
        num_classes: int = 8,
        pretrained: bool = True,
        img_size: int | None = None,
        drop_rate: float = 0.1,
        drop_path_rate: float = 0.1,
        lr: float = 3e-4,
        backbone_lr_mult: float = 0.1,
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
        self.register_buffer(
            "class_weights",
            torch.tensor(class_weights) if class_weights else torch.empty(0),
            persistent=False,
        )
        self.val_metrics = classification_metrics(num_classes).clone(prefix="val/")
        self.test_metrics = classification_metrics(num_classes).clone(prefix="test/")

    def forward(self, x: torch.Tensor):
        return self.model(x)

    @torch.no_grad()
    def predict_probs(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.model(x)
        probs, va = out.logits.softmax(-1), out.va
        if self.hparams.tta_flip:
            out_f = self.model(torch.flip(x, dims=[-1]))
            probs = (probs + out_f.logits.softmax(-1)) / 2
            va = (va + out_f.va) / 2
        return probs, va

    def training_step(self, batch: dict, _: int) -> torch.Tensor:
        out = self.model(batch["image"])
        cw = self.class_weights if self.class_weights.numel() else None
        l_expr = expression_loss(
            out.logits, batch["label"], batch["soft"], self.hparams.label_smoothing, cw
        )
        l_va = va_loss(out.va, batch["va"])
        loss = l_expr + self.hparams.va_weight * l_va
        self.log_dict(
            {"train/loss": loss, "train/loss_expr": l_expr, "train/loss_va": l_va},
            on_step=True,
            on_epoch=True,
            prog_bar=True,
            batch_size=len(batch["label"]),
        )
        return loss

    def _eval_step(self, batch: dict, metrics) -> None:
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
        hp = self.hparams
        opt = torch.optim.AdamW(
            self.model.param_groups(hp.lr, hp.backbone_lr_mult, hp.weight_decay), lr=hp.lr
        )
        total = max(1, int(self.trainer.estimated_stepping_batches))
        steps_per_epoch = total / max(1, self.trainer.max_epochs or 1)
        warmup = int(hp.warmup_epochs * steps_per_epoch)

        def schedule(step: int) -> float:
            if step < warmup:
                return (step + 1) / max(1, warmup)
            progress = (step - warmup) / max(1, total - warmup)
            return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, schedule)
        return {"optimizer": opt, "lr_scheduler": {"scheduler": sched, "interval": "step"}}
