"""Expression classifier: pretrained backbone + expression and valence/arousal heads."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, cast

import timm
import timm.data
import torch
from timm.optim import param_groups_layer_decay
from torch import nn

log = logging.getLogger(__name__)


@dataclass
class ModelOutput:
    logits: torch.Tensor  # (B, C)
    va: torch.Tensor  # (B, 2) in [-1, 1]
    features: torch.Tensor  # (B, D) pooled embedding


class ExpressionNet(nn.Module):
    """Any timm image backbone with two light heads.

    Good defaults (all available in timm):
      * ``vit_base_patch16_clip_quickgelu_224.openai``  OpenAI CLIP ViT-B/16 (QuickGELU, as
        trained by OpenAI), strong FER transfer
      * ``vit_base_patch14_dinov2.lvd142m``   DINOv2 ViT-B/14
      * ``convnext_base.fb_in22k_ft_in1k``    ConvNeXt, cheaper at high resolution
    """

    def __init__(
        self,
        backbone: str = "vit_base_patch16_clip_quickgelu_224.openai",
        num_classes: int = 8,
        pretrained: bool = True,
        drop_rate: float = 0.1,
        drop_path_rate: float = 0.1,
        img_size: int | None = None,
    ) -> None:
        super().__init__()
        kwargs: dict[str, Any] = {"drop_path_rate": drop_path_rate}
        if img_size is not None and backbone.startswith(("vit", "deit", "eva")):
            kwargs["img_size"] = img_size
        self.backbone = timm.create_model(backbone, pretrained=pretrained, num_classes=0, **kwargs)
        dim = int(cast(Any, self.backbone).num_features)  # timm models expose num_features
        self.norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(drop_rate)
        self.expr_head = nn.Linear(dim, num_classes)
        self.va_head = nn.Sequential(nn.Linear(dim, 256), nn.GELU(), nn.Linear(256, 2), nn.Tanh())
        self.num_classes = num_classes
        self.img_size = img_size

    @property
    def data_config(self) -> dict[str, Any]:
        """timm's preprocessing config (mean, std, ...) with ``input_size`` set to the
        resolution the model is actually fed (``img_size``), not the pretraining default."""
        cfg = dict(timm.data.resolve_data_config({}, model=self.backbone))
        if self.img_size is not None:
            cfg["input_size"] = (3, self.img_size, self.img_size)
        return cfg

    def forward(self, x: torch.Tensor) -> ModelOutput:
        feats = self.norm(self.backbone(x))
        h = self.dropout(feats)
        return ModelOutput(self.expr_head(h), self.va_head(h), feats)

    def param_groups(
        self,
        lr: float,
        backbone_lr_mult: float,
        weight_decay: float,
        layer_decay: float | None = None,
    ) -> list[dict[str, Any]]:
        """Optimizer parameter groups. No weight decay on norms, biases and position embeddings.

        * ``layer_decay=None``: one flat ``lr * backbone_lr_mult`` for the whole backbone.
        * ``layer_decay=d`` (e.g. 0.7 for ViT-B): layer-wise LR decay (BEiT / MAE fine-tuning)
          via :func:`timm.optim.param_groups_layer_decay`, using the backbone's
          ``group_matcher``. The heads are the top "layer" with ``lr``, the last backbone block
          (with the final norm) gets ``lr * d``, the one below ``lr * d**2`` and so on down to
          the patch embedding; ``backbone_lr_mult`` is ignored. Backbones without a
          ``group_matcher`` fall back to the flat multiplier.

        The heads (norm, expression and valence/arousal) always get the full ``lr``.
        """
        heads = [(n, p) for n, p in self.named_parameters() if not n.startswith("backbone.")]
        groups: list[dict[str, Any]] = []
        for nd in (False, True):
            params = [p for n, p in heads if p.requires_grad and _no_decay(n, p) == nd]
            if params:
                groups.append(
                    {"params": params, "lr": lr, "weight_decay": 0.0 if nd else weight_decay}
                )

        if layer_decay is not None and not hasattr(self.backbone, "group_matcher"):
            log.warning(
                "Backbone %s has no group_matcher; using a flat backbone LR multiplier instead "
                "of layer-wise decay",
                type(self.backbone).__name__,
            )
            layer_decay = None
        if layer_decay is None:
            for nd in (False, True):
                params = [
                    p
                    for n, p in self.backbone.named_parameters()
                    if p.requires_grad and _no_decay(n, p) == nd
                ]
                if params:
                    groups.append(
                        {
                            "params": params,
                            "lr": lr * backbone_lr_mult,
                            "weight_decay": 0.0 if nd else weight_decay,
                        }
                    )
            return groups

        nwd = {"*pos_embed*", "*.bias"}
        if hasattr(self.backbone, "no_weight_decay"):
            nwd |= set(cast(Any, self.backbone).no_weight_decay())
        for g in param_groups_layer_decay(
            self.backbone,
            weight_decay=weight_decay,
            no_weight_decay_list=sorted(nwd),
            layer_decay=layer_decay,
        ):
            # timm stores the multiplier as "lr_scale" for its own schedulers; plain torch
            # optimizers need an absolute per-group lr (LambdaLR scales it from there). On a
            # headless backbone timm gives the top layer scale 1; our heads take that place
            # (as the classifier does in timm/BEiT), so the backbone starts one step lower.
            scale = g.pop("lr_scale") * layer_decay
            groups.append({**g, "lr": lr * scale})
        return groups


def _no_decay(name: str, p: torch.Tensor) -> bool:
    return p.ndim <= 1 or name.endswith(".bias") or "pos_embed" in name
