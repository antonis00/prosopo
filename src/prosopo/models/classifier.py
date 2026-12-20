"""Expression classifier: pretrained backbone + expression and valence/arousal heads."""

from __future__ import annotations

from dataclasses import dataclass

import timm
import torch
from torch import nn


@dataclass
class ModelOutput:
    logits: torch.Tensor  # (B, C)
    va: torch.Tensor  # (B, 2) in [-1, 1]
    features: torch.Tensor  # (B, D) pooled embedding


class ExpressionNet(nn.Module):
    """Any timm image backbone with two light heads.

    Good defaults (all available in timm):
      * ``vit_base_patch16_clip_224.openai``  CLIP ViT-B/16, strong FER transfer
      * ``vit_base_patch14_dinov2.lvd142m``   DINOv2 ViT-B/14
      * ``convnext_base.fb_in22k_ft_in1k``    ConvNeXt, cheaper at high resolution
    """

    def __init__(
        self,
        backbone: str = "vit_base_patch16_clip_224.openai",
        num_classes: int = 8,
        pretrained: bool = True,
        drop_rate: float = 0.1,
        drop_path_rate: float = 0.1,
        img_size: int | None = None,
    ) -> None:
        super().__init__()
        kwargs: dict = {"drop_path_rate": drop_path_rate}
        if img_size is not None and backbone.startswith(("vit", "deit", "eva")):
            kwargs["img_size"] = img_size
        self.backbone = timm.create_model(backbone, pretrained=pretrained, num_classes=0, **kwargs)
        dim = self.backbone.num_features
        self.norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(drop_rate)
        self.expr_head = nn.Linear(dim, num_classes)
        self.va_head = nn.Sequential(nn.Linear(dim, 256), nn.GELU(), nn.Linear(256, 2), nn.Tanh())
        self.num_classes = num_classes

    @property
    def data_config(self) -> dict:
        return timm.data.resolve_data_config({}, model=self.backbone)

    def forward(self, x: torch.Tensor) -> ModelOutput:
        feats = self.norm(self.backbone(x))
        h = self.dropout(feats)
        return ModelOutput(self.expr_head(h), self.va_head(h), feats)

    def param_groups(self, lr: float, backbone_lr_mult: float, weight_decay: float) -> list[dict]:
        """Lower LR for the pretrained backbone; no weight decay on norms and biases."""
        groups: dict[tuple[bool, bool], list[nn.Parameter]] = {}
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            is_backbone = name.startswith("backbone.")
            no_decay = p.ndim <= 1 or name.endswith(".bias") or "pos_embed" in name
            groups.setdefault((is_backbone, no_decay), []).append(p)
        return [
            {
                "params": params,
                "lr": lr * (backbone_lr_mult if is_bb else 1.0),
                "weight_decay": 0.0 if nd else weight_decay,
            }
            for (is_bb, nd), params in groups.items()
        ]
