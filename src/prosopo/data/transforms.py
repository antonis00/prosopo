"""Image transforms. Inputs are RGB uint8 HWC numpy arrays."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torchvision.transforms import v2

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_transforms(
    train: bool,
    size: int = 224,
    mean: Sequence[float] = IMAGENET_MEAN,
    std: Sequence[float] = IMAGENET_STD,
    randaugment: bool = True,
    random_erasing: float = 0.25,
) -> v2.Compose:
    ops: list[torch.nn.Module] = [v2.ToImage()]
    if train:
        ops += [
            v2.RandomResizedCrop(size, scale=(0.8, 1.0), ratio=(0.9, 1.1), antialias=True),
            v2.RandomHorizontalFlip(),
            v2.RandomApply([v2.RandomRotation(10)], p=0.3),
        ]
        if randaugment:
            ops.append(v2.RandAugment(num_ops=2, magnitude=9))
        else:
            ops.append(v2.ColorJitter(0.3, 0.3, 0.3))
        ops.append(v2.RandomGrayscale(p=0.1))
    else:
        ops.append(v2.Resize((size, size), antialias=True))
    ops += [v2.ToDtype(torch.float32, scale=True), v2.Normalize(mean, std)]
    if train and random_erasing > 0:
        ops.append(v2.RandomErasing(p=random_erasing, scale=(0.02, 0.2)))
    return v2.Compose(ops)
