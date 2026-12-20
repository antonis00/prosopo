"""Lightning DataModule wrapping manifest datasets."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import cast

import lightning as L
import torch
from torch.utils.data import ConcatDataset, DataLoader, WeightedRandomSampler

from prosopo.data.dataset import ManifestDataset
from prosopo.data.transforms import IMAGENET_MEAN, IMAGENET_STD, build_transforms
from prosopo.labels import NUM_EXPRESSIONS


class FERDataModule(L.LightningDataModule):
    def __init__(
        self,
        manifest: str,
        num_classes: int = NUM_EXPRESSIONS,
        image_size: int = 224,
        batch_size: int = 64,
        num_workers: int = 8,
        balanced_sampling: bool = False,
        randaugment: bool = True,
        random_erasing: float = 0.25,
        mean: Sequence[float] = IMAGENET_MEAN,
        std: Sequence[float] = IMAGENET_STD,
        extra_train_manifests: Sequence[str] = (),
        randaugment_magnitude: int = 7,
        samples_per_epoch: int | None = None,
    ) -> None:
        """``samples_per_epoch`` sets the epoch length of the class-balanced sampler (default:
        the training-set size); it has no effect without ``balanced_sampling``."""
        super().__init__()
        self.manifest = Path(manifest)
        self.extra = [Path(m) for m in extra_train_manifests]
        self.num_classes = num_classes
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.balanced_sampling = balanced_sampling
        self.samples_per_epoch = samples_per_epoch
        self.train_tf = build_transforms(
            True, image_size, mean, std, randaugment, random_erasing, randaugment_magnitude
        )
        self.eval_tf = build_transforms(False, image_size, mean, std)

    def setup(self, stage: str | None = None) -> None:
        if stage in (None, "fit"):
            parts = [
                ManifestDataset(m, "train", self.train_tf, self.num_classes)
                for m in (self.manifest, *self.extra)
            ]
            self.train_set = parts[0] if len(parts) == 1 else ConcatDataset(parts)
            self._train_labels = torch.cat([p.labels for p in parts])
        if stage in (None, "fit", "validate"):
            self.val_set = ManifestDataset(self.manifest, "val", self.eval_tf, self.num_classes)
        if stage in (None, "test"):
            self.test_set = ManifestDataset(self.manifest, "test", self.eval_tf, self.num_classes)

    def class_counts(self) -> torch.Tensor:
        return torch.bincount(self._train_labels, minlength=self.num_classes)

    def train_dataloader(self) -> DataLoader:
        sampler = None
        if self.balanced_sampling:
            counts = self.class_counts().clamp(min=1).float()
            weights = (1.0 / counts)[self._train_labels]
            n = int(self.samples_per_epoch or len(weights))
            # A tensor is accepted at runtime; the stub only declares Sequence[float].
            sampler = WeightedRandomSampler(
                cast(Sequence[float], weights), num_samples=n, replacement=True
            )
        return DataLoader(
            self.train_set,
            batch_size=self.batch_size,
            shuffle=sampler is None,
            sampler=sampler,
            num_workers=self.num_workers,
            pin_memory=torch.cuda.is_available(),
            persistent_workers=self.num_workers > 0,
            drop_last=True,
        )

    def _eval_loader(self, ds: ManifestDataset) -> DataLoader:
        return DataLoader(
            ds,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=torch.cuda.is_available(),
        )

    def val_dataloader(self) -> DataLoader:
        return self._eval_loader(self.val_set)

    def test_dataloader(self) -> DataLoader:
        return self._eval_loader(self.test_set)
