"""Manifest-backed dataset (see ``prosopo.data.manifests`` for the format)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from prosopo.labels import NUM_EXPRESSIONS

SOFT_COLS = [f"soft_{i}" for i in range(NUM_EXPRESSIONS)]


class ManifestDataset(Dataset):
    """Each item is a dict with keys
    ``image`` (C, H, W float), ``label`` (long), ``soft`` (8 floats, all -1 if absent),
    ``va`` (2 floats: valence, arousal; NaN if absent)."""

    def __init__(
        self,
        manifest: str | Path,
        split: str,
        transform: Callable | None = None,
        num_classes: int = NUM_EXPRESSIONS,
    ) -> None:
        self.manifest = Path(manifest)
        df = pd.read_csv(self.manifest)
        df = df[(df["split"] == split) & (df["label"] < num_classes)].reset_index(drop=True)
        if df.empty:
            raise ValueError(f"No rows for split={split!r} in {self.manifest}")
        self.root = self.manifest.parent
        self.paths = df["path"].tolist()
        self.labels = torch.tensor(df["label"].to_numpy(), dtype=torch.long)
        if set(SOFT_COLS).issubset(df.columns):
            self.soft = torch.tensor(df[SOFT_COLS].to_numpy(np.float32))
        else:
            self.soft = torch.full((len(df), NUM_EXPRESSIONS), -1.0)
        if {"valence", "arousal"}.issubset(df.columns):
            va = df[["valence", "arousal"]].to_numpy(np.float32)
            va[(va < -1) | (va > 1)] = np.nan  # AffectNet uses -2 for "not annotated"
            self.va = torch.as_tensor(va)
        else:
            self.va = torch.full((len(df), 2), float("nan"))
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def class_counts(self, num_classes: int = NUM_EXPRESSIONS) -> torch.Tensor:
        return torch.bincount(self.labels, minlength=num_classes)

    def load_image(self, idx: int) -> np.ndarray:
        p = Path(self.paths[idx])
        if not p.is_absolute():
            p = self.root / p
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)  # grayscale files are expanded to 3 channels
        if img is None:
            raise FileNotFoundError(p)
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        img = self.load_image(idx)
        image = self.transform(img) if self.transform else torch.from_numpy(img).permute(2, 0, 1)
        return {
            "image": image,
            "label": self.labels[idx],
            "soft": self.soft[idx],
            "va": self.va[idx],
        }
