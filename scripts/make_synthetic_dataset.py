"""Write a tiny synthetic manifest (random images) for smoke tests and CI."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


def make(
    out: Path,
    n_per_split: dict[str, int] | None = None,
    num_classes: int = 8,
    size: int = 48,
    seed: int = 0,
    with_va: bool = True,
    with_soft: bool = True,
) -> Path:
    n_per_split = n_per_split or {"train": 64, "val": 16, "test": 16}
    rng = np.random.default_rng(seed)
    (out / "images").mkdir(parents=True, exist_ok=True)
    rows = []
    for split, n in n_per_split.items():
        for i in range(n):
            label = i % num_classes
            # Class-dependent brightness so a model can learn something in a few steps.
            base = int(255 * (label + 0.5) / num_classes)
            img = np.clip(rng.normal(base, 20, (size, size, 3)), 0, 255).astype(np.uint8)
            name = f"images/{split}_{i:04d}.png"
            cv2.imwrite(str(out / name), img)
            row = {"path": name, "split": split, "label": label}
            if with_soft:
                soft = np.zeros(8)
                soft[label] = 0.8
                soft[(label + 1) % num_classes] = 0.2
                row.update({f"soft_{k}": soft[k] for k in range(8)})
            if with_va:
                row.update({"valence": rng.uniform(-1, 1), "arousal": rng.uniform(-1, 1)})
            rows.append(row)
    path = out / "manifest.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path("data/processed/synthetic"))
    print(make(ap.parse_args().out))
