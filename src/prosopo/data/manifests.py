"""Convert each dataset's native release into one manifest CSV format.

Manifest columns
    path       image path relative to the manifest's directory
    split      train | val | test
    label      canonical expression index (see ``prosopo.labels.EXPRESSIONS``)
    soft_0..7  optional soft label distribution (FER+ crowd votes)
    valence, arousal   optional continuous labels in [-1, 1] (AffectNet)

The public test split of each benchmark is never used for model selection. Validation data is
carved from the training split with a fixed seed and stratified by class.
"""

from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from prosopo.labels import (
    AFFECTNET_TO_CANON,
    EXPR_TO_IDX,
    FERPLUS_COLUMNS,
    FERPLUS_TO_CANON,
    NUM_EXPRESSIONS,
    RAFDB_TO_CANON,
)

log = logging.getLogger(__name__)
SOFT_COLS = [f"soft_{i}" for i in range(NUM_EXPRESSIONS)]


def stratified_val_split(
    df: pd.DataFrame, fraction: float, seed: int, label_col: str = "label"
) -> pd.DataFrame:
    """Mark a stratified ``fraction`` of rows with split == 'train' as 'val'."""
    rng = np.random.default_rng(seed)
    df = df.copy()
    train_idx = df.index[df["split"] == "train"]
    for _, group in df.loc[train_idx].groupby(label_col):
        n_val = round(len(group) * fraction)
        if n_val:
            df.loc[rng.choice(group.index.to_numpy(), size=n_val, replace=False), "split"] = "val"
    return df


def prepare_ferplus(fer2013_csv: Path, ferplus_csv: Path, out_dir: Path) -> Path:
    """FER2013 pixels (Kaggle ``fer2013.csv``) + Microsoft FER+ votes (``fer2013new.csv``).

    Follows the FER+ paper's cleaning: drop images whose majority vote is ``unknown`` or
    ``NF`` (not a face). The hard label is the plurality emotion; the soft label is the vote
    distribution over the 8 emotions. Official splits: Training / PublicTest (val) /
    PrivateTest (test).
    """
    pixels = pd.read_csv(fer2013_csv)
    votes = pd.read_csv(ferplus_csv)
    if len(pixels) != len(votes):
        raise ValueError("fer2013.csv and fer2013new.csv must have the same number of rows")
    split_map = {"Training": "train", "PublicTest": "val", "PrivateTest": "test"}
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    counts = votes[list(FERPLUS_COLUMNS)].to_numpy(dtype=np.float32)
    emo_counts = counts[:, : len(FERPLUS_TO_CANON)]
    rows = []
    for i in range(len(votes)):
        total = counts[i].sum()
        if total == 0 or counts[i].argmax() >= len(FERPLUS_TO_CANON):
            continue  # unknown / not-a-face majority
        soft = np.zeros(NUM_EXPRESSIONS, dtype=np.float32)
        for j, col in enumerate(FERPLUS_COLUMNS[: len(FERPLUS_TO_CANON)]):
            soft[EXPR_TO_IDX[FERPLUS_TO_CANON[col]]] = emo_counts[i, j]
        soft /= soft.sum()
        name = f"{i:05d}.png"
        img = np.asarray(pixels.at[i, "pixels"].split(), dtype=np.uint8).reshape(48, 48)
        cv2.imwrite(str(img_dir / name), img)
        rows.append(
            {
                "path": f"images/{name}",
                "split": split_map[votes.at[i, "Usage"]],
                "label": int(soft.argmax()),
                **{c: float(v) for c, v in zip(SOFT_COLS, soft, strict=True)},
            }
        )
    return _write(pd.DataFrame(rows), out_dir)


def prepare_rafdb(root: Path, out_dir: Path, val_fraction: float = 0.1, seed: int = 0) -> Path:
    """RAF-DB basic. Expects ``root/EmoLabel/list_patition_label.txt`` and
    ``root/Image/aligned/*_aligned.jpg`` as distributed by the authors."""
    label_file = root / "EmoLabel" / "list_patition_label.txt"
    rows = []
    for line in label_file.read_text().splitlines():
        if not line.strip():
            continue
        fname, lab = line.split()
        stem = Path(fname).stem
        img = root / "Image" / "aligned" / f"{stem}_aligned.jpg"
        rows.append(
            {
                "path": str(img.resolve()),
                "split": "train" if fname.startswith("train") else "test",
                "label": EXPR_TO_IDX[RAFDB_TO_CANON[int(lab)]],
            }
        )
    df = stratified_val_split(pd.DataFrame(rows), val_fraction, seed)
    return _write(df, out_dir)


def prepare_affectnet(
    root: Path,
    out_dir: Path,
    num_classes: int = 8,
    val_fraction: float = 0.05,
    seed: int = 0,
    crop: bool = True,
    size: int = 256,
) -> Path:
    """AffectNet (manually annotated subset). Expects ``root/training.csv``,
    ``root/validation.csv`` and ``root/Manually_Annotated_Images``.

    The official validation set is the de-facto test set in the literature; our own
    validation split is carved from training. ``num_classes=7`` drops contempt.
    Faces are cropped with the provided boxes once, to keep training I/O cheap.
    """
    frames = []
    for csv_name, split in (("training.csv", "train"), ("validation.csv", "test")):
        df = pd.read_csv(root / csv_name)
        df["split"] = split
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df = df[df["expression"].isin(range(num_classes))].reset_index(drop=True)

    rows = []
    img_root = root / "Manually_Annotated_Images"
    out_img = out_dir / "images"
    for r in df.itertuples(index=False):
        src = img_root / r.subDirectory_filePath
        path = str(src.resolve())
        if crop:
            dst = out_img / r.subDirectory_filePath
            if not dst.exists():
                img = cv2.imread(str(src))
                if img is None:
                    log.warning("Unreadable image %s", src)
                    continue
                x, y, w, h = int(r.face_x), int(r.face_y), int(r.face_width), int(r.face_height)
                face = img[max(y, 0) : y + h, max(x, 0) : x + w]
                dst.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(dst), cv2.resize(face, (size, size), interpolation=cv2.INTER_AREA))
            path = str(dst.relative_to(out_dir))
        rows.append(
            {
                "path": path,
                "split": r.split,
                "label": EXPR_TO_IDX[AFFECTNET_TO_CANON[int(r.expression)]],
                "valence": float(r.valence),
                "arousal": float(r.arousal),
            }
        )
    out = stratified_val_split(pd.DataFrame(rows), val_fraction, seed)
    return _write(out, out_dir)


def _write(df: pd.DataFrame, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "manifest.csv"
    df.to_csv(path, index=False)
    summary = df.groupby(["split", "label"]).size().unstack(fill_value=0)
    log.info("Wrote %s (%d rows)\n%s", path, len(df), summary)
    return path
