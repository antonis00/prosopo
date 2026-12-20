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
import os
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from prosopo.labels import (
    AFFECTNET_TO_CANON,
    EXPR_TO_IDX,
    EXPRESSIONS,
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


FERPLUS_PROTOCOLS = ("majority", "plurality")


def ferplus_label(votes: np.ndarray, protocol: str = "majority") -> int | None:
    """Hard label index into ``FERPLUS_COLUMNS`` for one row of 10 vote counts, or ``None`` to
    drop the image. Follows ``_process_data`` in microsoft/FERPlus ``src/ferplus.py``:

    1. Outlier removal: any category (including ``unknown`` and ``NF``) with a single vote is
       set to 0.
    2. ``majority`` (the official protocol): keep the image only if the top category has more
       than 50% of the remaining votes. ``plurality``: keep the top category whatever its share
       (ties go to the first column).
    3. Drop the image if the winner is ``unknown`` or ``NF`` (not a face), or no votes remain.
    """
    if protocol not in FERPLUS_PROTOCOLS:
        raise ValueError(f"protocol must be one of {FERPLUS_PROTOCOLS}, got {protocol!r}")
    v = np.where(votes <= 1, 0.0, votes.astype(np.float64))
    total = v.sum()
    if total <= 0:
        return None
    top = int(np.argmax(v))
    if protocol == "majority" and not v[top] > 0.5 * total:
        return None
    if top >= len(FERPLUS_TO_CANON):
        return None  # unknown / not-a-face
    return top


def prepare_ferplus(
    fer2013_csv: Path, ferplus_csv: Path, out_dir: Path, protocol: str = "majority"
) -> Path:
    """FER2013 pixels (Kaggle ``fer2013.csv``) + Microsoft FER+ votes (``fer2013new.csv``).

    Labels follow the FER+ ``protocol`` (see :func:`ferplus_label`; default: the official
    "majority" protocol). The soft label is the distribution of the remaining (non-outlier)
    votes over the 8 emotions. Official splits: Training / PublicTest (val) / PrivateTest
    (test).
    """
    if protocol not in FERPLUS_PROTOCOLS:
        raise ValueError(f"protocol must be one of {FERPLUS_PROTOCOLS}, got {protocol!r}")
    pixels = pd.read_csv(fer2013_csv)
    votes = pd.read_csv(ferplus_csv)
    if len(pixels) != len(votes):
        raise ValueError("fer2013.csv and fer2013new.csv must have the same number of rows")
    split_map = {"Training": "train", "PublicTest": "val", "PrivateTest": "test"}
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    counts = votes[list(FERPLUS_COLUMNS)].to_numpy(dtype=np.float32)
    n_emotions = len(FERPLUS_TO_CANON)
    rows = []
    for i in range(len(votes)):
        top = ferplus_label(counts[i], protocol)
        if top is None:
            continue
        kept = np.where(counts[i] <= 1, 0.0, counts[i])[:n_emotions]
        soft = np.zeros(NUM_EXPRESSIONS, dtype=np.float32)
        for j, col in enumerate(FERPLUS_COLUMNS[:n_emotions]):
            soft[EXPR_TO_IDX[FERPLUS_TO_CANON[col]]] = kept[j]
        soft /= soft.sum()  # > 0: the winning emotion has at least 2 votes
        name = f"{i:05d}.png"
        img = np.asarray(pixels.at[i, "pixels"].split(), dtype=np.uint8).reshape(48, 48)
        cv2.imwrite(str(img_dir / name), img)
        rows.append(
            {
                "path": f"images/{name}",
                "split": split_map[votes.at[i, "Usage"]],
                "label": EXPR_TO_IDX[FERPLUS_TO_CANON[FERPLUS_COLUMNS[top]]],
                **{c: float(v) for c, v in zip(SOFT_COLS, soft, strict=True)},
            }
        )
    log.info("FER+ (%s protocol): kept %d of %d images", protocol, len(rows), len(votes))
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
                "path": os.path.relpath(img.resolve(), out_dir.resolve()),
                "split": "train" if fname.startswith("train") else "test",
                "label": EXPR_TO_IDX[RAFDB_TO_CANON[int(lab)]],
            }
        )
    df = stratified_val_split(pd.DataFrame(rows), val_fraction, seed)
    return _write(df, out_dir)


AFFECTNET_COLUMNS = (
    "subDirectory_filePath",
    "face_x",
    "face_y",
    "face_width",
    "face_height",
    "facial_landmarks",
    "expression",
    "valence",
    "arousal",
)


def read_affectnet_csv(path: Path, columns: list[str] | None = None) -> pd.DataFrame:
    """Read an AffectNet annotation CSV. Some releases ship ``validation.csv`` without a header
    row; it is then read with ``columns`` (those of ``training.csv``, or the documented
    AffectNet columns)."""
    with path.open(encoding="utf-8-sig") as f:
        first = f.readline()
    if first.split(",", 1)[0].strip().strip('"') == "subDirectory_filePath":
        return pd.read_csv(path)
    names = list(columns or AFFECTNET_COLUMNS)
    log.info("%s has no header row; using columns %s", path.name, names)
    return pd.read_csv(path, header=None, names=names)


def _crop_box(
    x: int, y: int, w: int, h: int, iw: int, ih: int, min_inside: float = 0.5
) -> tuple[int, int, int, int] | None:
    """Clip an (x, y, w, h) box to the image; ``None`` if it is empty or less than
    ``min_inside`` of its area lies inside the image."""
    if w <= 0 or h <= 0:
        return None
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, iw), min(y + h, ih)
    if x1 <= x0 or y1 <= y0 or (x1 - x0) * (y1 - y0) < min_inside * w * h:
        return None
    return x0, y0, x1, y1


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
    train = read_affectnet_csv(root / "training.csv")
    val = read_affectnet_csv(root / "validation.csv", list(train.columns))
    train["split"], val["split"] = "train", "test"
    df = pd.concat([train, val], ignore_index=True)
    df = df[df["expression"].isin(range(num_classes))].reset_index(drop=True)

    rows = []
    img_root = root / "Manually_Annotated_Images"
    out_img = out_dir / "images"
    skipped = {"unreadable": 0, "bad_box": 0}
    for r in df.itertuples(index=False):
        src = img_root / str(r.subDirectory_filePath)
        path = os.path.relpath(src.resolve(), out_dir.resolve())
        if crop:
            dst = out_img / str(r.subDirectory_filePath)
            if not dst.exists():
                img = cv2.imread(str(src))
                if img is None:
                    log.warning("Skipping unreadable image %s", src)
                    skipped["unreadable"] += 1
                    continue
                ih, iw = img.shape[:2]
                box = _crop_box(
                    int(r.face_x), int(r.face_y), int(r.face_width), int(r.face_height), iw, ih
                )
                if box is None:
                    log.warning(
                        "Skipping %s: face box (%s, %s, %s, %s) is empty or mostly outside the "
                        "%dx%d image",
                        src,
                        r.face_x,
                        r.face_y,
                        r.face_width,
                        r.face_height,
                        iw,
                        ih,
                    )
                    skipped["bad_box"] += 1
                    continue
                x0, y0, x1, y1 = box
                face = img[y0:y1, x0:x1]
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
    if any(skipped.values()):
        log.warning("AffectNet: skipped %s", skipped)
    out = stratified_val_split(pd.DataFrame(rows), val_fraction, seed)
    return _write(out, out_dir)


def _write(df: pd.DataFrame, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "manifest.csv"
    df.to_csv(path, index=False)
    log.info("Wrote %s (%d rows)\n%s", path, len(df), class_count_table(df).to_string())
    return path


def class_count_table(df: pd.DataFrame) -> pd.DataFrame:
    """Images per split (rows: train, val, test) and class (columns, by name), with totals."""
    t = pd.crosstab(df["split"], df["label"]).reindex(
        [s for s in ("train", "val", "test") if s in set(df["split"])]
    )
    t.columns = [EXPRESSIONS[int(c)] for c in t.columns]
    t["total"] = t.sum(axis=1)
    return t
