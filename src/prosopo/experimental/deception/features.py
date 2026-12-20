"""Clip-level features from per-frame expression predictions."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from prosopo.inference import Predictor


def frame_predictions(
    predictor: Predictor, video: str | Path, sample_fps: float = 5.0
) -> np.ndarray:
    """(T, C + 2) per-frame [expression probabilities..., valence, arousal] for the largest face.
    Frames without a detected face are skipped, so T can be 0 (shape (0, C + 2))."""
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step = max(1, round(fps / sample_fps))
    rows, i = [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % step == 0:
            preds = predictor.predict(frame)
            if preds:
                p = preds[0]
                rows.append([*p.probabilities.values(), p.valence, p.arousal])
        i += 1
    cap.release()
    return np.asarray(rows, dtype=np.float32).reshape(-1, feature_dim(predictor))


def feature_dim(predictor: Predictor) -> int:
    """Per-frame feature dimension: C expression probabilities + valence + arousal."""
    return len(predictor.class_names) + 2


def summarize(frames: np.ndarray, dim: int) -> np.ndarray:
    """Fixed-length (6 * ``dim``) summary of a (T, ``dim``) sequence: mean, std, 10/50/90th
    percentiles and mean absolute frame-to-frame change per dimension.

    ``dim`` is required so that a clip in which no face was found (T == 0, possibly a
    shapeless empty array) still yields a vector of the right length, all NaN; the evaluation
    imputes those values from the training folds."""
    if frames.size == 0:
        return np.full(6 * dim, np.nan, dtype=np.float32)
    frames = np.asarray(frames, dtype=np.float32)
    if frames.ndim != 2 or frames.shape[1] != dim:
        raise ValueError(f"expected frames of shape (T, {dim}), got {frames.shape}")
    q = np.percentile(frames, [10, 50, 90], axis=0)
    delta = np.abs(np.diff(frames, axis=0)).mean(0) if len(frames) > 1 else np.zeros(dim)
    return np.concatenate([frames.mean(0), frames.std(0), *q, delta]).astype(np.float32)
