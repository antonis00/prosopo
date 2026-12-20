"""High-level inference: image in, per-face expression + sentiment out."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
import torch

from prosopo.data.face import FaceDetector, align_face
from prosopo.data.transforms import build_transforms
from prosopo.evaluate import load_module
from prosopo.labels import EXPRESSIONS, SENTIMENTS, expression_probs_to_sentiment


@dataclass
class FacePrediction:
    box: tuple[int, int, int, int]
    detector_score: float
    expression: str
    confidence: float
    probabilities: dict[str, float]
    sentiment: str
    sentiment_score: float  # P(positive) - P(negative), in [-1, 1]
    valence: float
    arousal: float

    def to_dict(self) -> dict:
        return asdict(self)


class Predictor:
    def __init__(
        self,
        checkpoint: str | Path,
        device: str | None = None,
        detector_backend: str = "auto",
        max_faces: int = 10,
    ) -> None:
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.module = load_module(checkpoint, self.device)
        dc = self.module.model.data_config
        self.size = self.module.img_size
        self.transform = build_transforms(False, self.size, dc["mean"], dc["std"])
        self.detector = FaceDetector(detector_backend)
        self.max_faces = max_faces
        self.class_names = EXPRESSIONS[: self.module.num_classes]

    @torch.no_grad()
    def predict_crops(self, crops_rgb: list[np.ndarray]) -> tuple[torch.Tensor, torch.Tensor]:
        batch = torch.stack([self.transform(c) for c in crops_rgb]).to(self.device)
        probs, va = self.module.predict_probs(batch)
        return probs.float().cpu(), va.float().cpu()

    def predict(self, image_bgr: np.ndarray) -> list[FacePrediction]:
        faces = self.detector.detect(image_bgr)[: self.max_faces]
        if not faces:
            return []
        crops = [
            cv2.cvtColor(align_face(image_bgr, f, self.size), cv2.COLOR_BGR2RGB) for f in faces
        ]
        probs, va = self.predict_crops(crops)
        return [
            make_prediction(f.box, f.score, p, v, self.class_names)
            for f, p, v in zip(faces, probs, va, strict=True)
        ]


def make_prediction(
    box: tuple[int, int, int, int],
    detector_score: float,
    probs: torch.Tensor,
    va: torch.Tensor,
    class_names: Sequence[str],
) -> FacePrediction:
    """Build a :class:`FacePrediction` (labels, confidence, sentiment) from a probability
    vector ``probs`` (C,) and ``va`` (2,)."""
    s = expression_probs_to_sentiment(probs)
    i = int(probs.argmax())
    return FacePrediction(
        box=box,
        detector_score=detector_score,
        expression=class_names[i],
        confidence=float(probs[i]),
        probabilities={n: float(x) for n, x in zip(class_names, probs, strict=True)},
        sentiment=SENTIMENTS[int(s.argmax())].value,
        sentiment_score=float(s[2] - s[0]),
        valence=float(va[0]),
        arousal=float(va[1]),
    )


def box_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    """Intersection over union of two ``(x, y, w, h)`` boxes."""
    ax0, ay0, aw, ah = a
    bx0, by0, bw, bh = b
    iw = max(0, min(ax0 + aw, bx0 + bw) - max(ax0, bx0))
    ih = max(0, min(ay0 + ah, by0 + bh) - max(ay0, by0))
    inter = iw * ih
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


@dataclass
class _Track:
    box: tuple[int, int, int, int]
    probs: torch.Tensor
    va: torch.Tensor


class TemporalSmoother:
    """Per-face exponential moving average of the probability vector across video frames.

    Faces are matched to the previous frame's tracks greedily by IoU (highest first, at least
    ``min_iou``). A matched face's probabilities and valence/arousal become
    ``alpha * previous + (1 - alpha) * current``, and its expression, confidence and sentiment
    are recomputed from the smoothed probabilities, so the displayed label always agrees with
    the displayed distribution. Unmatched faces start a new track; tracks without a match in
    the current frame are dropped (smoothing resets when a face is lost). ``alpha = 0``
    disables smoothing.
    """

    def __init__(self, class_names: Sequence[str], alpha: float = 0.6, min_iou: float = 0.3):
        if not 0.0 <= alpha < 1.0:
            raise ValueError("alpha must be in [0, 1)")
        self.class_names = list(class_names)
        self.alpha = alpha
        self.min_iou = min_iou
        self._tracks: list[_Track] = []

    def reset(self) -> None:
        self._tracks = []

    def __call__(self, preds: list[FacePrediction]) -> list[FacePrediction]:
        cur = [
            _Track(
                p.box,
                torch.tensor([p.probabilities[n] for n in self.class_names]),
                torch.tensor([p.valence, p.arousal]),
            )
            for p in preds
        ]
        pairs = sorted(
            (
                (box_iou(t.box, c.box), ti, ci)
                for ti, t in enumerate(self._tracks)
                for ci, c in enumerate(cur)
            ),
            reverse=True,
        )
        used_t: set[int] = set()
        used_c: set[int] = set()
        a = self.alpha
        for iou, ti, ci in pairs:
            if iou < self.min_iou:
                break
            if ti in used_t or ci in used_c:
                continue
            used_t.add(ti)
            used_c.add(ci)
            prev, c = self._tracks[ti], cur[ci]
            c.probs = a * prev.probs + (1 - a) * c.probs
            c.va = a * prev.va + (1 - a) * c.va
        self._tracks = cur
        return [
            make_prediction(p.box, p.detector_score, t.probs, t.va, self.class_names)
            for p, t in zip(preds, cur, strict=True)
        ]


_COLORS = {"positive": (80, 200, 80), "neutral": (200, 200, 200), "negative": (60, 60, 230)}


def draw(image_bgr: np.ndarray, preds: list[FacePrediction]) -> np.ndarray:
    img = image_bgr.copy()
    for p in preds:
        x, y, w, h = p.box
        color = _COLORS[p.sentiment]
        cv2.rectangle(img, (x, y), (x + w, y + h), color, 2)
        text = f"{p.expression} {p.confidence:.0%} | {p.sentiment} {p.sentiment_score:+.2f}"
        cv2.putText(
            img, text, (x, max(15, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA
        )
    return img
