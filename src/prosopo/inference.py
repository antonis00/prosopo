"""High-level inference: image in, per-face expression + sentiment out."""

from __future__ import annotations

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
        self.size = self.module.hparams.img_size or dc["input_size"][-1]
        self.transform = build_transforms(False, self.size, dc["mean"], dc["std"])
        self.detector = FaceDetector(detector_backend)
        self.max_faces = max_faces
        self.class_names = EXPRESSIONS[: self.module.hparams.num_classes]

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
        sent = expression_probs_to_sentiment(probs)
        out = []
        for f, p, s, v in zip(faces, probs, sent, va, strict=True):
            i = int(p.argmax())
            out.append(
                FacePrediction(
                    box=f.box,
                    detector_score=f.score,
                    expression=self.class_names[i],
                    confidence=float(p[i]),
                    probabilities={n: float(x) for n, x in zip(self.class_names, p, strict=True)},
                    sentiment=SENTIMENTS[int(s.argmax())].value,
                    sentiment_score=float(s[2] - s[0]),
                    valence=float(v[0]),
                    arousal=float(v[1]),
                )
            )
        return out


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
