"""Face detection and alignment.

Primary detector is OpenCV's YuNet (lightweight CNN with 5 landmarks, MIT licensed), which is
downloaded once and cached. If it cannot be loaded we fall back to the Haar cascade that ships
with OpenCV (no landmarks, lower recall) so the pipeline still runs offline.

Aligned crops use a similarity transform onto the standard 5-point template (eyes, nose,
mouth corners) so train-time and test-time faces share the same geometry.
"""

from __future__ import annotations

import hashlib
import logging
import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger(__name__)

# Pinned to an opencv_zoo commit so the file behind the URL cannot change. The SHA-256 and size
# are the Git LFS pointer's ``oid sha256`` / ``size`` for this file at that commit (LFS oids are
# the SHA-256 of the file content), read from the repository's history.
YUNET_COMMIT = "f12e12798e8314f7c074a6656816c048dcc95b7a"
YUNET_URL = (
    f"https://github.com/opencv/opencv_zoo/raw/{YUNET_COMMIT}/models/face_detection_yunet/"
    "face_detection_yunet_2023mar.onnx"
)
YUNET_SHA256: str | None = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"
YUNET_SIZE = 232_589
DOWNLOAD_TIMEOUT_S = 10.0
CACHE_DIR = Path(os.environ.get("PROSOPO_CACHE", Path.home() / ".cache" / "prosopo"))

# 5-point template (right eye, left eye, nose, right mouth, left mouth) for a 112x112 crop.
_TEMPLATE_112 = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)


@dataclass(frozen=True)
class Face:
    box: tuple[int, int, int, int]  # x, y, w, h in image pixels
    score: float
    landmarks: np.ndarray | None = None  # (5, 2) or None


class FaceDetector:
    """Detects faces in BGR uint8 images."""

    def __init__(
        self,
        backend: str = "auto",
        score_threshold: float = 0.7,
        model_path: str | Path | None = None,
    ) -> None:
        self.score_threshold = score_threshold
        self._yunet = None
        self._haar = None
        if backend in ("auto", "yunet"):
            try:
                path = Path(model_path) if model_path else _ensure_yunet()
                self._yunet = cv2.FaceDetectorYN.create(str(path), "", (320, 320), score_threshold)
            except Exception as e:  # network or OpenCV build issues
                if backend == "yunet":
                    raise
                log.warning("YuNet unavailable (%s); falling back to Haar cascade", e)
        if self._yunet is None:
            # cv2.data.haarcascades is <cv2 package>/data/ (cv2.data is missing from the stubs)
            cascade = Path(cv2.__file__).parent / "data" / "haarcascade_frontalface_default.xml"
            self._haar = cv2.CascadeClassifier(str(cascade))

    @property
    def backend(self) -> str:
        return "yunet" if self._yunet is not None else "haar"

    def detect(self, image: np.ndarray) -> list[Face]:
        h, w = image.shape[:2]
        if self._yunet is not None:
            self._yunet.setInputSize((w, h))
            _, dets = self._yunet.detect(image)
            faces = []
            for d in dets if dets is not None else []:
                x, y, bw, bh = (round(v) for v in d[:4])
                faces.append(Face((x, y, bw, bh), float(d[14]), d[4:14].reshape(5, 2).copy()))
            return sorted(faces, key=lambda f: -f.box[2] * f.box[3])
        assert self._haar is not None
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        boxes = self._haar.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))
        faces = [Face((int(b[0]), int(b[1]), int(b[2]), int(b[3])), 1.0) for b in boxes]
        return sorted(faces, key=lambda f: -f.box[2] * f.box[3])


def align_face(image: np.ndarray, face: Face, size: int = 224, margin: float = 0.25) -> np.ndarray:
    """Return a ``size`` x ``size`` aligned crop.

    With landmarks: similarity transform to the 5-point template, expanded by ``margin`` so the
    whole face (forehead, chin) is visible, which matters for expression. Without landmarks: a
    square crop around the box, expanded by ``margin``.
    """
    if face.landmarks is not None:
        scale = size / 112.0 / (1.0 + margin)
        offset = size * (1.0 - 1.0 / (1.0 + margin)) / 2.0
        dst = _TEMPLATE_112 * scale + offset
        matrix, _ = cv2.estimateAffinePartial2D(face.landmarks.astype(np.float32), dst)
        if matrix is not None:
            return cv2.warpAffine(image, matrix, (size, size), borderMode=cv2.BORDER_REPLICATE)
    return square_crop(image, face.box, size, margin)


def square_crop(
    image: np.ndarray, box: tuple[int, int, int, int], size: int, margin: float
) -> np.ndarray:
    x, y, w, h = box
    cx, cy = x + w / 2.0, y + h / 2.0
    side = max(w, h) * (1.0 + margin)
    x0, y0 = round(cx - side / 2), round(cy - side / 2)
    x1, y1 = x0 + round(side), y0 + round(side)
    ih, iw = image.shape[:2]
    pad = max(0, -x0, -y0, x1 - iw, y1 - ih)
    if pad:
        image = cv2.copyMakeBorder(image, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        x0, y0, x1, y1 = x0 + pad, y0 + pad, x1 + pad, y1 + pad
    return cv2.resize(image[y0:y1, x0:x1], (size, size), interpolation=cv2.INTER_AREA)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _ensure_yunet() -> Path:
    """Path to the cached YuNet model, downloading it on first use (10 s socket timeout) and
    checking its SHA-256. A cached file with the wrong hash is not used (the caller falls back
    to Haar); delete it to re-download. If ``YUNET_SHA256`` is ``None`` the check is skipped."""
    path = CACHE_DIR / "face_detection_yunet_2023mar.onnx"
    if path.exists():
        if YUNET_SHA256 is not None and _sha256(path) != YUNET_SHA256:
            raise RuntimeError(
                f"{path} does not match the expected SHA-256; delete it to download it again"
            )
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    log.info("Downloading YuNet face detector to %s", path)
    tmp = path.with_suffix(".part")
    try:
        with (
            urllib.request.urlopen(YUNET_URL, timeout=DOWNLOAD_TIMEOUT_S) as r,
            tmp.open("wb") as f,
        ):
            n = 0
            while block := r.read(1 << 16):
                n += len(block)
                if n > 10 * YUNET_SIZE:
                    raise RuntimeError("YuNet download is far larger than expected")
                f.write(block)
        if YUNET_SHA256 is not None:
            digest = _sha256(tmp)
            if digest != YUNET_SHA256:
                raise RuntimeError(
                    f"YuNet download has SHA-256 {digest}, expected {YUNET_SHA256} "
                    f"(from {YUNET_URL})"
                )
        else:
            log.warning("No known SHA-256 for YuNet; skipping integrity check")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    return path
