"""Pupil-size providers for the classroom demo.

Two implementations behind one interface:

* :class:`WebcamPupilEstimator` estimates the pupil-to-iris radius ratio from the eye regions
  of an ordinary webcam frame with simple image processing. It needs eye-centre landmarks
  (YuNet provides them; the Haar fallback does not, so it reports "unavailable"). Webcam
  pupil estimates are LOW CONFIDENCE: at classroom resolution the iris is only a few pixels
  wide, dark irises give almost no pupil/iris contrast under visible light, and pupil size
  is driven far more by lighting and where the subject looks than by anything mental.
* :class:`TobiiPupilProvider` reads pupil diameter in millimetres from an infrared eye
  tracker through the optional Tobii Pro SDK (``tobii_research``). It is imported lazily and
  is not a dependency of this project; it has not been tested against hardware here.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field

import cv2
import numpy as np

from prosopo.data.face import Face

log = logging.getLogger(__name__)

LIGHTING_CAVEAT = (
    "Pupil size changes mostly with lighting, screen brightness and gaze distance. "
    "Keep lighting constant; webcam estimates are low confidence."
)


@dataclass
class PupilReading:
    available: bool
    value: float | None = None  # pupil/iris ratio (webcam) or diameter in mm (tracker)
    unit: str = "ratio"
    confidence: float = 0.0  # 0..1 heuristic quality score, not a calibrated probability
    source: str = "none"
    low_confidence: bool = True
    note: str = ""
    eyes: list[dict] = field(default_factory=list)  # per-eye centre/radii in image pixels

    def to_dict(self) -> dict:
        return asdict(self)


class PupilProvider(ABC):
    """Interface: return a :class:`PupilReading` for the frame and its largest face."""

    name: str = "base"
    unit: str = "ratio"
    low_confidence: bool = True

    @abstractmethod
    def measure(self, image_bgr: np.ndarray, face: Face | None) -> PupilReading: ...

    def close(self) -> None:  # noqa: B027 - optional hook
        """Release hardware or subscriptions."""

    def describe(self) -> dict:
        return {
            "name": self.name,
            "unit": self.unit,
            "low_confidence": self.low_confidence,
            "caveat": LIGHTING_CAVEAT,
        }


class NullPupilProvider(PupilProvider):
    name = "none"

    def measure(self, image_bgr: np.ndarray, face: Face | None) -> PupilReading:
        return PupilReading(False, source=self.name, note="Pupil channel disabled.")


# --- Webcam estimator ---------------------------------------------------------------------

IRIS_RADIUS_PER_IOD = 0.095  # adult iris diameter ~11.7 mm / interocular distance ~62 mm / 2


class WebcamPupilEstimator(PupilProvider):
    """Pupil-to-iris radius ratio from a webcam frame (LOW CONFIDENCE).

    For each eye: take a patch around the eye-centre landmark sized from the interocular
    distance, find the darkest blob (pupil/iris centre), unwrap it to polar coordinates using
    only the left/right sectors (eyelids cover the top and bottom of the iris), and take the
    strongest dark-to-light radial edges as the iris boundary and, inside it, the pupil
    boundary. The ratio is pupil radius / iris radius, which cancels out distance to camera.
    """

    name = "webcam"
    unit = "ratio"
    low_confidence = True

    def __init__(self, norm_radius: int = 24, min_iod_px: float = 24.0) -> None:
        self.norm_radius = norm_radius  # iris prior radius after resampling, in pixels
        self.min_iod_px = min_iod_px

    def measure(self, image_bgr: np.ndarray, face: Face | None) -> PupilReading:
        if face is None:
            return PupilReading(False, source=self.name, note="No face.")
        if face.landmarks is None:
            return PupilReading(
                False,
                source=self.name,
                note="Unavailable: the face detector gives no eye landmarks (Haar fallback).",
            )
        eyes = np.asarray(face.landmarks, dtype=np.float64)[:2]
        iod = float(np.linalg.norm(eyes[0] - eyes[1]))
        if iod < self.min_iod_px:
            return PupilReading(
                False,
                source=self.name,
                note=f"Eyes too small in frame ({iod:.0f} px apart); move closer.",
            )
        gray = image_bgr if image_bgr.ndim == 2 else cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        results = [self._eye(gray, (float(x), float(y)), iod) for x, y in eyes]
        good = [r for r in results if r is not None and r["ratio"] is not None]
        if not good:
            return PupilReading(
                False,
                source=self.name,
                note="Pupil not separable from iris (low contrast or resolution).",
                eyes=[r for r in results if r is not None],
            )
        ratio = float(np.mean([r["ratio"] for r in good]))
        conf = float(np.mean([r["confidence"] for r in good])) * len(good) / 2
        return PupilReading(
            True,
            value=ratio,
            unit=self.unit,
            confidence=conf,
            source=self.name,
            low_confidence=True,
            note="LOW CONFIDENCE webcam estimate. " + LIGHTING_CAVEAT,
            eyes=[r for r in results if r is not None],
        )

    def _eye(self, gray: np.ndarray, centre: tuple[float, float], iod: float) -> dict | None:
        r_prior = IRIS_RADIUS_PER_IOD * iod
        half = 2.0 * r_prior
        h, w = gray.shape[:2]
        x0, y0 = max(0, round(centre[0] - half)), max(0, round(centre[1] - half))
        x1, y1 = min(w, round(centre[0] + half) + 1), min(h, round(centre[1] + half) + 1)
        if x1 - x0 < 4 or y1 - y0 < 4:
            return None
        scale = self.norm_radius / r_prior
        patch = cv2.resize(
            gray[y0:y1, x0:x1],
            None,
            fx=scale,
            fy=scale,
            interpolation=cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA,
        ).astype(np.float32)
        r0 = float(self.norm_radius)
        # Darkest blob near the landmark = pupil/iris centre.
        blur = cv2.GaussianBlur(patch, (0, 0), sigmaX=max(1.0, 0.35 * r0))
        cy0, cx0 = (centre[1] - y0) * scale, (centre[0] - x0) * scale
        yy, xx = np.mgrid[: blur.shape[0], : blur.shape[1]]
        search = (yy - cy0) ** 2 + (xx - cx0) ** 2 <= r0**2
        if not search.any():
            return None
        masked = np.where(search, blur, np.inf)
        cy, cx = np.unravel_index(int(np.argmin(masked)), masked.shape)
        # Polar unwrap: rows = angle (1 degree each), cols = radius (1 px each).
        max_r = int(1.7 * r0)
        polar = cv2.warpPolar(
            cv2.GaussianBlur(patch, (0, 0), 0.8),
            (max_r, 360),
            (float(cx), float(cy)),
            max_r,
            cv2.WARP_POLAR_LINEAR | cv2.INTER_LINEAR,
        )
        ang = np.arange(360)
        lateral = (np.abs(((ang + 180) % 360) - 180) <= 40) | (np.abs(ang - 180) <= 40)
        profile = polar[lateral].mean(axis=0)
        grad = np.gradient(profile)

        def edge(lo: float, hi: float, outermost: bool = False) -> float | None:
            """Radius of the strongest (or outermost strong) dark-to-light edge, sub-pixel."""
            a, b = max(1, int(lo)), min(len(grad) - 1, math.ceil(hi))
            if b <= a:
                return None
            seg = grad[a:b]
            if seg.max() <= 0:
                return None
            i = int(np.argmax(seg))
            if outermost:
                peaks = [
                    j
                    for j in range(len(seg))
                    if seg[j] >= 0.4 * seg.max()
                    and seg[j] >= seg[max(j - 1, 0)]
                    and seg[j] >= seg[min(j + 1, len(seg) - 1)]
                ]
                i = max(peaks) if peaks else i
            k = a + i
            g0, g1, g2 = grad[k - 1], grad[k], grad[min(k + 1, len(grad) - 1)]
            den = g0 - 2 * g1 + g2
            return k + (0.5 * (g0 - g2) / den if den < 0 else 0.0)

        r_iris = edge(0.6 * r0, 1.5 * r0, outermost=True)
        if r_iris is None:
            return None
        r_pupil = edge(0.15 * r_iris, 0.8 * r_iris)
        inv = 1.0 / scale
        out = {
            "centre": [float(x0 + cx * inv), float(y0 + cy * inv)],
            "iris_radius": float(r_iris * inv),
            "pupil_radius": None,
            "ratio": None,
            "confidence": 0.0,
        }
        if r_pupil is None:
            return out
        rp, ri = round(r_pupil), round(r_iris)
        pupil_level = float(profile[: max(1, rp - 1)].mean())
        iris_level = float(profile[rp + 1 : max(rp + 2, ri - 1)].mean())
        outside = float(profile[ri + 1 : min(len(profile), ri + 4)].mean())
        pupil_contrast = (iris_level - pupil_level) / 255.0
        iris_contrast = (outside - iris_level) / 255.0
        if pupil_contrast < 0.03:
            return out
        size_q = min(1.0, r_prior / 8.0)  # an iris < 8 px in radius is barely resolvable
        conf = size_q * min(1.0, pupil_contrast / 0.2) * min(1.0, max(iris_contrast, 0) / 0.1)
        out.update(
            pupil_radius=float(r_pupil * inv),
            ratio=float(r_pupil / r_iris),
            confidence=float(conf),
        )
        return out


# --- Infrared eye-tracker stub -------------------------------------------------------------


class TobiiPupilProvider(PupilProvider):
    """Pupil diameter (mm) from a Tobii Pro eye tracker via the optional ``tobii_research`` SDK.

    Untested stub: install the SDK yourself (``pip install tobii-research``; check Tobii's
    documentation for supported Python versions and platforms) and start the demo with
    ``--pupil tobii``. The tracker streams gaze samples on its own thread; each video frame
    uses the most recent valid sample, averaged over both eyes. Tracker and webcam clocks are
    not synchronised, so expect tens of milliseconds of misalignment.
    """

    name = "tobii"
    unit = "mm"
    low_confidence = False

    def __init__(self, address: str | None = None, max_age_s: float = 0.2) -> None:
        try:
            import tobii_research as tr  # optional, imported lazily
        except ImportError as e:
            raise RuntimeError(
                "The Tobii Pro SDK is not installed. Install it with "
                "`uv pip install tobii-research` (see README) or use --pupil webcam."
            ) from e
        self._tr = tr
        trackers = tr.find_all_eyetrackers()
        if address:
            trackers = [t for t in trackers if getattr(t, "address", None) == address]
        if not trackers:
            raise RuntimeError("No Tobii eye tracker found" + (f" at {address}" if address else ""))
        self.tracker = trackers[0]
        self.max_age_s = max_age_s
        self._lock = threading.Lock()
        self._latest: tuple[float, float] | None = None  # (monotonic time, diameter mm)
        self.tracker.subscribe_to(tr.EYETRACKER_GAZE_DATA, self._on_gaze, as_dictionary=True)
        log.info("Subscribed to Tobii tracker %s", getattr(self.tracker, "serial_number", "?"))

    def _on_gaze(self, sample: dict) -> None:
        vals = []
        for eye in ("left", "right"):
            d = sample.get(f"{eye}_pupil_diameter")
            valid = sample.get(f"{eye}_pupil_validity", 1)
            if valid and d is not None and math.isfinite(d) and d > 0:
                vals.append(float(d))
        if vals:
            with self._lock:
                self._latest = (time.monotonic(), sum(vals) / len(vals))

    def measure(self, image_bgr: np.ndarray, face: Face | None) -> PupilReading:
        with self._lock:
            latest = self._latest
        if latest is None or time.monotonic() - latest[0] > self.max_age_s:
            return PupilReading(
                False, unit=self.unit, source=self.name, note="No recent valid tracker sample."
            )
        return PupilReading(
            True,
            value=latest[1],
            unit=self.unit,
            confidence=1.0,
            source=self.name,
            low_confidence=False,
            note="Infrared eye tracker. " + LIGHTING_CAVEAT.split(";")[0] + ".",
        )

    def close(self) -> None:
        try:
            self.tracker.unsubscribe_from(self._tr.EYETRACKER_GAZE_DATA, self._on_gaze)
        except Exception as e:  # pragma: no cover - hardware specific
            log.warning("Could not unsubscribe from tracker: %s", e)


def make_provider(name: str, **kwargs) -> PupilProvider:
    if name == "webcam":
        return WebcamPupilEstimator(**kwargs)
    if name == "tobii":
        return TobiiPupilProvider(**kwargs)
    if name == "none":
        return NullPupilProvider()
    raise ValueError(f"Unknown pupil provider {name!r} (webcam, tobii, none)")
