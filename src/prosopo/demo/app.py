"""Classroom "polygraph" demo server.

    uv run python -m prosopo.demo.app --ckpt path/to/best.ckpt   # http://127.0.0.1:8001

The server is stateless: ``POST /api/frame`` measures one JPEG frame, and the browser keeps the
session (time series, baseline, rounds) and posts it back to ``/api/baseline``,
``/api/analyze``, ``/api/score`` and ``/api/rppg``, which run the documented signal processing
in :mod:`prosopo.demo.signals` and :mod:`prosopo.demo.signals_rppg`. ``POST /api/explain``
returns an on-demand saliency heatmap (:mod:`prosopo.demo.explain`). Voice analysis runs in
the browser (``static/voice-dsp.js``, mirrored in :mod:`prosopo.demo.voice`).

Privacy by design: the server never writes frames, audio or results anywhere (uploads are
parsed in memory, nothing is logged but the request line), every response carries
``Cache-Control: no-store``, and the Content-Security-Policy only allows the page's own origin.
Educational demo: facial signals cannot reliably detect lies.
"""

from __future__ import annotations

import argparse
import logging
import math
import os
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any, Literal

import cv2
import numpy as np
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.formparsers import MultiPartParser

from prosopo import __version__
from prosopo.data.face import align_face
from prosopo.demo import DISCLAIMER, voice
from prosopo.demo import explain as xai
from prosopo.demo import signals_rppg as rppg
from prosopo.demo.pupil import PupilProvider, WebcamPupilEstimator, make_provider
from prosopo.demo.signals import (
    ALL_FEATURES,
    DEFAULT_WEIGHTS,
    FEATURES,
    OPTIONAL_FEATURES,
    SD_FLOOR,
    Z_CLIP,
    Baseline,
    MicroParams,
    Series,
    derive,
    fit_baseline,
    score_span,
    scoreboard,
)
from prosopo.labels import expression_probs_to_sentiment

log = logging.getLogger(__name__)

STATIC = Path(__file__).parent / "static"
MAX_BYTES = 4 * 1024 * 1024  # one frame; a 1280 px JPEG is ~0.2 MB
MAX_BODY = MAX_BYTES + 64 * 1024  # multipart overhead and form fields
MAX_FRAMES = 20_000  # ~11 minutes at 30 fps per request
MAX_RPPG_SAMPLES = 4_000  # ~2 minutes at 30 fps
CSP = (
    "default-src 'self'; img-src 'self' data: blob:; media-src 'self' blob: mediastream:; "
    "style-src 'self' 'unsafe-inline'; script-src 'self'; connect-src 'self'; object-src 'none'; "
    "base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
)
PERMISSIONS_POLICY = "camera=(self), microphone=(self), geolocation=(), payment=(), usb=()"
# Keep multipart uploads in memory: Starlette spools file parts larger than this to a temporary
# file on disk. Bodies larger than MAX_BODY are rejected before parsing (see middleware), so
# raising the threshold to MAX_BODY means no upload ever touches the disk.
MultiPartParser.spool_max_size = max(MultiPartParser.spool_max_size, MAX_BODY)
PRIVACY = {
    "local_only": True,
    "stores_frames": False,
    "stores_audio": False,
    "stores_results": False,
    "audio_leaves_browser": False,
    "statement": (
        "Runs locally. Frames are analysed in memory and discarded; audio is analysed in the "
        "browser and never uploaded; nothing is written to disk. Export happens only in the "
        "browser, after the operator enables it."
    ),
}


class _State:
    def __init__(self) -> None:
        self.predictor: Any = None
        self.pupil: PupilProvider = WebcamPupilEstimator()
        self.lock = threading.Lock()


_state = _State()


def configure(predictor: Any, pupil: PupilProvider | None = None) -> None:
    """Install the predictor (a :class:`prosopo.inference.Predictor`) and pupil provider."""
    _state.predictor = predictor
    if pupil is not None:
        _state.pupil = pupil


@asynccontextmanager
async def lifespan(_: FastAPI):
    if _state.predictor is None:
        ckpt = os.environ.get("PROSOPO_CHECKPOINT")
        if not ckpt:
            raise RuntimeError("Pass --ckpt or set PROSOPO_CHECKPOINT to a trained checkpoint")
        from prosopo.inference import Predictor

        configure(
            Predictor(ckpt, detector_backend=os.environ.get("PROSOPO_DETECTOR", "auto")),
            make_provider(os.environ.get("PROSOPO_DEMO_PUPIL", "webcam")),
        )
    yield


app = FastAPI(title="prosopo classroom polygraph demo", version=__version__, lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC), name="static")


_UPLOAD_PATHS = ("/api/frame", "/api/explain")


@app.middleware("http")
async def security_headers(request, call_next):
    response = None
    if request.method == "POST":
        length = request.headers.get("content-length")
        if length is None and request.url.path in _UPLOAD_PATHS:
            response = JSONResponse({"detail": "Content-Length required"}, status_code=411)
        elif length is not None and (not length.isdigit() or int(length) > MAX_BODY):
            response = JSONResponse({"detail": "Request body too large"}, status_code=413)
    if response is None:
        response = await call_next(request)
    response.headers["Content-Security-Policy"] = CSP
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Cache-Control"] = "no-store"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Permissions-Policy"] = PERMISSIONS_POLICY
    response.headers["Cross-Origin-Opener-Policy"] = "same-origin"
    return response


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(STATIC / "index.html", media_type="text/html")


def _classes() -> list[str]:
    p = _state.predictor
    return list(p.class_names) if p is not None else []


@app.get("/api/health")
def health() -> dict:
    p = _state.predictor
    return {
        "status": "ok" if p is not None else "loading",
        "version": __version__,
        "detector": p.detector.backend if p is not None else None,
        "classes": _classes(),
        "pupil": _state.pupil.describe(),
        "index": {
            "features": list(FEATURES),
            "optional_features": list(OPTIONAL_FEATURES),
            "weights": DEFAULT_WEIGHTS,
            "sd_floor": SD_FLOOR,
            "z_clip": Z_CLIP,
            "micro": MicroParams().__dict__,
        },
        "rppg": {
            "methods": sorted(rppg.METHODS),
            "bpm_range": [rppg.BPM_LO, rppg.BPM_HI],
            "min_fps": rppg.MIN_FPS,
            "borderline_fps": rppg.BORDERLINE_FPS,
            "min_window_s": rppg.MIN_WINDOW_S,
        },
        "voice": {
            "frame_s": voice.FRAME_S,
            "hop_s": voice.HOP_S,
            "f0_range": [voice.F0_MIN, voice.F0_MAX],
            "min_pause_s": voice.MIN_PAUSE_S,
            "runs_in": "browser",
        },
        "explain": {"methods": list(xai.METHODS)},
        "privacy": PRIVACY,
        "max_upload_bytes": MAX_BYTES,
        "disclaimer": DISCLAIMER,
    }


def _measure(img: np.ndarray) -> dict:
    p = _state.predictor
    t0 = time.perf_counter()
    with _state.lock:
        faces = p.detector.detect(img)
        face = faces[0] if faces else None  # detector sorts by area: largest first
        if face is not None:
            crop = cv2.cvtColor(align_face(img, face, p.size), cv2.COLOR_BGR2RGB)
            probs_t, va_t = p.predict_crops([crop])
    out: dict[str, Any] = {
        "detector": p.detector.backend,
        "classes": list(p.class_names),
        "image": {"width": int(img.shape[1]), "height": int(img.shape[0])},
        "n_faces": len(faces),
        "face": None,
    }
    if face is not None:
        probs = probs_t[0]
        sent = expression_probs_to_sentiment(probs)
        i = int(probs.argmax())
        out["face"] = {
            "box": [int(v) for v in face.box],
            "score": float(face.score),
            "landmarks": (
                None
                if face.landmarks is None
                else [[float(x), float(y)] for x, y in face.landmarks]
            ),
            "expression": p.class_names[i],
            "confidence": float(probs[i]),
            "probs": [float(v) for v in probs],
            "valence": float(va_t[0, 0]),
            "arousal": float(va_t[0, 1]),
            "sentiment_score": float(sent[2] - sent[0]),
        }
    if face is not None:
        rois = rppg.skin_rois(face.box, face.landmarks)
        rgb, n_px = rppg.roi_mean_rgb(img, rois)
        out["rppg"] = {"rgb": rgb, "rois": [list(r) for r in rois], "n_pixels": n_px}
    else:
        out["rppg"] = None
    try:
        out["pupil"] = _state.pupil.measure(img, face).to_dict()
    except Exception as e:  # a flaky provider must not break the frame loop
        log.warning("Pupil provider failed: %s", e)
        out["pupil"] = {"available": False, "note": f"Pupil provider error: {e}"}
    out["latency_ms"] = (time.perf_counter() - t0) * 1000
    return out


def _decode(file: UploadFile) -> np.ndarray:
    """Decode an uploaded image in memory (never written to disk)."""
    if _state.predictor is None:
        raise HTTPException(503, "Model not loaded")
    data = file.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, f"Image larger than {MAX_BYTES // (1024 * 1024)} MB")
    if not data:
        raise HTTPException(400, "Empty upload")
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    del data
    if img is None:
        raise HTTPException(400, "Could not decode image")
    return img


@app.post("/api/frame")
def frame(file: Annotated[UploadFile, File()]) -> dict:
    """Measure one frame (JPEG/PNG). Sync endpoint: runs in the threadpool."""
    return _measure(_decode(file))


@app.post("/api/explain")
def explain(
    file: Annotated[UploadFile, File()],
    target: Annotated[str | None, Form()] = None,
    method: Annotated[Literal["smoothgrad", "occlusion"], Form()] = "smoothgrad",
    samples: Annotated[int, Form(ge=1, le=32)] = 8,
) -> dict:
    """Saliency heatmap for the largest face: which pixels drive the target class.

    Runs on demand (it costs ``samples`` forward and backward passes, or ~100 forward
    passes for occlusion). ``target`` is a class name; default: the predicted class. Returns
    the heatmap warped back onto the frame as an RGBA PNG (same size as the upload), the
    aligned crop with the heatmap blended in, and a coarse 16x16 grid.
    """
    img = _decode(file)
    p = _state.predictor
    classes = list(p.class_names)
    if target is not None and target not in classes:
        raise HTTPException(400, f"target must be one of {classes}")
    t0 = time.perf_counter()
    with _state.lock:
        faces = p.detector.detect(img)
        if not faces:
            raise HTTPException(422, "No face found in the frame")
        face = faces[0]
        crop = cv2.cvtColor(align_face(img, face, p.size), cv2.COLOR_BGR2RGB)
        x = p.transform(crop).to(p.device)
        model = p.module.model
        was_training = model.training
        model.eval()
        try:
            with torch.no_grad():
                probs = xai.logits_of(model(x.unsqueeze(0))).float().softmax(-1)[0].cpu()
            ti = classes.index(target) if target is not None else int(probs.argmax())
            kw = {"n_samples": samples} if method == "smoothgrad" else {}
            heat = xai.explain(model, x, ti, method, **kw)
        finally:
            model.train(was_training)
    matrix = xai.align_matrix(face.box, face.landmarks, p.size)
    on_frame = xai.to_frame(heat, matrix, img.shape[:2])
    return {
        "method": method,
        "samples": samples if method == "smoothgrad" else None,
        "target": classes[ti],
        "target_prob": float(probs[ti]),
        "predicted": classes[int(probs.argmax())],
        "probs": [float(v) for v in probs],
        "classes": classes,
        "box": [int(v) for v in face.box],
        "image": {"width": int(img.shape[1]), "height": int(img.shape[0])},
        "heatmap_png": xai.png_data_url(xai.colorize(on_frame)),
        "crop_png": xai.png_data_url(xai.blend(crop, heat)),
        "grid": xai.grid(heat),
        "elapsed_ms": (time.perf_counter() - t0) * 1000,
        "note": (
            "Shows which pixels the model's output for this class is most sensitive to. "
            "It explains the model, not the person."
        ),
    }


# --- Session analysis (stateless: the browser sends its own data) ---------------------------


class FrameIn(BaseModel):
    t: float  # seconds since session start
    probs: list[float] | None = None
    valence: float | None = None
    arousal: float | None = None
    box: list[float] | None = Field(None, min_length=4, max_length=4)
    landmarks: list[list[float]] | None = None
    pupil: float | None = None
    hr: float | None = None  # bpm (rPPG), browser-side latest usable estimate
    f0: float | None = None  # Hz, voice pitch near this frame (browser-side)
    pause: float | None = Field(None, ge=0, le=1)  # 1 inside a pause >= 250 ms


class BaselineIn(BaseModel):
    frames: list[FrameIn] = Field(max_length=MAX_FRAMES)
    classes: list[str] | None = None
    window_s: float = Field(3.0, gt=0.2, le=30)


class BaselineDict(BaseModel):
    mean: dict[str, float | None]
    sd: dict[str, float | None]
    n_windows: int = 0
    duration_s: float = 0.0
    window_s: float = Field(3.0, gt=0.2, le=30)
    fps: float = 0.0
    face_fraction: float = 0.0


class AnalyzeIn(BaseModel):
    frames: list[FrameIn] = Field(max_length=MAX_FRAMES)
    baseline: BaselineDict
    start: float
    end: float
    threshold: float = Field(50.0, ge=0, le=100)
    classes: list[str] | None = None
    weights: dict[str, float] | None = None


class RppgIn(BaseModel):
    t: list[float] = Field(max_length=MAX_RPPG_SAMPLES)
    rgb: list[list[float] | None] = Field(max_length=MAX_RPPG_SAMPLES)
    method: Literal["pos", "chrom"] = "pos"
    include_trace: bool = True


class ScoreIn(BaseModel):
    calls: list[Literal["lie", "truth"]] = Field(max_length=10_000)
    truths: list[Literal["lie", "truth"]] = Field(max_length=10_000)


def _series(frames: list[FrameIn], classes: list[str] | None) -> Series:
    classes = classes or _classes()
    if not classes:
        raise HTTPException(400, "Class names unknown: pass 'classes' or load a model")
    return Series.from_records([f.model_dump() for f in frames], classes)


def _clean(x: Any) -> Any:
    if isinstance(x, float):
        return x if math.isfinite(x) else None
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return [_clean(v) for v in x]
    return x


@app.post("/api/baseline")
def baseline(body: BaselineIn) -> dict:
    s = _series(body.frames, body.classes)
    b = fit_baseline(s, derive(s), window_s=body.window_s)
    usable = b.n_windows > 0 and b.face_fraction >= 0.5
    out = b.to_dict()
    out["usable"] = usable
    out["warning"] = (
        None
        if usable
        else "Face visible in under half of the calibration frames; recalibrate facing the camera."
    )
    return _clean(out)


@app.post("/api/analyze")
def analyze(body: AnalyzeIn) -> dict:
    if body.end < body.start:
        raise HTTPException(400, "end must be >= start")
    if body.weights and set(body.weights) - set(ALL_FEATURES):
        raise HTTPException(400, f"weights keys must be among {list(ALL_FEATURES)}")
    s = _series(body.frames, body.classes)
    base = Baseline.from_dict(body.baseline.model_dump())
    res = score_span(s, base, body.start, body.end, weights=body.weights)
    idx = res["index"]
    res["threshold"] = body.threshold
    res["call"] = None if idx is None else ("lie" if idx > body.threshold else "truth")
    return _clean(res)


@app.post("/api/rppg")
def pulse(body: RppgIn) -> dict:
    """Pulse rate from the browser's series of skin-ROI mean RGB (see signals_rppg)."""
    if len(body.t) != len(body.rgb):
        raise HTTPException(400, "t and rgb must have the same length")
    if any(c is not None and len(c) != 3 for c in body.rgb):
        raise HTTPException(400, "each rgb entry must be [r, g, b] or null")
    rgb = np.array([c if c is not None else [math.nan] * 3 for c in body.rgb], dtype=np.float64)
    res = rppg.estimate(np.asarray(body.t, dtype=np.float64), rgb.reshape(-1, 3), body.method)
    out = res.to_dict()
    if not body.include_trace:
        out["trace_t"], out["trace"] = [], []
    return _clean(out)


@app.post("/api/score")
def score(body: ScoreIn) -> dict:
    if len(body.calls) != len(body.truths):
        raise HTTPException(400, "calls and truths must have the same length")
    return scoreboard(body.calls, body.truths)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--ckpt", default=os.environ.get("PROSOPO_CHECKPOINT"))
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8001)
    ap.add_argument("--device", default=None)
    ap.add_argument("--detector", default="auto", choices=["auto", "yunet", "haar"])
    ap.add_argument("--pupil", default="webcam", choices=["webcam", "tobii", "none"])
    ap.add_argument("--tobii-address", default=None, help="eye-tracker address (tobii only)")
    args = ap.parse_args()
    if not args.ckpt:
        ap.error("--ckpt is required (or set PROSOPO_CHECKPOINT)")

    import uvicorn

    from prosopo.inference import Predictor

    logging.basicConfig(level=logging.INFO)
    kwargs = {"address": args.tobii_address} if args.pupil == "tobii" else {}
    pupil = make_provider(args.pupil, **kwargs)
    configure(Predictor(args.ckpt, device=args.device, detector_backend=args.detector), pupil)
    try:
        uvicorn.run(app, host=args.host, port=args.port)
    finally:
        pupil.close()


if __name__ == "__main__":
    main()
