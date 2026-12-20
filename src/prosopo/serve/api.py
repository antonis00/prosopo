"""REST API.

PROSOPO_CHECKPOINT=path/to/best.ckpt uv run uvicorn prosopo.serve.api:app --port 8000
curl -F file=@face.jpg localhost:8000/predict

Uploads are limited to ``MAX_BYTES`` (bodies over ``MAX_BODY`` are rejected before parsing and
never spooled to disk) and ``MAX_PIXELS`` decoded pixels; images whose longer side exceeds
``MAX_SIDE`` are downscaled before face detection and the boxes are mapped back to the original
image coordinates. Responses carry ``Cache-Control: no-store``; images are never written to
disk.
"""

from __future__ import annotations

import os
import threading
from contextlib import asynccontextmanager
from dataclasses import replace
from typing import Annotated

from fastapi import FastAPI, File, HTTPException, UploadFile

from prosopo import __version__
from prosopo.inference import Predictor
from prosopo.serve.uploads import (
    BodySizeLimit,
    Message,
    Receive,
    Scope,
    Send,
    decode_image,
    downscale,
    keep_multipart_in_memory,
)

_state: dict[str, Predictor] = {}
_lock = threading.Lock()  # one inference at a time: the model and detector are not thread-safe
MAX_BYTES = 10 * 1024 * 1024
MAX_BODY = MAX_BYTES + 64 * 1024  # multipart boundary and headers
MAX_PIXELS = 40_000_000  # e.g. 8000 x 5000; a decoded BGR image of this size is ~120 MB
MAX_SIDE = 1920  # detection runs on at most this resolution
keep_multipart_in_memory(MAX_BODY)


def set_predictor(predictor: Predictor) -> None:
    _state["predictor"] = predictor


@asynccontextmanager
async def lifespan(_: FastAPI):
    if "predictor" not in _state:
        ckpt = os.environ.get("PROSOPO_CHECKPOINT")
        if not ckpt:
            raise RuntimeError("Set PROSOPO_CHECKPOINT to a trained checkpoint path")
        set_predictor(Predictor(ckpt))
    yield


app = FastAPI(title="Facial expression recognition", version=__version__, lifespan=lifespan)


class _NoStore:
    """Add ``Cache-Control: no-store`` (and ``nosniff``) to every response."""

    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        async def send_with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = [
                    (k, v)
                    for k, v in message.get("headers", [])
                    if k.lower() not in (b"cache-control", b"x-content-type-options")
                ]
                headers += [
                    (b"cache-control", b"no-store"),
                    (b"x-content-type-options", b"nosniff"),
                ]
                message["headers"] = headers
            await send(message)

        await self.app(scope, receive, send_with_headers)


# Added last = outermost: the size check runs before anything reads the body.
app.add_middleware(_NoStore)
app.add_middleware(BodySizeLimit, max_body=MAX_BODY)


@app.get("/health")
def health() -> dict:
    p = _state.get("predictor")
    return {"status": "ok" if p else "loading", "detector": p.detector.backend if p else None}


@app.post("/predict")
def predict(file: Annotated[UploadFile, File()]) -> dict:
    """Sync endpoint: FastAPI runs it in the threadpool, so inference never blocks the event
    loop; the lock serialises access to the shared predictor."""
    predictor = _state.get("predictor")
    if predictor is None:
        raise HTTPException(503, "Model not loaded")
    data = file.file.read(MAX_BYTES + 1)
    img = decode_image(data, MAX_BYTES, MAX_PIXELS)
    del data
    small, scale = downscale(img, MAX_SIDE)
    with _lock:
        faces = predictor.predict(small)
    if scale != 1.0:
        faces = [replace(f, box=_unscale(f.box, scale)) for f in faces]
    return {"faces": [f.to_dict() for f in faces]}


def _unscale(box: tuple[int, int, int, int], scale: float) -> tuple[int, int, int, int]:
    x, y, w, h = box
    return round(x / scale), round(y / scale), round(w / scale), round(h / scale)
