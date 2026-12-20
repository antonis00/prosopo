"""REST API.

PROSOPO_CHECKPOINT=path/to/best.ckpt uv run uvicorn prosopo.serve.api:app --port 8000
curl -F file=@face.jpg localhost:8000/predict
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile

from prosopo import __version__
from prosopo.inference import Predictor

_state: dict[str, Predictor] = {}
MAX_BYTES = 10 * 1024 * 1024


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


@app.get("/health")
def health() -> dict:
    p = _state.get("predictor")
    return {"status": "ok" if p else "loading", "detector": p.detector.backend if p else None}


@app.post("/predict")
async def predict(file: UploadFile = File(...)) -> dict:
    data = await file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "Image larger than 10 MB")
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, "Could not decode image")
    faces = _state["predictor"].predict(img)
    return {"faces": [f.to_dict() for f in faces]}
