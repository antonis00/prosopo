"""End-to-end smoke test: train -> checkpoint -> evaluate -> inference -> API."""

import json

import cv2
import numpy as np
from fastapi.testclient import TestClient

from prosopo.evaluate import evaluate_checkpoint
from prosopo.inference import Predictor, draw


def test_training_writes_artifacts(trained):
    out, result = trained
    assert (out / "config.yaml").exists()
    assert (out / "checkpoints" / "best.ckpt").exists()
    assert set(result["test"]) >= {"acc", "macro_f1", "ci95"}
    assert json.loads((out / "result.json").read_text())["best_checkpoint"]
    assert (out / "eval_test" / "confusion_matrix.png").exists()


def test_evaluate_checkpoint(trained, synthetic_manifest):
    out, _ = trained
    r = evaluate_checkpoint(
        out / "checkpoints" / "best.ckpt", synthetic_manifest, "val", num_workers=0, device="cpu"
    )
    assert r["n"] == 16
    assert 0.0 <= r["acc"] <= 1.0


def test_predictor_and_api(trained):
    out, _ = trained
    p = Predictor(out / "checkpoints" / "best.ckpt", device="cpu", detector_backend="haar")
    probs, _va = p.predict_crops([np.zeros((48, 48, 3), np.uint8)] * 2)
    assert probs.shape == (2, 8)
    blank = np.zeros((120, 160, 3), np.uint8)
    assert p.predict(blank) == []
    assert draw(blank, []).shape == blank.shape

    from prosopo.serve import api

    api.set_predictor(p)
    client = TestClient(api.app)
    _ok, buf = cv2.imencode(".png", blank)
    r = client.post("/predict", files={"file": ("x.png", buf.tobytes(), "image/png")})
    assert r.status_code == 200
    assert r.json() == {"faces": []}
    assert (
        client.post("/predict", files={"file": ("x.png", b"junk", "image/png")}).status_code == 400
    )
    assert client.get("/health").json()["detector"] == "haar"
