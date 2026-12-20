"""QA: REST API edge cases (sizes, missing/invalid uploads, image formats, lifespan)."""

from __future__ import annotations

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from prosopo.inference import Predictor
from prosopo.serve import api


@pytest.fixture(scope="module")
def predictor(trained):
    out, _ = trained
    return Predictor(out / "checkpoints" / "best.ckpt", device="cpu", detector_backend="haar")


@pytest.fixture
def client(predictor):
    saved = dict(api._state)
    api.set_predictor(predictor)
    yield TestClient(api.app, raise_server_exceptions=False)
    api._state.clear()
    api._state.update(saved)


def _png(img: np.ndarray, ext: str = ".png") -> bytes:
    ok, buf = cv2.imencode(ext, img)
    assert ok
    return buf.tobytes()


def _post(client, data: bytes, name: str = "x.png", ctype: str = "image/png"):
    return client.post("/predict", files={"file": (name, data, ctype)})


def test_oversized_upload_rejected_413(client):
    r = _post(client, b"\0" * (api.MAX_BYTES + 1))
    assert r.status_code == 413
    assert "10 MB" in r.json()["detail"]


def test_upload_exactly_at_limit_is_not_413(client):
    # Not a valid image, but must reach the decoder rather than the size check.
    assert _post(client, b"\0" * api.MAX_BYTES).status_code == 400


def test_large_valid_image_under_limit_ok(client):
    img = np.random.default_rng(0).integers(0, 255, (900, 1200, 3), dtype=np.uint8)
    data = _png(img)
    assert len(data) < api.MAX_BYTES
    r = _post(client, data)
    assert r.status_code == 200
    assert isinstance(r.json()["faces"], list)


def test_missing_file_field_422(client):
    assert client.post("/predict").status_code == 422
    assert (
        client.post("/predict", files={"other": ("x.png", b"abc", "image/png")}).status_code == 422
    )
    assert client.post("/predict", data={"file": "not-a-file"}).status_code == 422


@pytest.mark.parametrize(
    "payload",
    [b"hello world", b"%PDF-1.4\n...", b"\x89PNG\r\n\x1a\n" + b"\0" * 32, b"GIF89a" + b"\0" * 20],
)
def test_non_image_400(client, payload):
    r = _post(client, payload, "x.txt", "text/plain")
    assert r.status_code == 400
    assert r.json()["detail"] == "Could not decode image"


@pytest.mark.xfail(
    reason=(
        "BUG: an empty upload makes cv2.imdecode raise cv2.error (empty buffer assertion) "
        "instead of returning None, so the API answers 500 instead of 400"
    ),
    strict=True,
)
def test_empty_file_400(client):
    assert _post(client, b"").status_code == 400


def test_wrong_method_and_route(client):
    assert client.get("/predict").status_code == 405
    assert client.get("/nope").status_code == 404


@pytest.mark.parametrize(
    "img,ext",
    [
        (np.zeros((60, 80), np.uint8), ".png"),  # grayscale
        (np.zeros((60, 80, 4), np.uint8), ".png"),  # RGBA
        (np.zeros((60, 80, 3), np.uint8), ".jpg"),
        (np.zeros((60, 80, 3), np.uint8), ".bmp"),
        (np.zeros((1, 1, 3), np.uint8), ".png"),  # degenerate size
    ],
)
def test_image_formats_decode(client, img, ext):
    r = _post(client, _png(img, ext), f"x{ext}")
    assert r.status_code == 200
    assert r.json() == {"faces": []}


def test_content_type_is_not_trusted(client):
    # Real PNG bytes labelled as text still work; junk labelled as PNG is rejected.
    assert (
        _post(client, _png(np.zeros((20, 20, 3), np.uint8)), "a.txt", "text/plain").status_code
        == 200
    )
    assert _post(client, b"junk", "a.png", "image/png").status_code == 400


def test_detected_face_payload_schema(client, predictor, monkeypatch):
    from prosopo.data.face import Face

    monkeypatch.setattr(predictor.detector, "detect", lambda img: [Face((2, 2, 30, 30), 0.95)])
    r = _post(client, _png(np.full((40, 40, 3), 128, np.uint8)))
    assert r.status_code == 200
    (face,) = r.json()["faces"]
    assert set(face) == {
        "box",
        "detector_score",
        "expression",
        "confidence",
        "probabilities",
        "sentiment",
        "sentiment_score",
        "valence",
        "arousal",
    }
    assert face["box"] == [2, 2, 30, 30]
    assert face["sentiment"] in {"negative", "neutral", "positive"}
    assert sum(face["probabilities"].values()) == pytest.approx(1.0, abs=1e-5)


def test_health_without_predictor_reports_loading():
    saved = dict(api._state)
    api._state.clear()
    try:
        r = TestClient(api.app).get("/health")  # no lifespan without context manager
        assert r.json() == {"status": "loading", "detector": None}
    finally:
        api._state.update(saved)


def test_lifespan_requires_checkpoint_env(monkeypatch):
    saved = dict(api._state)
    api._state.clear()
    monkeypatch.delenv("PROSOPO_CHECKPOINT", raising=False)
    try:
        with pytest.raises(RuntimeError, match="PROSOPO_CHECKPOINT"), TestClient(api.app):
            pass
    finally:
        api._state.update(saved)


def test_lifespan_loads_checkpoint_from_env(trained, monkeypatch, tmp_path):
    import prosopo.data.face as face

    # Corrupt cached YuNet model -> deterministic Haar fallback with no network access.
    (tmp_path / "face_detection_yunet_2023mar.onnx").write_bytes(b"not onnx")
    monkeypatch.setattr(face, "CACHE_DIR", tmp_path)
    out, _ = trained
    monkeypatch.setenv("PROSOPO_CHECKPOINT", str(out / "checkpoints" / "best.ckpt"))
    saved = dict(api._state)
    api._state.clear()
    try:
        with TestClient(api.app) as c:
            assert c.get("/health").json() == {"status": "ok", "detector": "haar"}
            assert _post(c, _png(np.zeros((30, 30, 3), np.uint8))).status_code == 200
    finally:
        api._state.clear()
        api._state.update(saved)
