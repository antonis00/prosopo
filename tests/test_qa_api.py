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


# --- upload hardening ---------------------------------------------------------------------


def test_predict_is_sync_endpoint_with_lock():
    import inspect

    route = next(r for r in api.app.routes if getattr(r, "path", None) == "/predict")
    assert not inspect.iscoroutinefunction(route.endpoint)  # runs in the threadpool
    assert hasattr(api._lock, "acquire")


def test_responses_are_not_cacheable(client):
    assert client.get("/health").headers["cache-control"] == "no-store"
    r = _post(client, b"junk")
    assert r.status_code == 400
    assert r.headers["cache-control"] == "no-store"


def test_declared_oversized_body_rejected_before_parsing(client, monkeypatch):
    from starlette.formparsers import MultiPartParser

    def boom(*a, **k):
        raise AssertionError("body was parsed")

    monkeypatch.setattr(MultiPartParser, "parse", boom)
    body = b"x" * (api.MAX_BODY + 1)
    r = client.post(
        "/predict",
        content=body,
        headers={"content-type": "multipart/form-data; boundary=abc"},
    )
    assert r.status_code == 413
    assert r.headers["cache-control"] == "no-store"


def test_chunked_oversized_body_is_cut_off(client):
    # A generator body is sent with Transfer-Encoding: chunked, i.e. without Content-Length,
    # so only the streaming cap can stop it.
    chunk = b"x" * (1024 * 1024)

    def gen():
        for _ in range(api.MAX_BODY // len(chunk) + 50):
            yield chunk

    r = client.post(
        "/predict", content=gen(), headers={"content-type": "multipart/form-data; boundary=abc"}
    )
    assert r.status_code == 413
    assert "too large" in r.json()["detail"]


def test_malformed_content_length_413():
    from prosopo.serve.uploads import BodySizeLimit

    sent = []

    async def app(scope, receive, send):
        raise AssertionError("app must not run")

    async def send(m):
        sent.append(m)

    async def receive():
        return {"type": "http.request", "body": b""}

    import asyncio

    mw = BodySizeLimit(app, 100)
    scope = {"type": "http", "method": "POST", "headers": [(b"content-length", b"12x")]}
    asyncio.run(mw(scope, receive, send))
    assert sent[0]["status"] == 413


def test_uploads_stay_in_memory():
    from starlette.formparsers import MultiPartParser

    assert MultiPartParser.spool_max_size >= api.MAX_BODY


def test_decompression_bomb_rejected_without_decoding(client, monkeypatch):
    # A tiny PNG that declares a huge canvas: rejected from the header, never decoded.
    import struct
    import zlib

    big = _png(np.zeros((1, 1, 3), np.uint8))
    w = h = 20_000  # 400 MP > MAX_PIXELS
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    chunk = b"IHDR" + ihdr
    bomb = (
        big[:8]
        + struct.pack(">I", len(ihdr))
        + chunk
        + struct.pack(">I", zlib.crc32(chunk))
        + big[33:]
    )

    def no_decode(*a, **k):
        raise AssertionError("decoded")

    import prosopo.serve.uploads as uploads

    monkeypatch.setattr(uploads.cv2, "imdecode", no_decode)
    r = _post(client, bomb)
    assert r.status_code == 413
    assert "pixels" in r.json()["detail"]


def test_large_image_is_downscaled_and_boxes_mapped_back(client, predictor, monkeypatch):
    from prosopo.data.face import Face

    seen = {}

    def detect(img):
        seen["shape"] = img.shape
        return [Face((100, 50, 200, 200), 0.9)]

    monkeypatch.setattr(predictor.detector, "detect", detect)
    img = np.full((1500, api.MAX_SIDE * 2, 3), 128, np.uint8)
    r = _post(client, _png(img))
    assert r.status_code == 200
    assert max(seen["shape"][:2]) == api.MAX_SIDE
    (face,) = r.json()["faces"]
    assert face["box"] == [200, 100, 400, 400]  # scale 0.5 undone
