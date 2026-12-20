"""YuNet download: pinned URL, timeout, SHA-256 verification (no network access)."""

from __future__ import annotations

import hashlib
import io

import pytest

import prosopo.data.face as face


class _Resp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


@pytest.fixture
def fake_download(tmp_path, monkeypatch):
    monkeypatch.setattr(face, "CACHE_DIR", tmp_path)
    calls = []

    def install(payload: bytes):
        def urlopen(url, timeout=None):
            calls.append((url, timeout))
            return _Resp(payload)

        monkeypatch.setattr(face.urllib.request, "urlopen", urlopen)
        return calls

    return install


def test_url_is_pinned_to_a_commit():
    assert "/raw/main/" not in face.YUNET_URL
    assert face.YUNET_COMMIT in face.YUNET_URL
    assert face.YUNET_SHA256 is None or len(face.YUNET_SHA256) == 64


def test_download_verified_and_cached(fake_download, monkeypatch, tmp_path):
    payload = b"fake onnx model"
    monkeypatch.setattr(face, "YUNET_SHA256", hashlib.sha256(payload).hexdigest())
    calls = fake_download(payload)
    path = face._ensure_yunet()
    assert path.read_bytes() == payload
    assert calls == [(face.YUNET_URL, face.DOWNLOAD_TIMEOUT_S)]
    assert face.DOWNLOAD_TIMEOUT_S == 10
    face._ensure_yunet()  # cached: no second download
    assert len(calls) == 1


def test_download_with_wrong_hash_is_rejected(fake_download, tmp_path):
    fake_download(b"tampered")
    with pytest.raises(RuntimeError, match="SHA-256"):
        face._ensure_yunet()
    assert list(tmp_path.iterdir()) == []  # neither the model nor a partial file is left


def test_corrupt_cache_falls_back_to_haar(tmp_path, monkeypatch):
    monkeypatch.setattr(face, "CACHE_DIR", tmp_path)
    (tmp_path / "face_detection_yunet_2023mar.onnx").write_bytes(b"not onnx")
    with pytest.raises(RuntimeError, match="SHA-256"):
        face._ensure_yunet()
    assert face.FaceDetector("auto").backend == "haar"
    with pytest.raises(RuntimeError):
        face.FaceDetector("yunet")


def test_unknown_hash_skips_check(fake_download, monkeypatch):
    monkeypatch.setattr(face, "YUNET_SHA256", None)
    fake_download(b"anything")
    assert face._ensure_yunet().read_bytes() == b"anything"
