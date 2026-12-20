"""Classroom polygraph demo: signal processing, rPPG, voice, explanations and API endpoints."""

from __future__ import annotations

import base64
import builtins
import io
import json
import math
import os
import shutil
import subprocess
import sys
import types
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
from torch import nn

from prosopo.data.face import Face, align_face
from prosopo.demo import explain as xai
from prosopo.demo import pupil as pupil_mod
from prosopo.demo import signals as sig
from prosopo.demo import signals_rppg as rppg
from prosopo.demo import voice
from prosopo.labels import EXPRESSIONS

STATIC = Path(sig.__file__).parent / "static"

CLASSES = list(EXPRESSIONS)
HAPPY = CLASSES.index("happy")


# --- synthetic series helpers --------------------------------------------------------------


def neutral_probs(n: int, rng=None, noise: float = 0.0) -> np.ndarray:
    p = np.full((n, len(CLASSES)), 0.02)
    p[:, 0] = 1 - 0.02 * (len(CLASSES) - 1)
    if rng is not None and noise:
        p[:, HAPPY] += rng.uniform(0, noise, n)
        p /= p.sum(1, keepdims=True)
    return p


def with_spike(fps: float, total_s: float, start_s: float, dur_s: float, level: float = 0.7):
    t = np.arange(0, total_s, 1 / fps)
    p = neutral_probs(len(t))
    on = (t >= start_s) & (t < start_s + dur_s - 1e-9)
    p[on, HAPPY] = level
    p[on, 0] = 1 - level - 0.02 * (len(CLASSES) - 2)
    return t, p


# --- micro-expressions ---------------------------------------------------------------------


@pytest.mark.parametrize("dur", [0.05, 0.2, 0.45])
def test_micro_detects_spike_of_known_duration(dur):
    t, p = with_spike(fps=100, total_s=3.0, start_s=1.5, dur_s=dur)
    ev = sig.detect_micro_expressions(t, p, CLASSES)
    assert len(ev) == 1
    e = ev[0]
    assert e.type == "happy"
    assert e.onset == pytest.approx(1.5, abs=0.011)
    assert e.duration == pytest.approx(dur, abs=0.011)
    assert e.peak == pytest.approx(0.7)
    assert e.baseline == pytest.approx(0.02)


def test_micro_ignores_long_expressions_and_neutral():
    t, p = with_spike(fps=100, total_s=4.0, start_s=1.5, dur_s=1.0)
    assert sig.detect_micro_expressions(t, p, CLASSES) == []
    # A neutral spike is never an event.
    p2 = neutral_probs(len(t))
    p2[150:170, 0] = 1.0
    assert sig.detect_micro_expressions(t, p2, CLASSES) == []


def test_micro_missed_at_webcam_rate():
    # 30 ms at 30 fps covers at most one frame: dropped as classifier flicker.
    t, p = with_spike(fps=30, total_s=3.0, start_s=1.5, dur_s=0.03)
    assert sig.detect_micro_expressions(t, p, CLASSES) == []
    # 200 ms at 30 fps is seen, with duration quantised to the frame period.
    t, p = with_spike(fps=30, total_s=3.0, start_s=1.5, dur_s=0.2)
    (e,) = sig.detect_micro_expressions(t, p, CLASSES)
    assert e.duration == pytest.approx(0.2, abs=1 / 30 + 1e-6)


def test_micro_open_event_at_end_and_missing_face_dropped():
    t, p = with_spike(fps=100, total_s=1.6, start_s=1.5, dur_s=0.3)  # never ends
    assert sig.detect_micro_expressions(t, p, CLASSES) == []
    t, p = with_spike(fps=100, total_s=3.0, start_s=1.5, dur_s=0.2)
    p[160] = np.nan  # face lost mid-event
    assert sig.detect_micro_expressions(t, p, CLASSES) == []


def test_micro_small_rise_below_threshold_ignored():
    t, p = with_spike(fps=100, total_s=3.0, start_s=1.5, dur_s=0.2, level=0.2)
    assert sig.detect_micro_expressions(t, p, CLASSES) == []


# --- volatility and head motion ------------------------------------------------------------


def test_volatility_full_switch_per_second():
    t = np.array([0.0, 0.1, 0.2, 1.0])
    p = np.array([[1, 0], [0, 1], [0, 1], [1, 0]], dtype=float)
    v = sig.volatility(t, p)
    assert math.isnan(v[0])
    assert v[1] == pytest.approx(10.0)  # TV distance 1 over 0.1 s
    assert v[2] == pytest.approx(0.0)
    assert math.isnan(v[3])  # gap of 0.8 s > MAX_GAP_S


def test_head_motion_normalised_by_face_size():
    t = np.array([0.0, 0.1, 0.2])
    boxes = np.array([[100, 100, 50, 50], [105, 100, 50, 50], [210, 200, 100, 100]], float)
    m = sig.head_motion(t, boxes)
    assert math.isnan(m[0])
    assert m[1] == pytest.approx(5 / 50 / 0.1)
    # Scale-invariant for the same relative motion when using landmarks.
    lm = np.zeros((3, 5, 2))
    lm[1] += [5, 0]
    lm[2] = lm[1] + [5, 0]
    m2 = sig.head_motion(t, boxes, lm)
    assert m2[1] == pytest.approx(1.0)
    assert m2[2] == pytest.approx(5 / 75 / 0.1)


# --- baseline, z-scores and index -----------------------------------------------------------


def make_series(n: int, fps: float = 20.0, seed: int = 0, arousal: float = 0.0) -> sig.Series:
    rng = np.random.default_rng(seed)
    recs = []
    for i in range(n):
        p = neutral_probs(1, rng, 0.05)[0]
        recs.append(
            {
                "t": i / fps,
                "probs": p.tolist(),
                "valence": 0.0,
                "arousal": arousal + rng.normal(0, 0.05),
                "box": [100 + rng.normal(0, 0.5), 100, 80, 80],
                "landmarks": None,
                "pupil": 0.4 + rng.normal(0, 0.01),
            }
        )
    return sig.Series.from_records(recs, CLASSES)


def test_series_from_records_handles_missing_and_order():
    s = sig.Series.from_records(
        [{"t": 1.0}, {"t": 0.0, "probs": [1] + [0] * 7, "box": [0, 0, 10, 10]}, {"t": 1.0}],
        CLASSES,
    )
    assert s.t.tolist() == [0.0, 1.0]
    assert np.isnan(s.probs[1]).all() and s.probs[0, 0] == 1
    assert np.isnan(s.pupil).all()


def test_baseline_and_zscores():
    s = make_series(400)
    b = sig.fit_baseline(s)
    assert b.n_windows > 10
    assert b.mean["arousal"] == pytest.approx(0.0, abs=0.02)
    assert b.face_fraction == 1.0
    assert b.fps == pytest.approx(20.0, rel=0.01)
    z = sig.zscores({**b.mean}, b)
    assert all(abs(z[k]) < 1e-9 for k in sig.FEATURES)
    # Optional channels without data (no rPPG / microphone) are NaN, i.e. skipped.
    assert all(math.isnan(z[k]) for k in sig.OPTIONAL_FEATURES)
    # SD floor: a feature 1 floor above baseline gives z = 1 when the baseline sd is tiny.
    b.sd["arousal"] = 0.0
    z = sig.zscores({**b.mean, "arousal": b.mean["arousal"] + sig.SD_FLOOR["arousal"]}, b)
    assert z["arousal"] == pytest.approx(1.0)
    # Clipping and missing values.
    z = sig.zscores({**b.mean, "arousal": 100.0, "pupil": math.nan}, b)
    assert z["arousal"] == sig.Z_CLIP
    assert math.isnan(z["pupil"])


def test_baseline_dict_round_trip():
    b = sig.fit_baseline(make_series(200))
    b2 = sig.Baseline.from_dict(b.to_dict())
    assert b2.mean == pytest.approx(b.mean, nan_ok=True)
    assert b2.window_s == b.window_s


def test_index_monotone_and_neutral_at_baseline():
    assert sig.deception_index({}) == 50.0
    zero = dict.fromkeys(sig.FEATURES, 0.0)
    assert sig.deception_index(zero) == pytest.approx(50.0)
    for k in sig.FEATURES:
        prev = -1.0
        for v in np.linspace(-4, 4, 17):
            idx = sig.deception_index({**zero, k: float(v)})
            assert idx > prev
            prev = idx
    # NaN channels are skipped, not treated as zero.
    assert sig.deception_index({"arousal": 1.0, "pupil": math.nan}) == pytest.approx(
        100 * sig.normal_cdf(1.0)
    )
    assert 0 <= sig.deception_index(dict.fromkeys(sig.FEATURES, -4.0)) < 1
    assert 99 < sig.deception_index(dict.fromkeys(sig.FEATURES, 4.0)) <= 100


def test_score_span_rises_with_arousal():
    base = make_series(400, seed=1)
    b = sig.fit_baseline(base)
    calm = make_series(200, seed=2)
    hot = make_series(200, seed=2, arousal=0.5)
    r_calm = sig.score_span(calm, b, 0.0, 9.95)
    r_hot = sig.score_span(hot, b, 0.0, 9.95)
    assert 20 < r_calm["index"] < 80
    assert r_hot["index"] > r_calm["index"]
    assert r_hot["z"]["arousal"] == pytest.approx(sig.Z_CLIP)
    assert r_hot["n_windows"] > 1


def test_score_span_without_face_has_no_index():
    s = sig.Series.from_records([{"t": i / 10} for i in range(50)], CLASSES)
    b = sig.fit_baseline(make_series(200))
    r = sig.score_span(s, b, 0.0, 4.9)
    assert r["index"] is None
    assert r["n_windows"] == 0


def test_windows():
    assert sig.windows(0, 2, 3, 0.5) == [(0, 2)]
    w = sig.windows(0, 4.2, 3, 0.5)
    assert w[0] == (0.0, 3.0) and w[-1] == pytest.approx((1.2, 4.2))


# --- statistics ------------------------------------------------------------------------------


def test_binomial_test_reference_values():
    # Hand computed: P(X >= 8 | n=10) = (45 + 10 + 1) / 1024, doubled by symmetry.
    assert sig.binomial_test(8, 10) == pytest.approx(112 / 1024)
    assert sig.binomial_test(2, 10) == pytest.approx(112 / 1024)
    # sum_{k=15}^{20} C(20, k) = 21700.
    assert sig.binomial_test(15, 20) == pytest.approx(2 * 21700 / 2**20)
    assert sig.binomial_test(5, 10) == pytest.approx(1.0)
    assert sig.binomial_test(0, 0) == 1.0
    assert sig.binomial_test(10, 10) == pytest.approx(2 / 1024)
    # Non-symmetric null: P(X = 0 | n=3, p=0.1) = 0.729 is the most likely outcome.
    assert sig.binomial_test(0, 3, 0.1) == pytest.approx(1.0)
    # Outcomes no more likely than P(X=2)=0.027: {2, 3} -> 0.027 + 0.001.
    assert sig.binomial_test(2, 3, 0.1) == pytest.approx(0.028)
    with pytest.raises(ValueError):
        sig.binomial_test(4, 3)


def test_wilson_interval_reference_values():
    z = 1.959963984540054
    lo, hi = sig.wilson_interval(0, 10)
    assert lo == 0.0
    assert hi == pytest.approx(z**2 / (10 + z**2))  # closed form when k = 0
    lo, hi = sig.wilson_interval(8, 10)
    assert (lo, hi) == pytest.approx((0.4902, 0.9433), abs=1e-4)
    lo, hi = sig.wilson_interval(50, 100)
    assert lo + hi == pytest.approx(1.0)  # symmetric at p = 0.5
    assert hi - 0.5 == pytest.approx(
        z * 0.5 / math.sqrt(100) / (1 + z**2 / 100) * math.sqrt(1 + z**2 / 100), rel=1e-9
    )
    assert sig.wilson_interval(0, 0) == (0.0, 1.0)


def test_scoreboard_and_interpretation():
    calls = ["lie", "truth"] * 10
    truths = ["lie"] * 10 + ["truth"] * 10
    s = sig.scoreboard(calls, truths)
    assert s["rounds"] == 20 and s["correct"] == 10
    assert s["accuracy"] == 0.5
    assert s["p_value"] == pytest.approx(1.0)
    assert s["confusion"]["lie_called_lie"] == 5
    assert s["majority_baseline"] == 0.5
    assert "coin" in s["interpretation"]
    assert "Too few" in sig.scoreboard(["lie"], ["lie"])["interpretation"]
    assert "No rounds" in sig.scoreboard([], [])["interpretation"]
    hi = sig.scoreboard(["lie"] * 20, ["lie"] * 19 + ["truth"])
    assert "above chance" in hi["interpretation"] and "confound" in hi["interpretation"]
    with pytest.raises(ValueError):
        sig.scoreboard(["maybe"], ["lie"])


# --- pupil -----------------------------------------------------------------------------------


def synthetic_eyes(pupil_r: int, iris_r: int = 20) -> tuple[np.ndarray, Face]:
    img = np.full((300, 420, 3), 190, np.uint8)
    for cx in (105, 315):
        cv2.circle(img, (cx + 2, 151), iris_r, (110, 110, 110), -1, cv2.LINE_AA)
        cv2.circle(img, (cx + 2, 151), pupil_r, (20, 20, 20), -1, cv2.LINE_AA)
    img = cv2.GaussianBlur(img, (0, 0), 1.0)
    lm = np.array([[105, 150], [315, 150], [210, 200], [150, 240], [270, 240]], np.float32)
    return img, Face((50, 50, 320, 240), 1.0, lm)


@pytest.mark.parametrize("pupil_r", [5, 8, 12])
def test_webcam_pupil_ratio_on_synthetic_eyes(pupil_r):
    img, face = synthetic_eyes(pupil_r)
    r = pupil_mod.WebcamPupilEstimator().measure(img, face)
    assert r.available and r.low_confidence
    assert r.value == pytest.approx(pupil_r / 20, abs=0.05)
    assert "LOW CONFIDENCE" in r.note
    assert len(r.eyes) == 2
    assert r.eyes[0]["centre"] == pytest.approx([107, 151], abs=2)


def test_webcam_pupil_unavailable_cases():
    est = pupil_mod.WebcamPupilEstimator()
    img, face = synthetic_eyes(8)
    assert not est.measure(img, None).available
    r = est.measure(img, Face(face.box, 1.0, None))
    assert not r.available and "Haar" in r.note
    small = Face(face.box, 1.0, face.landmarks * 0.05)
    assert "too small" in est.measure(img, small).note
    # Uniform iris (no pupil contrast) -> not separable.
    flat = np.full((300, 420, 3), 190, np.uint8)
    for cx in (107, 317):
        cv2.circle(flat, (cx, 151), 20, (110, 110, 110), -1)
    r = est.measure(flat, face)
    assert not r.available


def test_tobii_stub_with_fake_sdk(monkeypatch):
    calls = {}

    class Tracker:
        address = "tet-tcp://fake"
        serial_number = "X"

        def subscribe_to(self, stream, cb, as_dictionary=False):
            calls["sub"] = (stream, as_dictionary)
            calls["cb"] = cb

        def unsubscribe_from(self, stream, cb):
            calls["unsub"] = stream

    fake = types.ModuleType("tobii_research")
    fake.EYETRACKER_GAZE_DATA = "gaze"
    fake.find_all_eyetrackers = lambda: [Tracker()]
    monkeypatch.setitem(sys.modules, "tobii_research", fake)

    p = pupil_mod.make_provider("tobii")
    assert calls["sub"] == ("gaze", True)
    assert not p.measure(None, None).available
    calls["cb"](
        {
            "left_pupil_diameter": 3.0,
            "left_pupil_validity": 1,
            "right_pupil_diameter": 5.0,
            "right_pupil_validity": 0,
        }
    )
    r = p.measure(None, None)
    assert r.available and r.value == pytest.approx(3.0) and r.unit == "mm"
    p.close()
    assert calls["unsub"] == "gaze"


def test_tobii_stub_without_sdk(monkeypatch):
    monkeypatch.setitem(sys.modules, "tobii_research", None)  # import raises ImportError
    with pytest.raises(RuntimeError, match="not installed"):
        pupil_mod.TobiiPupilProvider()


def test_unknown_provider():
    with pytest.raises(ValueError):
        pupil_mod.make_provider("nope")
    assert not pupil_mod.make_provider("none").measure(None, None).available


# --- API -------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def client(trained, tmp_path_factory):
    from fastapi.testclient import TestClient

    from prosopo.data import face as face_mod
    from prosopo.demo import app as app_mod
    from prosopo.inference import Predictor

    # Corrupt cached YuNet model: "auto" must fall back to Haar without network access.
    cache = tmp_path_factory.mktemp("cache")
    (cache / "face_detection_yunet_2023mar.onnx").write_bytes(b"not an onnx model")
    mp = pytest.MonkeyPatch()
    mp.setattr(face_mod, "CACHE_DIR", cache)
    out, _ = trained
    predictor = Predictor(out / "checkpoints" / "best.ckpt", device="cpu", detector_backend="auto")
    assert predictor.detector.backend == "haar"
    saved = (app_mod._state.predictor, app_mod._state.pupil)
    app_mod.configure(predictor, pupil_mod.WebcamPupilEstimator())
    yield TestClient(app_mod.app, raise_server_exceptions=False)
    app_mod._state.predictor, app_mod._state.pupil = saved
    mp.undo()


def face_like_jpeg() -> bytes:
    img = np.full((360, 480, 3), 120, np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


def test_index_page_served_offline(client):
    r = client.get("/")
    assert r.status_code == 200
    html = r.text
    assert "Educational demo. Facial signals cannot reliably detect lies." in html
    assert "http://" not in html and "https://" not in html  # no CDN / external assets
    assert "default-src 'self'" in r.headers["content-security-policy"]
    for asset in ("/static/app.js", "/static/style.css"):
        a = client.get(asset)
        assert a.status_code == 200
        assert "https://" not in a.text


def test_health(client):
    h = client.get("/api/health").json()
    assert h["status"] == "ok"
    assert h["detector"] == "haar"
    assert h["classes"] == CLASSES[: len(h["classes"])]
    assert h["pupil"]["name"] == "webcam" and h["pupil"]["low_confidence"]
    assert set(h["index"]["features"]) == set(sig.FEATURES)
    assert "cannot reliably detect lies" in h["disclaimer"]


def test_frame_no_face(client):
    r = client.post("/api/frame", files={"file": ("f.jpg", face_like_jpeg(), "image/jpeg")})
    assert r.status_code == 200
    j = r.json()
    assert j["face"] is None
    assert j["detector"] == "haar"
    assert j["image"] == {"width": 480, "height": 360}
    assert j["pupil"]["available"] is False
    assert j["latency_ms"] >= 0


def test_frame_measurement_with_face(client, monkeypatch):
    from prosopo.demo import app as app_mod

    det = app_mod._state.predictor.detector
    monkeypatch.setattr(det, "detect", lambda img: [Face((100, 80, 160, 160), 0.9, None)])
    img = np.random.default_rng(0).integers(0, 255, (360, 480, 3), dtype=np.uint8)
    _, buf = cv2.imencode(".jpg", img)
    r = client.post("/api/frame", files={"file": ("f.jpg", buf.tobytes(), "image/jpeg")})
    assert r.status_code == 200
    f = r.json()["face"]
    assert f["box"] == [100, 80, 160, 160]
    assert len(f["probs"]) == len(r.json()["classes"])
    assert sum(f["probs"]) == pytest.approx(1.0, abs=1e-4)
    assert f["expression"] in CLASSES
    assert math.isfinite(f["valence"]) and math.isfinite(f["arousal"])
    assert f["landmarks"] is None
    assert "Haar" in r.json()["pupil"]["note"]


@pytest.mark.parametrize(
    ("data", "code"),
    [(b"", 400), (b"definitely not a jpeg", 400)],
)
def test_frame_rejects_bad_uploads(client, data, code):
    r = client.post("/api/frame", files={"file": ("f.jpg", data, "image/jpeg")})
    assert r.status_code == code


def test_frame_rejects_oversized(client):
    from prosopo.demo import app as app_mod

    r = client.post(
        "/api/frame", files={"file": ("f.jpg", b"\0" * (app_mod.MAX_BYTES + 1), "image/jpeg")}
    )
    assert r.status_code == 413


def test_frame_missing_file_422(client):
    assert client.post("/api/frame").status_code == 422


def _records(s: sig.Series) -> list[dict]:
    return [
        {
            "t": float(t),
            "probs": p.tolist(),
            "valence": 0.0,
            "arousal": float(a),
            "box": b.tolist(),
            "pupil": float(pu),
        }
        for t, p, a, b, pu in zip(s.t, s.probs, s.arousal, s.boxes, s.pupil, strict=True)
    ]


def test_baseline_analyze_score_flow(client):
    base = _records(make_series(400, seed=3))
    b = client.post("/api/baseline", json={"frames": base, "classes": CLASSES})
    assert b.status_code == 200
    bj = b.json()
    assert bj["usable"] and bj["n_windows"] > 10
    hot = make_series(100, seed=4, arousal=0.6)
    answer = _records(hot)
    for r in answer:
        r["t"] += 30.0
    a = client.post(
        "/api/analyze",
        json={"frames": answer, "baseline": bj, "start": 30.0, "end": 34.95, "classes": CLASSES},
    )
    assert a.status_code == 200
    aj = a.json()
    assert aj["index"] > 50 and aj["call"] == "lie"
    assert aj["threshold"] == 50
    # Higher threshold flips the call; same index.
    a2 = client.post(
        "/api/analyze",
        json={
            "frames": answer,
            "baseline": bj,
            "start": 30.0,
            "end": 34.95,
            "threshold": 99.9,
            "classes": CLASSES,
        },
    ).json()
    assert a2["index"] == pytest.approx(aj["index"]) and a2["call"] == "truth"
    # Empty baseline (before calibration): events only, no index.
    a3 = client.post(
        "/api/analyze",
        json={"frames": answer, "baseline": {"mean": {}, "sd": {}}, "start": 30, "end": 34},
    ).json()
    assert a3["index"] is None and a3["call"] is None
    s = client.post("/api/score", json={"calls": ["lie", "truth"], "truths": ["lie", "lie"]})
    assert s.status_code == 200 and s.json()["correct"] == 1


def test_analyze_and_score_validation(client):
    bad = client.post(
        "/api/analyze",
        json={"frames": [], "baseline": {"mean": {}, "sd": {}}, "start": 2, "end": 1},
    )
    assert bad.status_code == 400
    assert client.post("/api/score", json={"calls": ["lie"], "truths": []}).status_code == 400
    assert client.post("/api/score", json={"calls": ["x"], "truths": ["lie"]}).status_code == 422
    poor = client.post("/api/baseline", json={"frames": [{"t": i / 10} for i in range(30)]})
    assert poor.status_code == 200 and poor.json()["usable"] is False


# --- optional index channels (heart rate, pitch, pauses) -------------------------------------


def test_optional_channels_window_features_and_default_weights():
    recs = [
        {
            "t": i / 10,
            "probs": neutral_probs(1)[0].tolist(),
            "hr": 70.0,
            "f0": 200.0,
            "pause": i % 2,
        }
        for i in range(50)
    ]
    s = sig.Series.from_records(recs, CLASSES)
    f = sig.window_features(s, sig.derive(s), 0.0, 4.9)
    assert f["hr"] == pytest.approx(70.0)
    assert f["pitch"] == pytest.approx(12.0)  # 200 Hz is one octave above the 100 Hz reference
    assert f["pause"] == pytest.approx(0.5)
    # Off by default: an extreme optional z-score does not move the index...
    assert all(sig.DEFAULT_WEIGHTS[k] == 0 for k in sig.OPTIONAL_FEATURES)
    assert sig.deception_index({"hr": 4.0}) == 50.0
    # ...until the operator includes it.
    assert sig.deception_index({"hr": 4.0}, {"hr": 1.0}) > 99


# --- rPPG ------------------------------------------------------------------------------------


def synthetic_skin(fps, seconds, bpm, seed=0, pulse=0.003, illum=0.03, illum_hz=1.3, noise=0.15):
    """Mean skin RGB: pulsatile colour change + large intensity changes + sensor noise."""
    rng = np.random.default_rng(seed)
    t = np.cumsum(rng.uniform(0.85, 1.15, int(seconds * fps)) / fps)
    p = pulse * np.sin(2 * np.pi * bpm / 60 * t)
    i = illum * np.sin(2 * np.pi * illum_hz * t + 1) + 0.02 * np.sin(2 * np.pi * 0.2 * t)
    base = np.array([180.0, 120.0, 100.0])
    rgb = base * (1 + i[:, None] + p[:, None] * rppg.PBV) + rng.normal(0, noise, (len(t), 3))
    return t, rgb


@pytest.mark.parametrize(("fps", "bpm"), [(30, 72), (30, 120), (15, 55), (12, 66), (10, 90)])
def test_pos_recovers_pulse_despite_intensity_changes(fps, bpm):
    # Intensity flicker at 1.3 Hz (78 bpm) is 10x the pulse amplitude; POS projects it out.
    t, rgb = synthetic_skin(fps, 20, bpm, seed=bpm)
    r = rppg.estimate(t, rgb, "pos")
    assert r.bpm == pytest.approx(bpm, abs=2.0)
    if fps >= rppg.BORDERLINE_FPS:
        assert r.quality == "good"
    else:  # never "good" at a borderline frame rate, even when the peak is right
        assert r.quality in ("fair", "poor") and "Borderline" in r.note
    assert len(r.trace) == len(r.trace_t) > 0
    assert np.std(r.trace) == pytest.approx(1.0, rel=1e-6)


def static_face_skin(fps, seconds, seed):
    """Skin RGB of a face with no pulse (e.g. a photo): sensor noise plus slow drift."""
    rng = np.random.default_rng(seed)
    t = np.cumsum(rng.uniform(0.85, 1.15, int(seconds * fps)) / fps)
    drift = np.cumsum(rng.normal(0, 0.05, (len(t), 1)), axis=0)
    rgb = np.array([150.0, 110.0, 90.0]) + rng.normal(0, 0.3, (len(t), 3))
    return t, rgb + drift * np.array([1.0, 0.8, 0.7])


@pytest.mark.parametrize("fps", [10, 15, 30])
def test_rppg_never_reports_pulse_for_static_face(fps):
    # Regression: a still photo used to get a "fair" heart rate in about 7-9% of windows.
    usable = [rppg.estimate(*static_face_skin(fps, 12, seed)).usable for seed in range(100)]
    assert not any(usable)


def test_chrom_recovers_pulse():
    t, rgb = synthetic_skin(30, 20, 84, seed=3, illum=0.01)
    assert rppg.estimate(t, rgb, "chrom").bpm == pytest.approx(84, abs=2.0)


def test_rppg_refuses_insufficient_frame_rate():
    assert 2 * rppg.F_HI < rppg.MIN_FPS < 10  # Nyquist for 180 bpm, with margin; 10 fps passes
    t, rgb = synthetic_skin(6, 20, 70)
    r = rppg.estimate(t, rgb)
    assert r.quality == "insufficient_fps" and r.bpm is None and not r.usable
    assert "Insufficient frame rate" in r.note


def test_rppg_warming_up_gaps_and_noise():
    t, rgb = synthetic_skin(30, 3, 70)
    assert rppg.estimate(t, rgb).quality == "warming_up"
    t, rgb = synthetic_skin(30, 20, 70)
    keep = (t < 8) | (t > 9.5)
    assert rppg.estimate(t[keep], rgb[keep]).quality == "gaps"
    # Missing rows (no face) are dropped, not treated as zero.
    rgb2 = rgb.copy()
    rgb2[::7] = np.nan
    assert rppg.estimate(t, rgb2).bpm == pytest.approx(70, abs=2.0)
    # Pure noise: no trustworthy peak.
    rng = np.random.default_rng(0)
    tn = np.arange(0, 20, 1 / 30)
    r = rppg.estimate(tn, np.array([180, 120, 100.0]) + rng.normal(0, 0.5, (len(tn), 3)))
    assert r.quality == "poor" and not r.usable
    with pytest.raises(ValueError):
        rppg.estimate(t, rgb, "magic")


def test_spectral_peak_snr():
    fs = 30.0
    t = np.arange(0, 20, 1 / fs)
    f, snr, _, _ = rppg.spectral_peak(np.sin(2 * np.pi * 1.5 * t), fs)
    assert f == pytest.approx(1.5, abs=0.01)
    assert snr > 20
    assert rppg.spectral_peak(np.zeros(100), fs)[0] is None


def test_skin_rois_and_mean_rgb():
    lm = np.array([[214, 150], [266, 150], [240, 180], [220, 212], [260, 212]], float)
    rois = rppg.skin_rois((170, 80, 140, 170), lm)
    assert len(rois) == 3
    _fx, fy, _fw, fh = rois[0]
    assert fy + fh <= 150 - 10  # forehead is above the eyes
    for _x, y, w, h in rois[1:]:
        assert 150 < y < 212 and w > 0 and h > 0  # cheeks between the eyes and the mouth
    assert len(rppg.skin_rois((170, 80, 140, 170), None)) == 3  # box-only fallback
    img = np.zeros((360, 480, 3), np.uint8)
    img[:, :] = (100, 120, 180)  # BGR
    rgb, n = rppg.roi_mean_rgb(img, rois)
    assert rgb == pytest.approx([180, 120, 100]) and n > 100
    assert rppg.roi_mean_rgb(img, [(-50, -50, 10, 10)]) == (None, 0)


# --- voice (pitch and pauses) -----------------------------------------------------------------

SR = 48_000


def tone(f0, seconds, amp=0.3, sr=SR):
    t = np.arange(int(seconds * sr)) / sr
    return amp * sum((0.6 / k) * np.sin(2 * np.pi * k * f0 * t) for k in range(1, 6))


def silence(seconds, sr=SR):
    return np.zeros(int(seconds * sr))


def speech_like(seed=0):
    """Voiced segments with gaps of 0.3 s (a pause) and 0.2 s (too short to count)."""
    x = np.concatenate(
        [silence(0.5), tone(150, 1.0), silence(0.3), tone(220, 0.8), silence(0.2), tone(110, 0.6)]
    )
    return x + np.random.default_rng(seed).normal(0, 1e-3, len(x))


@pytest.mark.parametrize("f0", [80.0, 110.0, 150.0, 220.0, 330.0])
def test_yin_on_harmonic_tones(f0):
    sr = SR / voice.decimation_factor(SR)
    frame = voice.decimate(tone(f0, voice.FRAME_S * 4), voice.decimation_factor(SR))
    est, d = voice.yin(frame[: round(voice.FRAME_S * sr)], sr)
    assert est == pytest.approx(f0, rel=0.01)
    assert d < voice.YIN_THRESHOLD


def test_yin_rejects_noise():
    rng = np.random.default_rng(1)
    sr = 12_000
    assert voice.yin(rng.normal(0, 0.3, 480), sr)[0] is None


def test_track_pitch_pauses_and_latency():
    frames = voice.track(speech_like(), SR)
    assert all(f.t > 0 for f in frames)
    voiced = [f for f in frames if f.voiced]
    assert len(voiced) > 0.8 * (2.4 / voice.HOP_S)
    f0s = np.array([f.f0 for f in voiced if 0.6 < f.t < 1.4])
    assert np.median(f0s) == pytest.approx(150, rel=0.01)
    assert not any(f.voiced for f in frames if f.t < 0.45)  # leading silence
    # 0.5 s lead-in and 0.3 s gap are pauses; the 0.2 s gap is not.
    p = voice.pauses(frames)
    assert len(p) == 2
    assert p[0][0] == pytest.approx(0.0, abs=0.03) and p[0][1] == pytest.approx(0.5, abs=0.03)
    assert p[1][0] == pytest.approx(1.5, abs=0.03) and p[1][1] == pytest.approx(1.8, abs=0.03)
    assert all(b - a >= voice.MIN_PAUSE_S for a, b in p)
    # Response latency from a marker at 0.2 s to speech starting at 0.5 s.
    assert voice.response_latency(frames, 0.2) == pytest.approx(0.3, abs=0.03)
    assert voice.response_latency(frames, 10.0) is None


def test_noise_floor_adapts():
    rng = np.random.default_rng(2)
    noise = rng.normal(0, 0.01, int(2 * SR))  # -40 dBFS room noise: quiet, not speech
    frames = voice.track(np.concatenate([noise, tone(150, 0.5) + rng.normal(0, 0.01, SR // 2)]), SR)
    assert all(f.quiet for f in frames if f.t < 1.9)
    assert sum(f.voiced for f in frames if f.t > 2.05) > 15
    assert voice.semitones(200.0) == pytest.approx(12.0)


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not installed")
def test_voice_js_matches_python():
    """static/voice-dsp.js (run under Node, streaming in 128-sample blocks) == voice.py."""
    x = speech_like(seed=4)
    script = (
        "const V = require(process.argv[1]);"
        "const x = JSON.parse(require('fs').readFileSync(0, 'utf8'));"
        f"const tr = new V.VoiceTracker({SR}); const out = [];"
        "for (let i = 0; i < x.length; i += 128) out.push(...tr.push(x.slice(i, i + 128)));"
        "process.stdout.write(JSON.stringify({frames: out, pauses: V.pauses(out),"
        " latency: V.responseLatency(out, 0.2)}));"
    )
    res = subprocess.run(
        ["node", "-e", script, str(STATIC / "voice-dsp.js")],
        input=json.dumps(x.tolist()),
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )
    js = json.loads(res.stdout)
    py = voice.track(x, SR)
    assert len(js["frames"]) == len(py)
    for a, b in zip(js["frames"], py, strict=True):
        assert a["t"] == pytest.approx(b.t, abs=1e-9)
        assert a["quiet"] == b.quiet and a["voiced"] == b.voiced
        assert a["level_db"] == pytest.approx(b.level_db, abs=1e-6)
        if b.f0 is not None:
            assert a["f0"] == pytest.approx(b.f0, rel=1e-6)
    py_pauses = voice.pauses(py)
    assert len(js["pauses"]) == len(py_pauses) == 2
    for a, b in zip(js["pauses"], py_pauses, strict=True):
        assert a == pytest.approx(list(b), abs=1e-9)
    assert js["latency"] == pytest.approx(voice.response_latency(py, 0.2), abs=1e-9)


# --- explanation heatmaps ---------------------------------------------------------------------


class ToyNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.f = nn.Sequential(
            nn.Conv2d(3, 8, 3, padding=1), nn.ReLU(), nn.Conv2d(8, 8, 3, padding=1), nn.ReLU()
        )
        self.head = nn.Linear(8 * 4 * 4, 2)

    def forward(self, x):
        h = nn.functional.adaptive_avg_pool2d(self.f(x), 4)
        return types.SimpleNamespace(logits=self.head(h.flatten(1)))  # like ExpressionNet


def blob_images(n, rng, size=32):
    """Class 1: bright blob in the top-left quadrant; class 0: in the bottom-right one."""
    x = rng.normal(0, 0.3, (n, 3, size, size)).astype(np.float32)
    y = rng.integers(0, 2, n)
    boxes = []
    for i in range(n):
        q = (0, 0) if y[i] == 1 else (size // 2, size // 2)
        r0, c0 = q[0] + rng.integers(2, 8), q[1] + rng.integers(2, 8)
        x[i, :, r0 : r0 + 6, c0 : c0 + 6] += 2.0
        boxes.append((r0, c0))
    return torch.from_numpy(x), torch.from_numpy(y), boxes


@pytest.fixture(scope="module")
def toy_model():
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    model = ToyNet()
    opt = torch.optim.Adam(model.parameters(), 1e-2)
    for _ in range(120):
        x, y, _ = blob_images(64, rng)
        loss = nn.functional.cross_entropy(model(x).logits, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    x, y, _ = blob_images(200, rng)
    assert (model(x).logits.argmax(1) == y).float().mean() > 0.95
    return model.eval()


@pytest.mark.parametrize("method", xai.METHODS)
def test_heatmap_highlights_discriminative_region(toy_model, method):
    rng = np.random.default_rng(5)
    x, y, boxes = blob_images(1, rng)
    while y[0] != 1:
        x, y, boxes = blob_images(1, rng)
    r0, c0 = boxes[0]
    heat = xai.explain(toy_model, x[0], 1, method)
    assert heat.shape == (32, 32) and heat.dtype == np.float32
    assert heat.min() >= 0.0 and heat.max() <= 1.0
    inside = np.zeros((32, 32), bool)
    inside[max(0, r0 - 2) : r0 + 8, max(0, c0 - 2) : c0 + 8] = True
    assert heat[inside].mean() > 3 * heat[~inside].mean()
    pr, pc = np.unravel_index(heat.argmax(), heat.shape)
    assert inside[pr, pc]


def test_heatmap_helpers():
    m = np.linspace(0, 1, 64 * 48, dtype=np.float32).reshape(48, 64)
    rgba = xai.colorize(m)
    assert rgba.shape == (48, 64, 4) and rgba.dtype == np.uint8
    assert rgba[0, 0, 3] == 0 and rgba[-1, -1, 3] == 255  # unimportant pixels transparent
    url = xai.png_data_url(rgba)
    png = cv2.imdecode(np.frombuffer(base64.b64decode(url.split(",")[1]), np.uint8), -1)
    assert png.shape == (48, 64, 4)
    assert np.array(xai.grid(m, 8)).shape == (8, 8)
    with pytest.raises(ValueError):
        xai.explain(lambda b: b, torch.zeros(3, 8, 8), 0, "lime")


@pytest.mark.parametrize("with_landmarks", [True, False])
def test_align_matrix_matches_align_face(with_landmarks):
    rng = np.random.default_rng(0)
    img = cv2.GaussianBlur(rng.integers(0, 255, (360, 480, 3), dtype=np.uint8), (0, 0), 3)
    lm = np.array([[214, 150], [266, 152], [240, 180], [222, 212], [258, 213]], np.float32)
    face = Face((170, 80, 140, 170), 0.9, lm if with_landmarks else None)
    crop = align_face(img, face, 112)
    m = xai.align_matrix(face.box, face.landmarks, 112)
    mine = cv2.warpAffine(img, m, (112, 112), borderMode=cv2.BORDER_REPLICATE)
    assert np.abs(mine.astype(float) - crop.astype(float)).mean() < 3.0
    # A crop-space map warps back onto the face box region of the frame.
    back = xai.to_frame(np.ones((112, 112), np.float32), m, img.shape[:2])
    assert back.shape == (360, 480)
    assert back[165, 240] == pytest.approx(1.0) and back[5, 5] == 0


# --- API: new endpoints and privacy -----------------------------------------------------------

LM5 = np.array([[214, 150], [266, 150], [240, 180], [220, 212], [260, 212]], np.float32)


def _jpeg(img: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


def _face_frame() -> np.ndarray:
    img = np.random.default_rng(0).integers(0, 255, (360, 480, 3), dtype=np.uint8)
    img[110:130, 215:265] = (100, 130, 185)  # forehead skin patch (BGR)
    return img


def _stub_face(monkeypatch, landmarks=LM5):
    from prosopo.demo import app as app_mod

    det = app_mod._state.predictor.detector
    monkeypatch.setattr(det, "detect", lambda img: [Face((170, 80, 140, 170), 0.9, landmarks)])


def test_health_reports_new_channels_and_privacy(client):
    h = client.get("/api/health").json()
    assert h["index"]["optional_features"] == ["hr", "pitch", "pause"]
    assert h["index"]["weights"]["hr"] == 0.0
    assert h["rppg"]["min_fps"] == pytest.approx(rppg.MIN_FPS)
    assert h["voice"]["runs_in"] == "browser"
    assert set(h["explain"]["methods"]) == {"smoothgrad", "occlusion"}
    p = h["privacy"]
    assert p["local_only"] and not p["stores_frames"] and not p["stores_audio"]
    assert not p["audio_leaves_browser"]


def test_frame_returns_skin_roi_rgb(client, monkeypatch):
    _stub_face(monkeypatch)
    j = client.post("/api/frame", files={"file": ("f.jpg", _jpeg(_face_frame()), "image/jpeg")})
    r = j.json()["rppg"]
    assert len(r["rois"]) == 3 and r["n_pixels"] > 100
    assert len(r["rgb"]) == 3 and all(0 < v < 255 for v in r["rgb"])
    # No face: no ROI.
    monkeypatch.undo()
    j = client.post("/api/frame", files={"file": ("f.jpg", face_like_jpeg(), "image/jpeg")})
    assert j.json()["rppg"] is None


def test_rppg_endpoint(client):
    t, rgb = synthetic_skin(15, 12, 75, seed=7)
    body = {"t": t.tolist(), "rgb": rgb.tolist()}
    body["rgb"][5] = None  # frame without a face
    r = client.post("/api/rppg", json=body)
    assert r.status_code == 200
    j = r.json()
    assert j["bpm"] == pytest.approx(75, abs=2.5) and j["usable"]
    assert j["min_fps"] == pytest.approx(rppg.MIN_FPS)
    assert len(j["trace"]) == len(j["trace_t"]) > 50
    slow = client.post("/api/rppg", json={"t": [i / 5 for i in range(60)], "rgb": [[1, 2, 3]] * 60})
    assert slow.json()["quality"] == "insufficient_fps" and slow.json()["bpm"] is None
    assert client.post("/api/rppg", json={"t": [0, 1], "rgb": [[1, 2, 3]]}).status_code == 400
    assert client.post("/api/rppg", json={"t": [0], "rgb": [[1, 2]]}).status_code == 400
    assert client.post("/api/rppg", json={"t": [], "rgb": []}).json()["quality"] == "no_signal"


@pytest.mark.parametrize("landmarks", [LM5, None])
def test_explain_endpoint(client, monkeypatch, landmarks):
    from prosopo.demo import app as app_mod

    _stub_face(monkeypatch, landmarks)
    data = _jpeg(_face_frame())
    r = client.post("/api/explain", files={"file": ("f.jpg", data, "image/jpeg")})
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["method"] == "smoothgrad" and j["samples"] == 8
    assert j["target"] == j["predicted"] in CLASSES
    assert sum(j["probs"]) == pytest.approx(1.0, abs=1e-4)

    def png(url):
        return cv2.imdecode(np.frombuffer(base64.b64decode(url.split(",", 1)[1]), np.uint8), -1)

    heat = png(j["heatmap_png"])
    assert heat.shape == (360, 480, 4)  # RGBA, frame-sized, ready to overlay
    alpha = heat[..., 3]
    # Nothing outside the aligned face crop (which spans roughly y 60-270, x 130-350).
    assert alpha[:40].max() == 0 and alpha[320:].max() == 0 and alpha[:, :80].max() == 0
    assert alpha[100:240, 180:300].max() > 0
    size = app_mod._state.predictor.size
    assert png(j["crop_png"]).shape == (size, size, 3)
    assert np.array(j["grid"]).shape == (16, 16)
    # Explicit target and occlusion.
    r2 = client.post(
        "/api/explain",
        files={"file": ("f.jpg", data, "image/jpeg")},
        data={"target": "happy", "method": "occlusion"},
    )
    assert r2.status_code == 200 and r2.json()["target"] == "happy"
    assert r2.json()["samples"] is None
    bad = client.post(
        "/api/explain", files={"file": ("f.jpg", data, "image/jpeg")}, data={"target": "smug"}
    )
    assert bad.status_code == 400
    bad = client.post(
        "/api/explain", files={"file": ("f.jpg", data, "image/jpeg")}, data={"samples": 999}
    )
    assert bad.status_code == 422
    # The model is left in eval mode for the frame endpoint.
    assert not app_mod._state.predictor.module.model.training


def test_explain_without_face(client):
    r = client.post("/api/explain", files={"file": ("f.jpg", face_like_jpeg(), "image/jpeg")})
    assert r.status_code == 422


def test_analyze_accepts_optional_channels(client):
    base = _records(make_series(400, seed=3))
    for r in base:
        r.update(hr=70.0, f0=150.0, pause=0)
    bj = client.post("/api/baseline", json={"frames": base, "classes": CLASSES}).json()
    assert bj["mean"]["hr"] == pytest.approx(70.0)
    calm = _records(make_series(100, seed=4))
    for r in calm:
        r.update(t=r["t"] + 30.0, hr=90.0, f0=150.0, pause=0)
    req = {"frames": calm, "baseline": bj, "start": 30.0, "end": 34.95, "classes": CLASSES}
    off = client.post("/api/analyze", json=req).json()
    on = client.post("/api/analyze", json={**req, "weights": {**sig.DEFAULT_WEIGHTS, "hr": 1.0}})
    assert off["z"]["hr"] == pytest.approx(sig.Z_CLIP)  # +20 bpm vs a 2 bpm floor
    assert on.json()["index"] > off["index"]
    bad = client.post("/api/analyze", json={**req, "weights": {"lies": 1.0}})
    assert bad.status_code == 400


def test_endpoints_write_nothing_and_send_no_store(client, monkeypatch, tmp_path):
    """Privacy by design: frames, audio-derived numbers and results never touch the disk."""
    import tempfile

    writes = []
    real_open, real_os_open = builtins.open, os.open

    def guard_open(file, mode="r", *a, **k):
        if any(c in str(mode) for c in "wax+"):
            writes.append(("open", str(file), mode))
        return real_open(file, mode, *a, **k)

    def guard_os_open(path, flags, *a, **k):
        if flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND):
            writes.append(("os.open", str(path)))
        return real_os_open(path, flags, *a, **k)

    def record(name):
        return lambda *a, **k: writes.append((name,))

    monkeypatch.setattr(builtins, "open", guard_open)
    monkeypatch.setattr(io, "open", guard_open)
    monkeypatch.setattr(os, "open", guard_os_open)
    for mod, name in [(cv2, "imwrite"), (np, "save"), (np, "savez"), (torch, "save")]:
        monkeypatch.setattr(mod, name, record(f"{mod.__name__}.{name}"))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    _stub_face(monkeypatch)

    # A ~2.4 MB upload: larger than Starlette's default 1 MB in-memory spool for file parts.
    big = np.random.default_rng(1).integers(0, 255, (800, 1000, 3), dtype=np.uint8)
    ok, png = cv2.imencode(".png", big)
    assert ok and 1024 * 1024 < len(png) < 4 * 1024 * 1024
    t, rgb = synthetic_skin(15, 8, 70)
    frames = _records(make_series(80))
    responses = [
        client.post("/api/frame", files={"file": ("f.jpg", _jpeg(_face_frame()), "image/jpeg")}),
        client.post("/api/frame", files={"file": ("f.png", png.tobytes(), "image/png")}),
        client.post("/api/explain", files={"file": ("f.jpg", _jpeg(_face_frame()), "image/jpeg")}),
        client.post("/api/rppg", json={"t": t.tolist(), "rgb": rgb.tolist()}),
        client.post("/api/baseline", json={"frames": frames, "classes": CLASSES}),
        client.post("/api/score", json={"calls": ["lie"], "truths": ["truth"]}),
        client.get("/api/health"),
        client.get("/"),
    ]
    for r in responses:
        assert r.status_code == 200, r.text
        assert r.headers["cache-control"] == "no-store"
        assert r.headers["referrer-policy"] == "no-referrer"
        assert "microphone=(self)" in r.headers["permissions-policy"]
        csp = r.headers["content-security-policy"]
        assert "connect-src 'self'" in csp and "default-src 'self'" in csp
        assert "http" not in csp and "*" not in csp  # no external origins at all
    assert writes == []
    assert list(tmp_path.iterdir()) == []


def test_oversized_body_rejected_before_parsing(client):
    from prosopo.demo import app as app_mod

    r = client.post(
        "/api/frame",
        content=b"x" * (app_mod.MAX_BODY + 1),
        headers={"content-type": "multipart/form-data; boundary=zzz"},
    )
    assert r.status_code == 413
    assert r.headers["cache-control"] == "no-store"


def test_page_privacy_controls(client):
    html = client.get("/").text
    assert "LOCAL · NOTHING STORED" in html
    consent = html[html.index('id="in-consent"') - 20 :]
    consent = consent[: consent.index(">")]
    assert "checked" not in consent  # export consent is off by default
    assert "Allow export of this session" in html
    for bid in ("btn-json", "btn-csv-frames", "btn-csv-rounds"):
        tag = html[html.index(f'id="{bid}"') :]
        assert " disabled" in tag[: tag.index(">")]
    assert 'id="btn-sensors"' in html and "Start sensors" in html
    js = client.get("/static/app.js").text
    assert "if (!consented()) return" in js
    # Camera and microphone only start from the Start sensors button, never on load.
    tail = js[js.rindex("\nbind();") :]
    assert "startSensors" not in tail and "getUserMedia" not in tail
    for asset in ("voice-dsp.js", "audio-worklet.js"):
        a = client.get(f"/static/{asset}")
        assert a.status_code == 200 and "https://" not in a.text and "fetch(" not in a.text
