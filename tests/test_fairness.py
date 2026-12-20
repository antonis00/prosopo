from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
import torch
from torchmetrics.classification import MulticlassF1Score

from prosopo import fairness as fz
from prosopo.data.face import Face

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


# ------------------------------------------------------------------- lighting ----
@pytest.mark.parametrize(
    ("level", "expected"),
    [(20, "dark"), (79, "dark"), (80, "normal"), (170, "normal"), (230, "bright")],
)
def test_lighting_bins(level, expected):
    img = np.full((64, 64, 3), level, np.uint8)
    luma, contrast = fz.lighting_stats(img)
    assert luma == pytest.approx(level, abs=0.5)
    assert fz.lighting_bin(luma) == expected
    assert fz.contrast_bin(contrast) == "low"


def test_contrast_flag():
    checker = (np.indices((64, 64)).sum(0) % 2 * 200 + 20).astype(np.uint8)
    _, contrast = fz.lighting_stats(checker)  # greyscale input is accepted
    assert contrast == pytest.approx(100, abs=1)
    assert fz.contrast_bin(contrast) == "normal"
    rng = np.random.default_rng(0)
    flat = np.clip(rng.normal(128, 5, (64, 64, 3)), 0, 255).astype(np.uint8)
    assert fz.contrast_bin(fz.lighting_stats(flat)[1]) == "low"


# ------------------------------------------------------------------ head pose ----
def _landmarks(yaw_deg: float = 0.0, roll_deg: float = 0.0, iod: float = 30.0) -> np.ndarray:
    """Synthetic 5-point landmarks: frontal template, nose shifted for yaw, then rotated."""
    offset = fz.NOSE_DEPTH_IOD * math.tan(math.radians(yaw_deg)) * iod
    pts = np.array(
        [
            [-iod / 2, 0.0],
            [iod / 2, 0.0],
            [offset, 0.6 * iod],
            [-0.4 * iod, 1.1 * iod],
            [0.4 * iod, 1.1 * iod],
        ]
    )
    t = math.radians(roll_deg)
    rot = np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])
    return pts @ rot.T + np.array([60.0, 50.0])


@pytest.mark.parametrize("roll", [0.0, 12.0, -30.0])
@pytest.mark.parametrize("yaw", [0.0, 20.0, -45.0])
def test_head_pose_from_synthetic_landmarks(yaw, roll):
    est_yaw, est_roll = fz.head_pose_from_landmarks(_landmarks(yaw, roll))
    assert est_yaw == pytest.approx(yaw, abs=1e-6)
    assert est_roll == pytest.approx(roll, abs=1e-6)


def test_pose_bins():
    assert fz.yaw_bin(0) == "frontal"
    assert fz.yaw_bin(-14.9) == "frontal"
    assert fz.yaw_bin(15) == "moderate"
    assert fz.yaw_bin(-36) == "profile"
    assert fz.yaw_bin(None) == fz.UNKNOWN
    assert fz.yaw_bin(float("nan")) == fz.UNKNOWN
    assert fz.roll_bin(5) == "upright"
    assert fz.roll_bin(-20) == "tilted"
    assert fz.roll_bin(40) == "strong_tilt"


def test_degenerate_landmarks_raise():
    with pytest.raises(ValueError):
        fz.head_pose_from_landmarks(np.zeros((5, 2)))


class _FakeDetector:
    """Returns the given landmarks (in original image coordinates) mapped into whatever
    upscaled + padded image detect_landmarks() passes, so the inverse mapping is tested."""

    backend = "yunet"

    def __init__(self, landmarks: np.ndarray | None, orig_shape: tuple[int, int]):
        self.landmarks = landmarks
        self.orig_shape = orig_shape

    def detect(self, image):
        if self.landmarks is None:
            return []
        h0, w0 = self.orig_shape
        scale = max(1.0, 160 / min(h0, w0))
        pad = (image.shape[0] - round(h0 * scale)) // 2
        assert image.shape[0] == round(h0 * scale) + 2 * pad
        return [Face((0, 0, 10, 10), 0.9, self.landmarks * scale + pad)]


def test_compute_attributes_maps_landmarks_back():
    img = np.full((100, 100, 3), 120, np.uint8)
    lm = _landmarks(yaw_deg=40, roll_deg=15)
    attrs = fz.compute_attributes([img], _FakeDetector(lm, img.shape[:2]))
    row = attrs.iloc[0]
    assert row["yaw_deg"] == pytest.approx(40, abs=0.5)
    assert row["roll_deg"] == pytest.approx(15, abs=0.5)
    assert (row["head_yaw"], row["head_roll"], row["lighting"]) == ("profile", "tilted", "normal")

    none = fz.compute_attributes([img], _FakeDetector(None, img.shape[:2]))
    assert none.loc[0, "head_yaw"] == none.loc[0, "head_roll"] == fz.UNKNOWN
    skipped = fz.compute_attributes([img], detector=None)
    assert skipped.loc[0, "head_yaw"] == fz.UNKNOWN


# -------------------------------------------------------------------- glasses ----
def _face(glasses: bool) -> tuple[np.ndarray, np.ndarray]:
    img = np.full((120, 120), 170, np.uint8)
    cv2.ellipse(img, (60, 65), (40, 52), 0, 0, 360, 190, -1)
    for x in (45, 75):
        cv2.ellipse(img, (x, 55), (6, 3), 0, 0, 360, 60, -1)
    if glasses:
        for x in (45, 75):
            cv2.circle(img, (x, 55), 11, 30, 2)
        cv2.line(img, (56, 52), (64, 52), 30, 2)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    lm = np.array([[45, 55], [75, 55], [60, 72], [50, 90], [70, 90]], float)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), lm


def test_glasses_score_separates_synthetic_frames():
    bare, lm = _face(False)
    framed, _ = _face(True)
    s0, s1 = fz.glasses_score(bare, lm), fz.glasses_score(framed, lm)
    assert s1 > s0
    assert s0 < fz.GLASSES_THRESHOLD <= s1


def test_glasses_score_is_roll_invariant():
    framed, lm = _face(True)
    rot = cv2.getRotationMatrix2D((60, 60), -20, 1.0)  # tilt the face
    tilted = cv2.warpAffine(framed, rot, (120, 120), borderMode=cv2.BORDER_REPLICATE)
    lm_t = np.c_[lm, np.ones(5)] @ rot.T
    assert fz.glasses_score(tilted, lm_t) >= fz.GLASSES_THRESHOLD


def test_heuristic_agreement():
    labels = pd.Series(["yes", "no", "1", 0, None])
    heur = pd.Series(["yes", "yes", "no", "no", "yes"])
    agr = fz.heuristic_agreement(labels, heur)
    assert agr == {"n": 4, "accuracy": 0.5, "precision": 0.5, "recall": 0.5}


# ----------------------------------------------------------------- slice math ----
def test_macro_f1_matches_torchmetrics():
    rng = np.random.default_rng(1)
    for _ in range(5):
        t = rng.integers(0, 7, 200)
        p = np.where(rng.random(200) < 0.6, t, rng.integers(0, 7, 200))
        p[p == 3] = 4  # a class never predicted
        acc, f1 = fz.accuracy_macro_f1(t, p, 8)  # class 7 absent everywhere
        ref = MulticlassF1Score(8, average="macro")(torch.from_numpy(p), torch.from_numpy(t))
        assert f1 == pytest.approx(float(ref), abs=1e-6)
        assert acc == pytest.approx((t == p).mean())


def test_bootstrap_replicates_match_direct_computation():
    rng = np.random.default_rng(0)
    t = rng.integers(0, 4, 50)
    p = np.where(rng.random(50) < 0.7, t, rng.integers(0, 4, 50))
    ba, bf = fz.bootstrap_acc_f1(t, p, 4, n_bootstrap=7, rng=np.random.default_rng(3), chunk=3)
    idx_rng = np.random.default_rng(3)
    expected = []
    for b in (3, 3, 1):  # same chunking, same draws
        for idx in idx_rng.integers(0, 50, size=(b, 50)):
            expected.append(fz.accuracy_macro_f1(t[idx], p[idx], 4))
    np.testing.assert_allclose(ba, [e[0] for e in expected])
    np.testing.assert_allclose(bf, [e[1] for e in expected])


def test_slice_report_math():
    # Slice a: 40 images, 30 correct. Slice b: 40 images, 20 correct. Slice c: 10, all right.
    # unknown: 40 images, 0 correct (excluded from the gap).
    t = np.tile([0, 1], 65)
    groups = ["a"] * 40 + ["b"] * 40 + ["c"] * 10 + ["unknown"] * 40
    p = t.copy()
    p[30:40] = 1 - p[30:40]
    p[60:80] = 1 - p[60:80]
    p[90:] = 1 - p[90:]
    rep = fz.slice_report(t, p, groups, num_classes=2, n_bootstrap=300, min_n=30)
    s = {r["value"]: r for r in rep["slices"]}
    assert {k: v["n"] for k, v in s.items()} == {"a": 40, "b": 40, "c": 10, "unknown": 40}
    assert s["a"]["acc"] == pytest.approx(0.75)
    assert s["b"]["acc"] == pytest.approx(0.5)
    assert s["c"]["acc"] == 1.0
    assert s["c"]["acc_ci95"] == [1.0, 1.0]
    assert not s["c"]["reliable"] and s["a"]["reliable"]
    for r in s.values():
        lo, hi = r["acc_ci95"]
        assert lo <= r["acc"] <= hi
    gap = rep["acc_gap"]
    assert (gap["best"], gap["worst"]) == ("a", "b")  # c unreliable, unknown excluded
    assert gap["gap"] == pytest.approx(0.25)
    assert gap["ci95"][0] < 0.25 < gap["ci95"][1]


def test_slice_report_gap_needs_two_reliable_slices():
    rep = fz.slice_report(np.zeros(40, int), np.zeros(40, int), ["x"] * 35 + ["y"] * 5, 2, 50)
    assert rep["acc_gap"] is None and rep["macro_f1_gap"] is None


def test_label_columns_and_slice_values():
    df = pd.DataFrame(
        {
            "path": ["a"] * 4,
            "label": [0, 1, 0, 1],
            "soft_0": [0.1] * 4,
            "glasses": [1.0, 0.0, np.nan, 1.0],
            "subject_id": list("abcd"),
        }
    )
    assert fz.label_columns(df, max_levels=3) == ["glasses"]
    assert fz._as_slice_values(df["glasses"]).tolist() == ["1", "0", "unknown", "1"]


def test_report_outputs(tmp_path):
    rng = np.random.default_rng(0)
    n = 120
    t = rng.integers(0, 3, n)
    p = np.where(rng.random(n) < 0.7, t, rng.integers(0, 3, n))
    attrs = pd.DataFrame({"lighting": rng.choice(["dark", "normal"], n), "glasses": [0, 1] * 60})
    rep = fz.build_report(attrs, t, p, 3, ["lighting", "glasses"], n_bootstrap=100)
    fz.save_outputs(rep, attrs, tmp_path, "synthetic")
    loaded = json.loads((tmp_path / "bias_metrics.json").read_text())
    assert set(loaded["attributes"]) == {"lighting", "glasses"}
    md = (tmp_path / "bias_report.md").read_text()
    assert "| dark |" in md and "## glasses" in md
    assert cv2.imread(str(tmp_path / "bias_slices.png")) is not None


# ------------------------------------------------------------------- RAF-DB ----
def _write_rafdb_annotation(d: Path, stem: str, g: int, r: int, a: int) -> None:
    lines = ["35.1 45.2", "65.3 44.9", "50.0 60.1", "38.0 75.5", "62.2 75.0", g, r, a]
    (d / f"{stem}_manu_attri.txt").write_text("\n".join(map(str, lines)) + "\n")


def test_merge_rafdb_attributes(tmp_path):
    ann = tmp_path / "Annotation" / "manual"
    ann.mkdir(parents=True)
    _write_rafdb_annotation(ann, "test_0001", 0, 2, 2)
    _write_rafdb_annotation(ann, "train_00002", 1, 1, 4)
    pd.DataFrame(
        {
            "path": [
                "/data/Image/aligned/test_0001_aligned.jpg",
                "/data/Image/aligned/train_00002_aligned.jpg",
                "/data/Image/aligned/test_0003_aligned.jpg",
            ],
            "split": ["test", "train", "test"],
            "label": [0, 1, 2],
        }
    ).to_csv(tmp_path / "manifest.csv", index=False)

    from merge_rafdb_attributes import main as merge_main

    out = merge_main(["--manifest", str(tmp_path / "manifest.csv"), "--annotations", str(ann)])
    df = pd.read_csv(out)
    assert df["gender"].tolist() == ["male", "female", "unknown"]
    assert df["race"].tolist() == ["asian", "african_american", "unknown"]
    assert df["age_group"].tolist() == ["20-39", "70+", "unknown"]
    assert fz.label_columns(df) == ["gender", "race", "age_group"]


# ---------------------------------------------------------------- end to end ----
def test_bias_check_cli_end_to_end(trained, synthetic_manifest, tmp_path, monkeypatch):
    import prosopo.data.face as face

    # No network: a corrupt YuNet file in the cache forces the Haar fallback (no landmarks).
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "face_detection_yunet_2023mar.onnx").write_bytes(b"not an onnx model")
    monkeypatch.setattr(face, "CACHE_DIR", cache)

    out, _ = trained
    ckpt = out / "checkpoints" / "best.ckpt"
    df = pd.read_csv(synthetic_manifest)
    df["path"] = [str((synthetic_manifest.parent / p).resolve()) for p in df["path"]]
    df["glasses"] = np.arange(len(df)) % 2
    manifest = tmp_path / "manifest.csv"
    df.to_csv(manifest, index=False)

    from bias_check import main as bias_main

    report_dir = tmp_path / "report"
    report = bias_main(
        [
            "--ckpt",
            str(ckpt),
            "--manifest",
            str(manifest),
            "--split",
            "test",
            "--out",
            str(report_dir),
            "--num-workers",
            "0",
            "--n-bootstrap",
            "50",
            "--glasses-heuristic",
        ]
    )
    n_test = int((df["split"] == "test").sum())
    assert report["n"] == n_test
    assert report["detector"] == "haar"
    assert report["label_columns"] == ["glasses"]
    attrs = report["attributes"]
    assert set(attrs) == {
        "lighting",
        "contrast",
        "head_yaw",
        "head_roll",
        "glasses_heuristic",
        "glasses",
    }
    assert [s["value"] for s in attrs["head_yaw"]["slices"]] == ["unknown"]
    assert sum(s["n"] for s in attrs["glasses"]["slices"]) == n_test
    assert all(not s["reliable"] for s in attrs["glasses"]["slices"])  # n = 8 per slice < 30
    assert attrs["glasses"]["acc_gap"] is None
    for name in ("bias_metrics.json", "bias_report.md", "bias_slices.png", "attributes.csv"):
        assert (report_dir / name).is_file()
    per_image = pd.read_csv(report_dir / "attributes.csv")
    assert len(per_image) == n_test
    assert {"luma", "lighting", "head_yaw", "glasses", "pred"} <= set(per_image.columns)
