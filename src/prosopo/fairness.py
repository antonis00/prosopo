"""Slice-level performance audit ("bias check") for expression classifiers.

Accuracy and macro-F1 are reported per slice of the evaluation set, with 95% bootstrap
confidence intervals, so that differences between groups of images can be judged against
sampling noise. Slices come from two sources:

1. **Image attributes computed here**, from the evaluation images themselves:

   * ``lighting``: mean luminance (BT.601 grey level, 0-255) of the whole image, binned as
     ``dark`` (< 80), ``normal`` (80-170) or ``bright`` (> 170).
   * ``contrast``: standard deviation of the luminance; ``low`` if < 30, else ``normal``.
   * ``head_yaw``: from the 5 YuNet landmarks (eyes, nose tip, mouth corners). After undoing
     roll, the horizontal offset of the nose tip from the eye midpoint, divided by the
     inter-ocular distance (IOD), is converted to a rough angle with a fixed head model
     (nose depth = 0.6 IOD): ``yaw = atan(offset / 0.6)``. Bins: ``frontal`` (< 15 deg),
     ``moderate`` (15-35 deg), ``profile`` (>= 35 deg).
   * ``head_roll``: angle of the eye line. Bins: ``upright`` (< 10 deg), ``tilted``
     (10-25 deg), ``strong_tilt`` (>= 25 deg). Datasets distributed as *aligned* crops
     (RAF-DB ``aligned``, our AffectNet crops are not aligned) have roll largely removed, so
     expect almost everything in ``upright`` there.
   * Images where no landmarks are found (no face detected, or the Haar fallback, which has
     no landmarks) go to ``unknown`` for both head-angle attributes.

   The angles are geometric approximations from 2-D landmarks, not a calibrated head-pose
   estimator; use them to group images, not as measurements.

2. **Any extra manifest column** (``glasses``, ``gender``, ``race``, ``age_group``...). Columns
   that are not part of the manifest format (see ``prosopo.data.manifests``) and have at most
   ``max_levels`` distinct values are sliced automatically. RAF-DB's manual attribute
   annotations can be merged in with :func:`merge_rafdb_attributes`.

Glasses. None of the supported datasets ships a glasses label, so glasses slices are
**label-driven**: add a ``glasses`` column (0/1 or yes/no) to the manifest. An *optional*
heuristic (:func:`glasses_score`, enabled with ``glasses_heuristic=True``) measures
horizontal edge energy on the nose bridge between the eyes, where spectacle frames sit. It is
uncalibrated and has not been validated on real faces; its slices are named
``glasses_heuristic`` and, when a ``glasses`` label column is present, its agreement with the
labels is reported so you can judge it before trusting it.

Slices with fewer than ``min_n`` (default 30) images are flagged ``reliable: false``; they
are shown but excluded from the best-worst gap, as is the ``unknown`` slice.
"""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

# ------------------------------------------------------------------ thresholds ----
LUMA_DARK = 80.0  # mean grey level below this -> "dark"
LUMA_BRIGHT = 170.0  # mean grey level above this -> "bright"
CONTRAST_LOW = 30.0  # grey-level standard deviation below this -> "low" contrast
NOSE_DEPTH_IOD = 0.6  # nose-tip depth in front of the eye plane, in IODs (rough head model)
YAW_FRONTAL = 15.0  # degrees
YAW_PROFILE = 35.0
ROLL_UPRIGHT = 10.0
ROLL_STRONG = 25.0
GLASSES_THRESHOLD = 0.35  # uncalibrated default for glasses_score()
MIN_RELIABLE_N = 30
UNKNOWN = "unknown"

# Manifest columns that are part of the format, never slices.
RESERVED_COLUMNS = {"path", "split", "label", "valence", "arousal"} | {
    f"soft_{i}" for i in range(8)
}

THRESHOLDS = {
    "luma_dark": LUMA_DARK,
    "luma_bright": LUMA_BRIGHT,
    "contrast_low": CONTRAST_LOW,
    "nose_depth_iod": NOSE_DEPTH_IOD,
    "yaw_frontal_deg": YAW_FRONTAL,
    "yaw_profile_deg": YAW_PROFILE,
    "roll_upright_deg": ROLL_UPRIGHT,
    "roll_strong_deg": ROLL_STRONG,
    "glasses_threshold": GLASSES_THRESHOLD,
    "min_reliable_n": MIN_RELIABLE_N,
}


# ------------------------------------------------------------------- lighting ----
def _gray(image: np.ndarray) -> np.ndarray:
    """BGR/RGB uint8 or grey image -> float32 grey. BT.601 weights are applied to the
    channels as given; R and B are swapped for RGB input, which changes the luminance by a
    few grey levels at most for skin tones, well inside the bin widths."""
    if image.ndim == 2:
        return image.astype(np.float32)
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)


def lighting_stats(image: np.ndarray) -> tuple[float, float]:
    """Mean luminance and contrast (luminance standard deviation), both on a 0-255 scale."""
    g = _gray(image)
    return float(g.mean()), float(g.std())


def lighting_bin(mean_luma: float) -> str:
    if mean_luma < LUMA_DARK:
        return "dark"
    if mean_luma > LUMA_BRIGHT:
        return "bright"
    return "normal"


def contrast_bin(contrast: float) -> str:
    return "low" if contrast < CONTRAST_LOW else "normal"


# ------------------------------------------------------------------ head pose ----
def head_pose_from_landmarks(landmarks: np.ndarray) -> tuple[float, float]:
    """(yaw_deg, roll_deg) from 5 YuNet landmarks in image coordinates.

    Landmark order (as in ``prosopo.data.face``): right eye, left eye, nose tip, right mouth
    corner, left mouth corner, where "right" is the subject's right (image left).
    Roll is the eye-line angle (positive = clockwise in image coordinates, y down). Yaw is
    signed: positive when the nose tip is displaced toward image right.
    """
    lm = np.asarray(landmarks, dtype=np.float64).reshape(5, 2)
    eye_r, eye_l, nose = lm[0], lm[1], lm[2]
    d = eye_l - eye_r
    iod = float(np.hypot(*d))
    if iod < 1e-6:
        raise ValueError("degenerate landmarks: eyes coincide")
    roll = math.degrees(math.atan2(d[1], d[0]))
    # Undo roll, then measure the nose offset along the eye line.
    c, s = d / iod
    rel = nose - (eye_r + eye_l) / 2.0
    offset = (rel[0] * c + rel[1] * s) / iod
    yaw = math.degrees(math.atan(offset / NOSE_DEPTH_IOD))
    return yaw, roll


def yaw_bin(yaw: float | None) -> str:
    if yaw is None or not np.isfinite(yaw):
        return UNKNOWN
    a = abs(yaw)
    if a < YAW_FRONTAL:
        return "frontal"
    if a < YAW_PROFILE:
        return "moderate"
    return "profile"


def roll_bin(roll: float | None) -> str:
    if roll is None or not np.isfinite(roll):
        return UNKNOWN
    a = abs(roll)
    if a < ROLL_UPRIGHT:
        return "upright"
    if a < ROLL_STRONG:
        return "tilted"
    return "strong_tilt"


def detect_landmarks(image: np.ndarray, detector, min_side: int = 160) -> np.ndarray | None:
    """Landmarks of the largest face, or None.

    Evaluation images are usually tight face crops (RAF-DB 100 px, FER+ 48 px), which
    detectors miss when the face fills the frame. The image is upscaled to at least
    ``min_side`` pixels and padded by 25% on each side before detection; landmarks are mapped
    back to the original coordinates.
    """
    img = image if image.ndim == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    h, w = img.shape[:2]
    scale = max(1.0, min_side / max(1, min(h, w)))
    if scale > 1.0:
        img = cv2.resize(img, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_CUBIC)
    pad = round(0.25 * max(img.shape[:2]))
    img = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    faces = detector.detect(img)
    if not faces or faces[0].landmarks is None:
        return None
    return (faces[0].landmarks.astype(np.float64) - pad) / scale


# -------------------------------------------------------------------- glasses ----
def glasses_score(image: np.ndarray, landmarks: np.ndarray) -> float:
    """Heuristic spectacle-frame score (uncalibrated; see module docstring).

    The face is rotated so the eyes are level, then the mean absolute vertical Sobel response
    (horizontal edges) in a band over the nose bridge, between the eyes, is divided by the
    mean absolute gradient of the whole eye region. A frame bridge adds a horizontal edge
    where bare skin is smooth. Returns a value in [0, ~1+]; higher = more likely glasses.
    """
    g = _gray(image)
    lm = np.asarray(landmarks, dtype=np.float64).reshape(5, 2)
    eye_r, eye_l = lm[0], lm[1]
    mid = (eye_r + eye_l) / 2.0
    d = eye_l - eye_r
    iod = float(np.hypot(*d))
    if iod < 4:
        return float("nan")
    angle = math.degrees(math.atan2(d[1], d[0]))
    rot = cv2.getRotationMatrix2D((float(mid[0]), float(mid[1])), angle, 1.0)
    g = cv2.warpAffine(g, rot, (g.shape[1], g.shape[0]), borderMode=cv2.BORDER_REPLICATE)
    gy = np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3))
    gx = np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3))

    def box(x0: float, x1: float, y0: float, y1: float) -> tuple[slice, slice]:
        h, w = g.shape
        ys = slice(max(0, int(y0)), min(h, math.ceil(y1)))
        xs = slice(max(0, int(x0)), min(w, math.ceil(x1)))
        return ys, xs

    cx, cy = mid
    bridge = box(cx - 0.18 * iod, cx + 0.18 * iod, cy - 0.30 * iod, cy + 0.15 * iod)
    region = box(cx - 0.9 * iod, cx + 0.9 * iod, cy - 0.45 * iod, cy + 0.45 * iod)
    b = gy[bridge]
    r = (gx[region] + gy[region]) / 2.0
    if b.size == 0 or r.size == 0:
        return float("nan")
    return float(b.mean() / (r.mean() + 1e-3))


# ------------------------------------------------------------ attribute table ----
def compute_attributes(
    images: Iterable[np.ndarray],
    detector=None,
    glasses_heuristic: bool = False,
) -> pd.DataFrame:
    """One row per image with raw measurements and their bins.

    ``images`` are uint8 arrays (BGR or RGB; grey is fine). ``detector`` is a
    ``prosopo.data.face.FaceDetector`` or None to skip landmark-based attributes.
    """
    rows = []
    for img in images:
        luma, contrast = lighting_stats(img)
        row: dict = {
            "luma": luma,
            "contrast_std": contrast,
            "lighting": lighting_bin(luma),
            "contrast": contrast_bin(contrast),
            "yaw_deg": np.nan,
            "roll_deg": np.nan,
        }
        lm = detect_landmarks(img, detector) if detector is not None else None
        if lm is not None:
            try:
                row["yaw_deg"], row["roll_deg"] = head_pose_from_landmarks(lm)
            except ValueError:
                lm = None
        row["head_yaw"] = yaw_bin(row["yaw_deg"])
        row["head_roll"] = roll_bin(row["roll_deg"])
        if glasses_heuristic:
            score = glasses_score(img, lm) if lm is not None else float("nan")
            row["glasses_score"] = score
            row["glasses_heuristic"] = (
                UNKNOWN
                if not np.isfinite(score)
                else ("yes" if score >= GLASSES_THRESHOLD else "no")
            )
        rows.append(row)
    return pd.DataFrame(rows)


def label_columns(df: pd.DataFrame, max_levels: int = 20) -> list[str]:
    """Extra manifest columns usable as slices (categorical, at most ``max_levels`` values)."""
    cols = []
    for c in df.columns:
        if c in RESERVED_COLUMNS:
            continue
        levels = df[c].dropna().nunique()
        if 1 <= levels <= max_levels:
            cols.append(c)
        else:
            log.info("Not slicing on column %r (%d distinct values)", c, levels)
    return cols


def _as_slice_values(s: pd.Series) -> pd.Series:
    """Normalise a column to string slice names; missing -> 'unknown', 1.0 -> '1'."""

    def fmt(v) -> str:
        if v is None or (isinstance(v, float) and not np.isfinite(v)):
            return UNKNOWN
        if isinstance(v, float) and v.is_integer():
            return str(int(v))
        return str(v)

    return s.map(fmt)


# -------------------------------------------------------------------- metrics ----
def _confusion(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> np.ndarray:
    return np.bincount(y_true * num_classes + y_pred, minlength=num_classes**2).reshape(
        num_classes, num_classes
    )


def _acc_f1_from_confusions(cms: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Accuracy and macro-F1 for a stack of confusion matrices (..., C, C).

    Macro-F1 averages over classes that occur in the targets or the predictions, matching
    ``torchmetrics.MulticlassF1Score(average="macro")``.
    """
    tp = np.diagonal(cms, axis1=-2, axis2=-1).astype(np.float64)
    support = cms.sum(-1)
    predicted = cms.sum(-2)
    n = support.sum(-1)
    acc = tp.sum(-1) / np.maximum(n, 1)
    denom = support + predicted
    f1 = np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0)
    present = (denom > 0).sum(-1)
    macro_f1 = f1.sum(-1) / np.maximum(present, 1)
    return acc, macro_f1


def accuracy_macro_f1(
    y_true: np.ndarray, y_pred: np.ndarray, num_classes: int
) -> tuple[float, float]:
    acc, f1 = _acc_f1_from_confusions(_confusion(y_true, y_pred, num_classes))
    return float(acc), float(f1)


def bootstrap_acc_f1(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: int,
    n_bootstrap: int = 1000,
    rng: np.random.Generator | None = None,
    chunk: int = 200,
) -> tuple[np.ndarray, np.ndarray]:
    """Bootstrap replicates (n_bootstrap,) of accuracy and macro-F1 (vectorised)."""
    rng = rng or np.random.default_rng(0)
    n = len(y_true)
    codes = y_true.astype(np.int64) * num_classes + y_pred.astype(np.int64)
    accs, f1s = [], []
    for start in range(0, n_bootstrap, chunk):
        b = min(chunk, n_bootstrap - start)
        idx = rng.integers(0, n, size=(b, n))
        flat = codes[idx] + (np.arange(b)[:, None] * num_classes**2)
        cms = np.bincount(flat.ravel(), minlength=b * num_classes**2).reshape(
            b, num_classes, num_classes
        )
        a, f = _acc_f1_from_confusions(cms)
        accs.append(a)
        f1s.append(f)
    return np.concatenate(accs), np.concatenate(f1s)


def _ci(x: np.ndarray) -> list[float]:
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


@dataclass
class SliceResult:
    value: str
    n: int
    acc: float
    acc_ci95: list[float]
    macro_f1: float
    macro_f1_ci95: list[float]
    reliable: bool
    _boot_acc: np.ndarray = field(repr=False, default_factory=lambda: np.empty(0))
    _boot_f1: np.ndarray = field(repr=False, default_factory=lambda: np.empty(0))

    def to_dict(self) -> dict:
        return {k: v for k, v in asdict(self).items() if not k.startswith("_")}


# Display order for the computed bins (others sort alphabetically, ``unknown`` last).
_BIN_ORDER = {
    v: i
    for i, v in enumerate(
        [
            "dark",
            "normal",
            "bright",
            "low",
            "frontal",
            "moderate",
            "profile",
            "upright",
            "tilted",
            "strong_tilt",
            "no",
            "yes",
        ]
    )
}


def _slice_order(value: str) -> tuple[int, int, str]:
    return (value == UNKNOWN, _BIN_ORDER.get(value, len(_BIN_ORDER)), value)


def slice_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    groups: Sequence[str] | np.ndarray,
    num_classes: int,
    n_bootstrap: int = 1000,
    min_n: int = MIN_RELIABLE_N,
    seed: int = 0,
) -> dict:
    """Per-slice accuracy and macro-F1 with 95% bootstrap CIs, plus the best-worst gap.

    The gap uses only reliable slices (n >= ``min_n``) other than ``unknown``; its CI comes
    from the independent bootstrap replicates of the two slices.
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    groups = np.asarray(groups).astype(str)
    rng = np.random.default_rng(seed)
    results: list[SliceResult] = []
    for value in sorted(set(groups.tolist()), key=_slice_order):
        m = groups == value
        t, p = y_true[m], y_pred[m]
        acc, f1 = accuracy_macro_f1(t, p, num_classes)
        ba, bf = bootstrap_acc_f1(t, p, num_classes, n_bootstrap, rng)
        results.append(
            SliceResult(
                value, int(m.sum()), acc, _ci(ba), f1, _ci(bf), bool(m.sum() >= min_n), ba, bf
            )
        )
    out: dict = {"slices": [r.to_dict() for r in results]}
    eligible = [r for r in results if r.reliable and r.value != UNKNOWN]
    for metric, boot in (("acc", "_boot_acc"), ("macro_f1", "_boot_f1")):
        if len(eligible) < 2:
            out[f"{metric}_gap"] = None
            continue
        best = max(eligible, key=lambda r: getattr(r, metric))
        worst = min(eligible, key=lambda r: getattr(r, metric))
        diff = getattr(best, boot) - getattr(worst, boot)
        out[f"{metric}_gap"] = {
            "best": best.value,
            "worst": worst.value,
            "gap": float(getattr(best, metric) - getattr(worst, metric)),
            "ci95": _ci(diff),
        }
    return out


# ------------------------------------------------------------ RAF-DB metadata ----
RAFDB_GENDER = {0: "male", 1: "female", 2: "unsure"}
RAFDB_RACE = {0: "caucasian", 1: "african_american", 2: "asian"}
RAFDB_AGE = {0: "0-3", 1: "4-19", 2: "20-39", 3: "40-69", 4: "70+"}


def parse_rafdb_manual_attributes(path: Path) -> dict[str, str]:
    """Parse one RAF-DB ``Annotation/manual/<image>_manu_attri.txt`` file.

    Layout as distributed with RAF-DB basic: five lines of ``x y`` landmark coordinates
    (eye centres, nose tip, mouth corners), then one integer per line for gender, race and
    age group. Codes follow the dataset README: gender 0 male / 1 female / 2 unsure; race
    0 Caucasian / 1 African-American / 2 Asian; age 0: 0-3, 1: 4-19, 2: 20-39, 3: 40-69,
    4: 70+. To be robust to stray whitespace, the last three single-integer lines are used.
    """
    ints = []
    for line in path.read_text().splitlines():
        parts = line.split()
        if len(parts) == 1:
            try:
                ints.append(int(float(parts[0])))
            except ValueError:
                continue
    if len(ints) < 3:
        raise ValueError(f"{path}: expected gender, race and age lines")
    g, r, a = ints[-3:]
    return {
        "gender": RAFDB_GENDER.get(g, UNKNOWN),
        "race": RAFDB_RACE.get(r, UNKNOWN),
        "age_group": RAFDB_AGE.get(a, UNKNOWN),
    }


def merge_rafdb_attributes(manifest: Path, annotation_dir: Path, out: Path | None = None) -> Path:
    """Add ``gender``, ``race`` and ``age_group`` columns to a RAF-DB manifest.

    ``annotation_dir`` is RAF-DB basic's ``Annotation/manual`` folder. Manifest images named
    ``train_00001_aligned.jpg`` map to ``train_00001_manu_attri.txt``. Images without an
    annotation file get ``unknown``. Writes ``out`` (default: ``manifest_attributes.csv`` next
    to the manifest, so relative image paths keep working) and returns its path.
    """
    df = pd.read_csv(manifest)
    recs = []
    missing = 0
    for p in df["path"]:
        stem = Path(p).stem.removesuffix("_aligned")
        f = annotation_dir / f"{stem}_manu_attri.txt"
        if f.exists():
            recs.append(parse_rafdb_manual_attributes(f))
        else:
            missing += 1
            recs.append({"gender": UNKNOWN, "race": UNKNOWN, "age_group": UNKNOWN})
    if missing:
        log.warning("%d of %d images have no manual attribute file", missing, len(df))
    attrs = pd.DataFrame(recs)
    df = pd.concat(
        [df.drop(columns=[c for c in attrs.columns if c in df], errors="ignore"), attrs], axis=1
    )
    out = out or manifest.with_name("manifest_attributes.csv")
    df.to_csv(out, index=False)
    return out


# -------------------------------------------------------------------- outputs ----
COMPUTED_ATTRIBUTES = ("lighting", "contrast", "head_yaw", "head_roll")


def build_report(
    attrs: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: int,
    slice_columns: Sequence[str],
    n_bootstrap: int = 1000,
    min_n: int = MIN_RELIABLE_N,
    seed: int = 0,
) -> dict:
    acc, f1 = accuracy_macro_f1(np.asarray(y_true), np.asarray(y_pred), num_classes)
    ba, bf = bootstrap_acc_f1(
        np.asarray(y_true),
        np.asarray(y_pred),
        num_classes,
        n_bootstrap,
        np.random.default_rng(seed),
    )
    report: dict = {
        "n": len(y_true),
        "overall": {"acc": acc, "acc_ci95": _ci(ba), "macro_f1": f1, "macro_f1_ci95": _ci(bf)},
        "thresholds": THRESHOLDS,
        "attributes": {},
    }
    for col in slice_columns:
        report["attributes"][col] = slice_report(
            y_true, y_pred, _as_slice_values(attrs[col]), num_classes, n_bootstrap, min_n, seed
        )
    if "glasses_heuristic" in attrs and "glasses" in attrs:
        report["glasses_heuristic_agreement"] = heuristic_agreement(
            attrs["glasses"], attrs["glasses_heuristic"]
        )
    return report


_TRUE = {"1", "yes", "true", "y", "glasses"}
_FALSE = {"0", "no", "false", "n", "none", "no_glasses"}


def heuristic_agreement(labels: pd.Series, heuristic: pd.Series) -> dict:
    """Precision / recall of the glasses heuristic against a label column."""
    lab = _as_slice_values(labels).str.lower()
    keep = (lab.isin(_TRUE | _FALSE)) & (heuristic != UNKNOWN)
    y = lab[keep].isin(_TRUE).to_numpy()
    h = (heuristic[keep] == "yes").to_numpy()
    tp, fp, fn = int((y & h).sum()), int((~y & h).sum()), int((y & ~h).sum())
    return {
        "n": int(keep.sum()),
        "accuracy": float((y == h).mean()) if keep.any() else None,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
    }


def _fmt_ci(ci: list[float]) -> str:
    return f"[{ci[0]:.3f}, {ci[1]:.3f}]"


def markdown_report(report: dict, title: str = "") -> str:
    o = report["overall"]
    lines = [
        f"# Bias check{': ' + title if title else ''}",
        "",
        f"Overall (n = {report['n']}): accuracy {o['acc']:.3f} {_fmt_ci(o['acc_ci95'])}, "
        f"macro-F1 {o['macro_f1']:.3f} {_fmt_ci(o['macro_f1_ci95'])} (95% bootstrap CIs).",
        "",
        f"Slices with n < {report['thresholds']['min_reliable_n']} are marked unreliable and "
        "excluded from the gap, as is `unknown`. Judge differences by the gap's CI: if it "
        "contains 0, this data does not show a difference between the best and worst slice. "
        "With several attributes and slices, expect some gaps by chance. Lighting and "
        "head-angle bins are computed from the images with fixed thresholds (see "
        "`thresholds` in bias_metrics.json); head angles are rough 2-D landmark estimates.",
        "",
    ]
    for attr, res in report["attributes"].items():
        lines += [
            f"## {attr}",
            "",
            "| slice | n | accuracy | 95% CI | macro-F1 | 95% CI | reliable |",
            "|---|---:|---:|---|---:|---|---|",
        ]
        for s in res["slices"]:
            lines.append(
                f"| {s['value']} | {s['n']} | {s['acc']:.3f} | {_fmt_ci(s['acc_ci95'])} | "
                f"{s['macro_f1']:.3f} | {_fmt_ci(s['macro_f1_ci95'])} | "
                f"{'yes' if s['reliable'] else '**no (n < min)**'} |"
            )
        lines.append("")
        for metric, name in (("acc_gap", "Accuracy"), ("macro_f1_gap", "Macro-F1")):
            g = res.get(metric)
            if g is None:
                lines.append(f"{name} gap: not computed (fewer than 2 reliable slices).")
            else:
                lines.append(
                    f"{name} gap (best `{g['best']}` - worst `{g['worst']}`): "
                    f"{g['gap']:.3f} {_fmt_ci(g['ci95'])}"
                )
        lines.append("")
    if "glasses_heuristic" in report["attributes"]:
        lines += [
            "> `glasses_heuristic` is an uncalibrated edge heuristic, not a label. "
            "Do not report its slices without checking it against labelled images.",
            "",
        ]
    agr = report.get("glasses_heuristic_agreement")
    if agr:
        lines += [
            f"Glasses heuristic vs `glasses` labels (n = {agr['n']}): "
            f"accuracy {agr['accuracy']}, precision {agr['precision']}, recall {agr['recall']}.",
            "",
        ]
    return "\n".join(lines)


def plot_report(report: dict, path: Path, title: str = "") -> None:
    """Horizontal bars per slice (accuracy and macro-F1) with 95% CI error bars.

    Unreliable slices (n < min) are drawn light and hatched; the dashed line is the overall
    score.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    attrs = report["attributes"]
    if not attrs:
        return
    color, light, ink, muted = "#257de0", "#b6d5f8", "#191919", "#666666"
    heights = [max(1, len(a["slices"])) for a in attrs.values()]
    fig, axes = plt.subplots(
        len(attrs),
        2,
        figsize=(10, 0.45 * sum(heights) + 1.2 * len(attrs) + 0.6),
        gridspec_kw={"height_ratios": heights},
        squeeze=False,
    )
    for row, (attr, res) in enumerate(attrs.items()):
        slices = res["slices"]
        labels = [f"{s['value']}  (n={s['n']})" for s in slices]
        for col, (metric, name) in enumerate((("acc", "accuracy"), ("macro_f1", "macro-F1"))):
            ax = axes[row, col]
            vals = np.array([s[metric] for s in slices])
            ci = np.array([s[f"{metric}_ci95"] for s in slices]).reshape(-1, 2)
            err = np.stack([vals - ci[:, 0], ci[:, 1] - vals]).clip(min=0)
            y = np.arange(len(slices))
            bars = ax.barh(
                y,
                vals,
                height=0.6,
                color=[color if s["reliable"] else light for s in slices],
                xerr=err,
                error_kw={"ecolor": ink, "elinewidth": 1, "capsize": 3},
            )
            for b, s in zip(bars, slices, strict=True):
                if not s["reliable"]:
                    b.set_hatch("///")
                    b.set_edgecolor(color)
            ax.axvline(report["overall"][metric], color=muted, linestyle="--", linewidth=1)
            ax.set_yticks(y, labels if col == 0 else [""] * len(y), fontsize=8, color=ink)
            ax.invert_yaxis()
            ax.set_xlim(0, 1)
            ax.grid(axis="x", color="#e5e5e5", linewidth=0.8)
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            ax.tick_params(axis="x", labelsize=8, colors=muted)
            ax.set_title(f"{attr}: {name}", fontsize=9, loc="left", color=ink)
    sup = "Per-slice performance, 95% bootstrap CI; dashed = overall; hatched = n < " + str(
        report["thresholds"]["min_reliable_n"]
    )
    fig.suptitle(f"{title}\n{sup}" if title else sup, fontsize=9, color=ink)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_outputs(report: dict, attrs: pd.DataFrame, out_dir: Path, title: str = "") -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "bias_metrics.json").write_text(json.dumps(report, indent=2))
    (out_dir / "bias_report.md").write_text(markdown_report(report, title))
    attrs.to_csv(out_dir / "attributes.csv", index=False)
    plot_report(report, out_dir / "bias_slices.png", title)


# ------------------------------------------------------------------ pipeline ----
def run_bias_check(
    ckpt: str | Path,
    manifest: str | Path,
    split: str = "test",
    out_dir: str | Path | None = None,
    batch_size: int = 128,
    num_workers: int = 4,
    device: str | None = None,
    detect: bool = True,
    detector_backend: str = "auto",
    glasses_heuristic: bool = False,
    slice_columns: Sequence[str] | None = None,
    n_bootstrap: int = 1000,
    min_n: int = MIN_RELIABLE_N,
    seed: int = 0,
) -> dict:
    """Predict with the evaluation code, compute attributes, write the slice report."""
    import torch

    from prosopo.data.dataset import ManifestDataset
    from prosopo.data.transforms import build_transforms
    from prosopo.evaluate import load_module, predict_dataset

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    module = load_module(ckpt, device)
    dc = module.model.data_config
    num_classes = int(module.hparams["num_classes"])
    tf = build_transforms(
        False, module.hparams["img_size"] or dc["input_size"][-1], dc["mean"], dc["std"]
    )
    ds = ManifestDataset(manifest, split, tf, num_classes)
    probs, _, labels, _ = predict_dataset(module, ds, batch_size, num_workers)
    y_true = labels.numpy()
    y_pred = probs.argmax(-1).numpy()

    # Rows of the manifest in dataset order (same filter as ManifestDataset).
    mdf = pd.read_csv(manifest)
    mdf = mdf[(mdf["split"] == split) & (mdf["label"] < num_classes)].reset_index(drop=True)
    if mdf["path"].tolist() != list(ds.paths):
        raise RuntimeError("manifest rows and dataset order disagree")

    detector = None
    if detect:
        from prosopo.data.face import FaceDetector

        detector = FaceDetector(backend=detector_backend)
        if detector.backend != "yunet":
            log.warning(
                "Face detector is %s (no landmarks): head angles will be 'unknown'",
                detector.backend,
            )

    images = (cv2.cvtColor(ds.load_image(i), cv2.COLOR_RGB2BGR) for i in range(len(ds)))
    attrs = compute_attributes(images, detector, glasses_heuristic)
    extra = list(slice_columns) if slice_columns is not None else label_columns(mdf)
    for c in extra:
        if c not in mdf:
            raise KeyError(f"slice column {c!r} not in manifest")
        attrs[c] = mdf[c].to_numpy()
    attrs.insert(0, "path", mdf["path"].to_numpy())
    attrs.insert(1, "label", y_true)
    attrs.insert(2, "pred", y_pred)

    cols = [*COMPUTED_ATTRIBUTES, *(["glasses_heuristic"] if glasses_heuristic else []), *extra]
    report = build_report(attrs, y_true, y_pred, num_classes, cols, n_bootstrap, min_n, seed)
    report.update(
        {
            "checkpoint": str(ckpt),
            "manifest": str(manifest),
            "split": split,
            "detector": detector.backend if detector is not None else None,
            "label_columns": extra,
        }
    )
    if out_dir is not None:
        save_outputs(report, attrs, Path(out_dir), f"{Path(manifest).parent.name} / {split}")
    return report
