"""Signal processing for the classroom "polygraph" demo.

Everything here is pure (no I/O, no model) so it can be unit tested. The browser keeps the
session's per-frame measurements and posts them back to the stateless API, which uses these
functions to detect micro-expression events, fit the calibration baseline, compute the
"deception index" and score the teaching-mode rounds.

None of these signals is a validated indicator of lying. The index is a deliberately simple,
transparent composite so that students can see exactly what it measures (deviation from the
subject's own calm baseline) and why that is not the same thing as deception.
"""

from __future__ import annotations

import bisect
import math
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field

import numpy as np

# --- Per-frame series --------------------------------------------------------------------

FEATURES: tuple[str, ...] = ("arousal", "volatility", "micro_rate", "head_motion", "pupil")
# Optional channels (weight 0 unless the operator switches them on): rPPG heart rate, voice
# pitch and pause fraction. See signals_rppg.py and voice.py.
OPTIONAL_FEATURES: tuple[str, ...] = ("hr", "pitch", "pause")
ALL_FEATURES: tuple[str, ...] = FEATURES + OPTIONAL_FEATURES

# Minimum standard deviation used when z-scoring each feature, so that a perfectly still
# baseline does not turn a tiny change into an enormous z-score.
SD_FLOOR: dict[str, float] = {
    "arousal": 0.05,  # model units, roughly [-1, 1]
    "volatility": 0.05,  # total-variation distance per second
    "micro_rate": 0.1,  # events per second
    "head_motion": 0.02,  # face sizes per second
    "pupil": 0.02,  # pupil/iris ratio (or mm for an eye tracker)
    "hr": 2.0,  # beats per minute
    "pitch": 0.5,  # semitones
    "pause": 0.05,  # fraction of the window spent in pauses
}
SEMITONE_REF_HZ = 100.0
Z_CLIP = 4.0
MAX_GAP_S = 0.5  # frame-to-frame rates are undefined across gaps longer than this


@dataclass
class Series:
    """Per-frame measurements for the largest face. Missing values are NaN."""

    t: np.ndarray  # (N,) seconds, strictly increasing
    probs: np.ndarray  # (N, C) expression probabilities
    valence: np.ndarray  # (N,)
    arousal: np.ndarray  # (N,)
    boxes: np.ndarray  # (N, 4) x, y, w, h
    landmarks: np.ndarray  # (N, 5, 2)
    pupil: np.ndarray  # (N,)
    classes: tuple[str, ...] = ()
    # Optional channels; None (or empty) is replaced by all-NaN arrays in __post_init__.
    hr: np.ndarray = None  # type: ignore[assignment]  # (N,) rPPG pulse rate, bpm
    f0: np.ndarray = None  # type: ignore[assignment]  # (N,) voice F0 in Hz (NaN: unvoiced)
    pause: np.ndarray = None  # type: ignore[assignment]  # (N,) 1 inside a pause >= 250 ms

    def __post_init__(self) -> None:
        n = len(self.t)
        for name in ("hr", "f0", "pause"):
            if getattr(self, name) is None:
                setattr(self, name, np.full(n, np.nan))

    def __len__(self) -> int:
        return len(self.t)

    @classmethod
    def from_records(cls, records: Sequence[dict], classes: Sequence[str]) -> Series:
        """Build from dicts with keys t, probs, valence, arousal, box, landmarks, pupil,
        hr, f0, pause.

        Any key may be missing or ``None`` (no face, no landmarks, no pupil reading).
        Records are sorted by time; duplicate timestamps keep the first record.
        """
        c = len(classes)
        recs = sorted(records, key=lambda r: float(r["t"]))
        keep, last = [], -math.inf
        for r in recs:
            if float(r["t"]) > last:
                keep.append(r)
                last = float(r["t"])
        n = len(keep)
        out = cls(
            t=np.array([float(r["t"]) for r in keep], dtype=np.float64),
            probs=np.full((n, c), np.nan),
            valence=np.full(n, np.nan),
            arousal=np.full(n, np.nan),
            boxes=np.full((n, 4), np.nan),
            landmarks=np.full((n, 5, 2), np.nan),
            pupil=np.full(n, np.nan),
            classes=tuple(classes),
        )
        for i, r in enumerate(keep):
            p = r.get("probs")
            if p is not None and len(p) == c:
                out.probs[i] = p
            for key, arr in (("valence", out.valence), ("arousal", out.arousal)):
                if r.get(key) is not None:
                    arr[i] = float(r[key])
            if r.get("box") is not None and len(r["box"]) == 4:
                out.boxes[i] = r["box"]
            lm = r.get("landmarks")
            if lm is not None and np.asarray(lm).shape == (5, 2):
                out.landmarks[i] = lm
            for key, arr in (
                ("pupil", out.pupil),
                ("hr", out.hr),
                ("f0", out.f0),
                ("pause", out.pause),
            ):
                if r.get(key) is not None:
                    arr[i] = float(r[key])
        return out

    def slice(self, t0: float, t1: float) -> np.ndarray:
        """Boolean mask of frames with t0 <= t <= t1."""
        return (self.t >= t0) & (self.t <= t1)


def _valid_steps(t: np.ndarray, max_gap: float) -> np.ndarray:
    """(N,) mask: frame i has a usable predecessor (0 < dt <= max_gap). Frame 0 never does."""
    ok = np.zeros(len(t), dtype=bool)
    if len(t) > 1:
        dt = np.diff(t)
        ok[1:] = (dt > 0) & (dt <= max_gap)
    return ok


def volatility(t: np.ndarray, probs: np.ndarray, max_gap: float = MAX_GAP_S) -> np.ndarray:
    """Expression volatility: total-variation distance between consecutive frames, per second.

    ``0.5 * sum_c |p_t[c] - p_{t-1}[c]| / dt``. 0 means the expression distribution is not
    changing; a full switch from one class to another within one second gives 1. NaN for the
    first frame, after a gap longer than ``max_gap`` or when either frame has no face.
    """
    t = np.asarray(t, dtype=np.float64)
    probs = np.asarray(probs, dtype=np.float64)
    out = np.full(len(t), np.nan)
    ok = _valid_steps(t, max_gap)
    if len(t) > 1:
        tv = 0.5 * np.abs(np.diff(probs, axis=0)).sum(axis=1)
        tv[~np.isfinite(np.diff(probs, axis=0)).all(axis=1)] = np.nan
        rate = tv / np.where(np.diff(t) > 0, np.diff(t), np.nan)
        out[1:] = np.where(ok[1:], rate, np.nan)
    return out


def head_motion(
    t: np.ndarray,
    boxes: np.ndarray,
    landmarks: np.ndarray | None = None,
    max_gap: float = MAX_GAP_S,
) -> np.ndarray:
    """Head motion in face sizes per second.

    Uses the mean displacement of the five landmarks when both frames have them, otherwise
    the displacement of the face-box centre, divided by the face size ``sqrt(w * h)`` (averaged
    over the two frames) and by ``dt``. Detector jitter shows up here as well as real motion.
    """
    t = np.asarray(t, dtype=np.float64)
    boxes = np.asarray(boxes, dtype=np.float64)
    out = np.full(len(t), np.nan)
    ok = _valid_steps(t, max_gap)
    for i in np.flatnonzero(ok).tolist():
        b0, b1 = boxes[i - 1], boxes[i]
        if not (np.isfinite(b0).all() and np.isfinite(b1).all()):
            continue
        size = 0.5 * (math.sqrt(max(b0[2] * b0[3], 0)) + math.sqrt(max(b1[2] * b1[3], 0)))
        if size <= 0:
            continue
        d = None
        if landmarks is not None:
            l0, l1 = landmarks[i - 1], landmarks[i]
            if np.isfinite(l0).all() and np.isfinite(l1).all():
                d = float(np.linalg.norm(l1 - l0, axis=1).mean())
        if d is None:
            c0 = b0[:2] + b0[2:] / 2
            c1 = b1[:2] + b1[2:] / 2
            d = float(np.linalg.norm(c1 - c0))
        out[i] = d / size / (t[i] - t[i - 1])
    return out


# --- Micro-expressions -------------------------------------------------------------------


@dataclass(frozen=True)
class MicroParams:
    baseline_window_s: float = 1.0  # rolling median over the preceding second
    onset_delta: float = 0.25  # probability rise above the rolling baseline to start an event
    offset_delta: float = 0.125  # event ends when the rise falls below this (hysteresis)
    min_peak: float = 0.3  # the class must reach at least this probability
    min_duration_s: float = 0.04
    max_duration_s: float = 0.5  # longer rises are ordinary ("macro") expressions
    min_frames: int = 2  # single-frame spikes are treated as classifier flicker
    min_history: int = 3  # frames needed in the rolling window before detecting


@dataclass(frozen=True)
class MicroEvent:
    type: str
    onset: float
    offset: float
    duration: float
    peak: float
    baseline: float

    def to_dict(self) -> dict:
        return asdict(self)


def detect_micro_expressions(
    t: np.ndarray,
    probs: np.ndarray,
    classes: Sequence[str],
    params: MicroParams | None = None,
    ignore: Iterable[str] = ("neutral",),
) -> list[MicroEvent]:
    """Find brief rises of a non-neutral expression above its rolling baseline.

    For every class, the baseline at frame i is the median probability over the preceding
    ``baseline_window_s`` (frozen while an event is in progress). An event starts when the
    probability exceeds the baseline by ``onset_delta`` (and reaches ``min_peak``) and ends at
    the first frame where the excess drops below ``offset_delta``. Its duration is the time
    spanned by the frames above threshold plus one median frame period. Events between
    ``min_duration_s`` and ``max_duration_s`` are returned; events still open at the end of
    the series, or interrupted by a missing face, are dropped, and an onset needs a rising
    edge (the previous frame present and below threshold).

    At webcam frame rates (~15-30 fps) most genuine micro-expressions, which can last
    1/25 s, fall between frames; research set-ups use 100+ fps cameras.
    """
    p = params or MicroParams()
    t = np.asarray(t, dtype=np.float64)
    probs = np.asarray(probs, dtype=np.float64)
    if len(t) < 2:
        return []
    dts = np.diff(t)
    period = float(np.median(dts[dts > 0])) if (dts > 0).any() else 0.0
    skip = set(ignore)
    tl = t.tolist()
    events: list[MicroEvent] = []
    for c, name in enumerate(classes):
        if name in skip:
            continue
        x = probs[:, c]
        valid = np.isfinite(x)
        state = None  # (onset_idx, frozen_baseline, peak, last_above_idx)
        for i in range(len(t)):
            if not valid[i]:
                state = None
                continue
            if state is None:
                lo = bisect.bisect_left(tl, tl[i] - p.baseline_window_s)
                hist = x[lo:i][valid[lo:i]]
                if len(hist) < p.min_history:
                    continue
                base = float(np.median(hist))
                # A real onset is a rising edge: the previous frame must be valid and below.
                rising = i > 0 and valid[i - 1] and x[i - 1] - base < p.onset_delta
                if rising and x[i] - base >= p.onset_delta and x[i] >= p.min_peak:
                    state = (i, base, float(x[i]), i)
                continue
            onset, base, peak, last = state
            if x[i] - base >= p.offset_delta:
                state = (onset, base, max(peak, float(x[i])), i)
                continue
            n_frames = last - onset + 1
            dur = t[last] - t[onset] + period
            if n_frames >= p.min_frames and p.min_duration_s <= dur <= p.max_duration_s:
                events.append(
                    MicroEvent(name, float(t[onset]), float(t[i]), float(dur), peak, base)
                )
            state = None
    return sorted(events, key=lambda e: e.onset)


# --- Window features, baseline and index --------------------------------------------------


@dataclass
class Derived:
    """Per-frame derived channels plus micro-expression events for a :class:`Series`."""

    volatility: np.ndarray
    head_motion: np.ndarray
    events: list[MicroEvent]


def derive(series: Series, params: MicroParams | None = None) -> Derived:
    return Derived(
        volatility=volatility(series.t, series.probs),
        head_motion=head_motion(series.t, series.boxes, series.landmarks),
        events=detect_micro_expressions(series.t, series.probs, series.classes, params),
    )


def _nanmean(x: np.ndarray, min_count: int = 1) -> float:
    x = x[np.isfinite(x)]
    return float(x.mean()) if len(x) >= min_count else math.nan


def window_features(
    series: Series, derived: Derived, t0: float, t1: float, min_frames: int = 3
) -> dict[str, float]:
    """Summarise frames in [t0, t1] into one value per feature (NaN when not measurable)."""
    m = series.slice(t0, t1)
    face = m & np.isfinite(series.probs).all(axis=1) if series.probs.size else m & False
    has_face = int(face.sum()) >= min_frames
    span = max(t1 - t0, 1e-6)
    n_events = sum(1 for e in derived.events if t0 <= e.onset < t1)
    return {
        "arousal": _nanmean(series.arousal[m], min_frames),
        "volatility": _nanmean(derived.volatility[m], min_frames),
        "micro_rate": n_events / span if has_face else math.nan,
        "head_motion": _nanmean(derived.head_motion[m], min_frames),
        "pupil": _nanmean(series.pupil[m], min_frames),
        "hr": _nanmean(series.hr[m], min_frames),
        "pitch": _nanmean(_semitones(series.f0[m]), min_frames),
        "pause": _nanmean(series.pause[m], min_frames),
    }


def _semitones(f0: np.ndarray) -> np.ndarray:
    f0 = np.asarray(f0, dtype=np.float64)
    out = np.full(f0.shape, np.nan)
    ok = np.isfinite(f0) & (f0 > 0)
    out[ok] = 12.0 * np.log2(f0[ok] / SEMITONE_REF_HZ)
    return out


def windows(t0: float, t1: float, length: float, stride: float) -> list[tuple[float, float]]:
    """Sliding windows of ``length`` covering [t0, t1]; one window if the span is shorter."""
    if t1 - t0 <= length:
        return [(t0, t1)]
    starts = np.arange(t0, t1 - length + 1e-9, stride)
    out = [(float(s), float(s + length)) for s in starts]
    if out[-1][1] < t1 - 1e-9:
        out.append((t1 - length, t1))
    return out


@dataclass
class Baseline:
    mean: dict[str, float]
    sd: dict[str, float]
    n_windows: int
    duration_s: float
    window_s: float
    fps: float
    face_fraction: float
    events: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "mean": {k: _finite_or_none(v) for k, v in self.mean.items()},
            "sd": {k: _finite_or_none(v) for k, v in self.sd.items()},
            "n_windows": self.n_windows,
            "duration_s": self.duration_s,
            "window_s": self.window_s,
            "fps": self.fps,
            "face_fraction": self.face_fraction,
            "events": self.events,
        }

    @classmethod
    def from_dict(cls, d: dict) -> Baseline:
        def nums(x: dict) -> dict[str, float]:
            return {k: math.nan if x.get(k) is None else float(x[k]) for k in ALL_FEATURES}

        return cls(
            mean=nums(d.get("mean", {})),
            sd=nums(d.get("sd", {})),
            n_windows=int(d.get("n_windows", 0)),
            duration_s=float(d.get("duration_s", 0.0)),
            window_s=float(d.get("window_s", 3.0)),
            fps=float(d.get("fps", 0.0)),
            face_fraction=float(d.get("face_fraction", 0.0)),
        )


def _finite_or_none(v: float) -> float | None:
    return float(v) if v is not None and math.isfinite(v) else None


def fit_baseline(
    series: Series,
    derived: Derived | None = None,
    window_s: float = 3.0,
    stride_s: float = 0.5,
) -> Baseline:
    """Mean and spread of each window feature over the calibration period."""
    derived = derived or derive(series)
    if len(series) == 0:
        nan = dict.fromkeys(ALL_FEATURES, math.nan)
        return Baseline(nan, dict(nan), 0, 0.0, window_s, 0.0, 0.0)
    t0, t1 = float(series.t[0]), float(series.t[-1])
    rows = [window_features(series, derived, a, b) for a, b in windows(t0, t1, window_s, stride_s)]
    mean, sd = {}, {}
    for k in ALL_FEATURES:
        vals = np.array([r[k] for r in rows], dtype=np.float64)
        vals = vals[np.isfinite(vals)]
        mean[k] = float(vals.mean()) if len(vals) else math.nan
        sd[k] = float(vals.std(ddof=1)) if len(vals) > 1 else (0.0 if len(vals) else math.nan)
    duration = t1 - t0
    fps = (len(series) - 1) / duration if duration > 0 else 0.0
    face = float(np.isfinite(series.probs).all(axis=1).mean()) if series.probs.size else 0.0
    return Baseline(
        mean, sd, len(rows), duration, window_s, fps, face, [e.to_dict() for e in derived.events]
    )


def zscores(features: dict[str, float], baseline: Baseline) -> dict[str, float]:
    """Clipped z-score of each feature against the baseline (NaN when either is missing)."""
    out = {}
    for k in ALL_FEATURES:
        f, mu, sd = features.get(k, math.nan), baseline.mean.get(k), baseline.sd.get(k)
        if f is None or mu is None or sd is None or not all(map(math.isfinite, (f, mu, sd))):
            out[k] = math.nan
            continue
        z = (f - mu) / max(sd, SD_FLOOR[k])
        out[k] = float(min(max(z, -Z_CLIP), Z_CLIP))
    return out


DEFAULT_WEIGHTS: dict[str, float] = {
    **dict.fromkeys(FEATURES, 1.0),
    **dict.fromkeys(OPTIONAL_FEATURES, 0.0),
}


def normal_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def deception_index(z: dict[str, float], weights: dict[str, float] | None = None) -> float:
    """``100 * Phi(sum_k w_k z_k / sum_k w_k)`` over the channels with a finite z-score.

    50 means "same as the calm baseline"; higher means "more aroused / more movement /
    more expression change than baseline". It is monotonically increasing in every z-score.
    Returns 50 when no channel is available. Optional channels (heart rate, pitch, pauses)
    have weight 0 by default.
    """
    w = weights or DEFAULT_WEIGHTS
    num = den = 0.0
    for k in ALL_FEATURES:
        v, wk = z.get(k, math.nan), w.get(k, 0.0)
        if v is not None and math.isfinite(v) and wk > 0:
            num += wk * v
            den += wk
    return 100.0 * normal_cdf(num / den) if den > 0 else 50.0


def score_span(
    series: Series,
    baseline: Baseline,
    t0: float,
    t1: float,
    derived: Derived | None = None,
    weights: dict[str, float] | None = None,
    stride_s: float = 0.5,
) -> dict:
    """Deception index for [t0, t1]: the mean index over baseline-length sliding windows.

    Using windows of the same length as the calibration windows keeps the z-scores on the
    same scale however long the answer is.
    """
    derived = derived or derive(series)
    rows = []
    for a, b in windows(t0, t1, baseline.window_s, stride_s):
        f = window_features(series, derived, a, b)
        z = zscores(f, baseline)
        rows.append((f, z, deception_index(z, weights)))
    usable = [r for r in rows if any(math.isfinite(v) for v in r[1].values())]

    def mean_of(idx: int) -> dict[str, float | None]:
        out: dict[str, float | None] = {}
        for k in ALL_FEATURES:
            vals = [v for r in usable if math.isfinite(v := r[idx][k])]  # type: ignore[index]
            out[k] = float(np.mean(vals)) if vals else None
        return out

    index = float(np.mean([r[2] for r in usable])) if usable else None
    return {
        "index": index,
        "features": mean_of(0),
        "z": mean_of(1),
        "n_windows": len(usable),
        "events": [e.to_dict() for e in derived.events if t0 <= e.onset < t1],
    }


# --- Teaching-mode statistics -------------------------------------------------------------


def _binom_logpmf(k: int, n: int, p: float) -> float:
    if p <= 0.0:
        return 0.0 if k == 0 else -math.inf
    if p >= 1.0:
        return 0.0 if k == n else -math.inf
    return (
        math.lgamma(n + 1)
        - math.lgamma(k + 1)
        - math.lgamma(n - k + 1)
        + k * math.log(p)
        + (n - k) * math.log1p(-p)
    )


def binomial_test(k: int, n: int, p: float = 0.5) -> float:
    """Exact two-sided binomial test p-value (sum of outcomes no more likely than ``k``)."""
    if not 0 <= k <= n:
        raise ValueError("need 0 <= k <= n")
    if n == 0:
        return 1.0
    lp = [_binom_logpmf(i, n, p) for i in range(n + 1)]
    ref = lp[k] + 1e-7  # relative tolerance for ties, as in scipy
    return min(1.0, sum(math.exp(v) for v in lp if v <= ref))


def wilson_interval(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion (95% by default)."""
    if n == 0:
        return (0.0, 1.0)
    phat = k / n
    denom = 1 + z * z / n
    centre = (phat + z * z / (2 * n)) / denom
    half = z * math.sqrt(phat * (1 - phat) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def scoreboard(calls: Sequence[str], truths: Sequence[str], alpha: float = 0.05) -> dict:
    """Compare the instrument's calls ("lie"/"truth") with the recorded ground truth."""
    if len(calls) != len(truths):
        raise ValueError("calls and truths must have the same length")
    norm = [(c.lower(), g.lower()) for c, g in zip(calls, truths, strict=True)]
    for c, g in norm:
        if c not in ("lie", "truth") or g not in ("lie", "truth"):
            raise ValueError("labels must be 'lie' or 'truth'")
    n = len(norm)
    k = sum(c == g for c, g in norm)
    lies = sum(g == "lie" for _, g in norm)
    confusion = {
        f"{g}_called_{c}": sum(1 for cc, gg in norm if cc == c and gg == g)
        for g in ("lie", "truth")
        for c in ("lie", "truth")
    }
    acc = k / n if n else None
    lo, hi = wilson_interval(k, n)
    pval = binomial_test(k, n, 0.5)
    majority = max(lies, n - lies) / n if n else None
    return {
        "rounds": n,
        "correct": k,
        "accuracy": acc,
        "ci95": [lo, hi],
        "p_value": pval,
        "chance": 0.5,
        "majority_baseline": majority,
        "confusion": confusion,
        "interpretation": interpret(k, n, pval, alpha),
    }


def interpret(k: int, n: int, p_value: float, alpha: float = 0.05) -> str:
    if n == 0:
        return "No rounds yet. Ask questions, then record the truth after each call."
    acc = f"{k}/{n} ({100 * k / n:.0f}%)"
    if n < 10:
        return f"{acc} correct. Too few rounds to tell anything apart from luck; aim for 20+."
    if p_value >= alpha:
        return (
            f"{acc} correct: statistically indistinguishable from flipping a coin "
            f"(p = {p_value:.2f})."
        )
    if k / n > 0.5:
        return (
            f"{acc} correct, above chance in this session (p = {p_value:.3f}). Look for "
            "confounds (e.g. nervous liars, scripted answers) before believing it."
        )
    return (
        f"{acc} correct, below chance (p = {p_value:.3f}): the index is systematically wrong, "
        "which is no better for detecting lies."
    )
