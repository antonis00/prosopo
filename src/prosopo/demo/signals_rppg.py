"""Remote photoplethysmography (rPPG): pulse rate from subtle skin-colour changes.

Each heartbeat changes the blood volume in the skin and with it, very slightly, the skin's
colour (a fraction of a percent, strongest in green). Averaging the RGB values of a skin
region (forehead and cheeks) over thousands of pixels and tracking that mean over time gives
a noisy pulse signal. This module turns the per-frame mean RGB of the skin ROI into a pulse
trace and a pulse-rate estimate. It is pure numpy (no I/O, no model) so it can be unit tested.

Methods:

* **POS** ("plane orthogonal to skin", the default): Wang, W., den Brinker, A. C., Stuijk, S.,
  & de Haan, G. (2017). Algorithmic Principles of Remote PPG. *IEEE Transactions on
  Biomedical Engineering*, 64(7), 1479-1491. In short windows of 1.6 s, the RGB trace is
  divided by its temporal mean, projected onto the plane orthogonal to the skin tone
  (``S1 = G - B``, ``S2 = G + B - 2R``), the two projections are combined with
  ``h = S1 + (sigma(S1) / sigma(S2)) * S2`` and the windows are overlap-added.
  Intensity changes (which scale R, G and B equally) are cancelled by the projection.
* **CHROM**: de Haan, G., & Jeanne, V. (2013). Robust pulse rate from chrominance-based
  rPPG. *IEEE Transactions on Biomedical Engineering*, 60(10), 2878-2886.
  ``X = 3R - 2G``, ``Y = 1.5R + G - 1.5B`` on mean-normalised RGB, band-passed, then
  ``S = X - (sigma(X) / sigma(Y)) * Y`` in Hann-windowed, overlap-added windows.

Pulse rate is the peak of the power spectrum of the pulse trace between 40 and 180 bpm.
Signal quality is a spectral SNR in the spirit of de Haan & Jeanne (2013): power within
+-6 bpm of the peak and of its first harmonic, relative to the rest of the band.

Limitations, which the UI repeats: motion, talking, changing light, screen flicker, make-up,
beards, low frame rate, frame-timing jitter and JPEG compression all degrade or destroy the
signal. A frame rate must exceed twice the highest pulse frequency (Nyquist: 2 x 3 Hz) with
some margin, so below :data:`MIN_FPS` no estimate is made. Around 10 fps estimates are
borderline. This is not a medical device.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import numpy as np

BPM_LO, BPM_HI = 40.0, 180.0
F_LO, F_HI = BPM_LO / 60.0, BPM_HI / 60.0  # 0.667 .. 3.0 Hz
NYQUIST_MARGIN = 1.25
MIN_FPS = 2.0 * F_HI * NYQUIST_MARGIN  # 7.5 fps: below this the band is not resolvable
BORDERLINE_FPS = 15.0  # above MIN_FPS but below this: few samples per beat, timing jitter hurts
MIN_WINDOW_S = 6.0  # need several beats for a spectral estimate
MAX_GAP_S = 0.5  # gaps longer than this (face lost) make the window unusable
POS_WINDOW_S = 1.6  # Wang et al. (2017): window of 1.6 s (about one cardiac cycle at 40 bpm)
SNR_GOOD_DB = 3.0
# Calibrated on pulse-free windows (static face, sensor noise, slow drift; 12 s at 15 fps): the
# SNR of pure noise exceeds -1.4 dB in 10% of windows and 1.1 dB in 1%, so the old -1 dB gate
# let a still photo read as a "fair" pulse. 1 dB plus the half-window agreement check below
# keeps pulse-free windows from being reported as usable.
SNR_FAIR_DB = 1.0
HALF_AGREE_BPM = 8.0  # the two halves of the window must find the same peak within this
PEAK_HALF_WIDTH_HZ = 0.1  # +-6 bpm around the peak counts as "signal"

# Normalised blood-volume-pulse signature of skin (Wang et al. 2017 / de Haan & van Leest
# 2014 report values close to this); used only to synthesise test signals.
PBV = np.array([0.33, 0.77, 0.53])


@dataclass
class RppgResult:
    bpm: float | None
    snr_db: float | None
    quality: str  # good | fair | poor | insufficient_fps | warming_up | gaps | no_signal
    fps: float
    duration_s: float
    method: str
    note: str
    trace_t: list[float] = field(default_factory=list)  # uniform time grid, seconds
    trace: list[float] = field(default_factory=list)  # band-passed pulse, unit variance
    spectrum_bpm: list[float] = field(default_factory=list)
    spectrum: list[float] = field(default_factory=list)  # normalised to max 1

    @property
    def usable(self) -> bool:
        return self.bpm is not None and self.quality in ("good", "fair")

    def to_dict(self) -> dict:
        d = asdict(self)
        d["usable"] = self.usable
        d["min_fps"] = MIN_FPS
        d["borderline_fps"] = BORDERLINE_FPS
        return d


def resample_uniform(t: np.ndarray, x: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray]:
    """Linearly interpolate (N,) or (N, K) samples at times ``t`` onto a uniform grid."""
    t = np.asarray(t, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    n = math.floor((t[-1] - t[0]) * fs) + 1
    tu = t[0] + np.arange(n) / fs
    if x.ndim == 1:
        return tu, np.interp(tu, t, x)
    return tu, np.stack([np.interp(tu, t, x[:, k]) for k in range(x.shape[1])], axis=1)


def bandpass_fft(x: np.ndarray, fs: float, lo: float = F_LO, hi: float = F_HI) -> np.ndarray:
    """Zero-phase band-pass by zeroing FFT bins outside [lo, hi] after removing a linear trend."""
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    if n < 3:
        return x - x.mean() if n else x
    i = np.arange(n)
    x = x - np.polyval(np.polyfit(i, x, 1), i)
    spec = np.fft.rfft(x)
    f = np.fft.rfftfreq(n, 1.0 / fs)
    spec[(f < lo) | (f > hi)] = 0
    return np.fft.irfft(spec, n)


def _overlap_add(n: int, win: int, block) -> np.ndarray:
    """Sliding windows of ``win`` samples, stride 1, each mapped by ``block`` and summed."""
    h = np.zeros(n)
    for s in range(0, n - win + 1):
        h[s : s + win] += block(s, s + win)
    return h


def pos(rgb: np.ndarray, fs: float, window_s: float = POS_WINDOW_S) -> np.ndarray:
    """POS pulse signal (Wang et al. 2017, Algorithm 1) from (N, 3) uniformly sampled RGB."""
    c = np.asarray(rgb, dtype=np.float64)
    n = len(c)
    win = max(2, math.ceil(window_s * fs))
    if n < win:
        win = n
    proj = np.array([[0.0, 1.0, -1.0], [-2.0, 1.0, 1.0]])

    def block(a: int, b: int) -> np.ndarray:
        cn = c[a:b] / np.maximum(c[a:b].mean(axis=0), 1e-9)
        s = cn @ proj.T  # (win, 2): S1 = G - B, S2 = -2R + G + B
        sd2 = s[:, 1].std()
        h = s[:, 0] + (s[:, 0].std() / sd2 if sd2 > 1e-12 else 0.0) * s[:, 1]
        return h - h.mean()

    return _overlap_add(n, win, block)


def chrom(rgb: np.ndarray, fs: float, window_s: float = POS_WINDOW_S) -> np.ndarray:
    """CHROM pulse signal (de Haan & Jeanne 2013) from (N, 3) uniformly sampled RGB."""
    c = np.asarray(rgb, dtype=np.float64)
    n = len(c)
    cn = c / np.maximum(c.mean(axis=0), 1e-9)
    x = bandpass_fft(3 * cn[:, 0] - 2 * cn[:, 1], fs)
    y = bandpass_fft(1.5 * cn[:, 0] + cn[:, 1] - 1.5 * cn[:, 2], fs)
    win = max(2, math.ceil(window_s * fs))
    win = min(win, n)
    hann = np.hanning(win) if win > 2 else np.ones(win)

    def block(a: int, b: int) -> np.ndarray:
        sy = y[a:b].std()
        s = x[a:b] - (x[a:b].std() / sy if sy > 1e-12 else 0.0) * y[a:b]
        return (s - s.mean()) * hann

    return _overlap_add(n, win, block)


METHODS = {"pos": pos, "chrom": chrom}


def spectral_peak(
    h: np.ndarray, fs: float, lo: float = F_LO, hi: float = F_HI
) -> tuple[float | None, float | None, np.ndarray, np.ndarray]:
    """Peak frequency (Hz) in [lo, hi] and SNR in dB of a pulse signal.

    Hann-windowed periodogram, zero-padded to at least 4096 points, with parabolic
    interpolation of the peak. SNR = power within +-0.1 Hz of the peak and of its first
    harmonic divided by the remaining power in [lo, min(2.5 * hi, fs / 2)].
    Returns (f, snr_db, freqs, power) with freqs/power restricted to [lo, hi].
    """
    h = np.asarray(h, dtype=np.float64)
    n = len(h)
    if n < 8 or not np.isfinite(h).all() or h.std() < 1e-12:
        return None, None, np.array([]), np.array([])
    nfft = max(4096, 1 << math.ceil(math.log2(n * 4)))
    p = np.abs(np.fft.rfft((h - h.mean()) * np.hanning(n), nfft)) ** 2
    f = np.fft.rfftfreq(nfft, 1.0 / fs)
    band = (f >= lo) & (f <= hi)
    if not band.any():
        return None, None, np.array([]), np.array([])
    ib = np.flatnonzero(band)
    k = int(ib[np.argmax(p[ib])])
    f0 = f[k]
    if 0 < k < len(p) - 1:
        a, b, c = p[k - 1], p[k], p[k + 1]
        den = a - 2 * b + c
        if den != 0:
            f0 = f[k] + 0.5 * (a - c) / den * (f[1] - f[0])
    top = min(2.5 * hi, fs / 2.0)
    wide = (f >= lo) & (f <= top)
    sig_mask = wide & (
        (np.abs(f - f0) <= PEAK_HALF_WIDTH_HZ) | (np.abs(f - 2 * f0) <= 2 * PEAK_HALF_WIDTH_HZ)
    )
    noise = p[wide & ~sig_mask].sum()
    signal = p[sig_mask].sum()
    snr = 10 * math.log10(signal / noise) if noise > 0 and signal > 0 else None
    return float(f0), snr, f[band], p[band]


def _halves_agree(h: np.ndarray, fs: float, f0: float) -> bool:
    """True if each half of the pulse trace peaks within ``HALF_AGREE_BPM`` of ``f0``.

    A real pulse is present throughout the window; a noise peak usually is not, so the halves
    land on different frequencies.
    """
    n = len(h) // 2
    for part in (h[:n], h[n:]):
        fp, _, _, _ = spectral_peak(part, fs)
        if fp is None or abs(fp - f0) * 60.0 > HALF_AGREE_BPM:
            return False
    return True


def estimate(
    t: np.ndarray,
    rgb: np.ndarray,
    method: str = "pos",
    min_window_s: float = MIN_WINDOW_S,
) -> RppgResult:
    """Pulse rate and pulse trace from per-frame skin-ROI mean RGB at (possibly irregular) ``t``.

    Rows with a non-finite value (no face) are dropped first. The series is resampled to a
    uniform grid at its own mean frame rate (interpolation cannot add information, so the
    measured rate decides what is resolvable).
    """
    if method not in METHODS:
        raise ValueError(f"method must be one of {sorted(METHODS)}")
    t = np.asarray(t, dtype=np.float64).reshape(-1)
    rgb = np.asarray(rgb, dtype=np.float64).reshape(-1, 3)
    if len(t) != len(rgb):
        raise ValueError("t and rgb must have the same length")
    ok = np.isfinite(t) & np.isfinite(rgb).all(axis=1) & (rgb > 0).all(axis=1)
    t, rgb = t[ok], rgb[ok]
    order = np.argsort(t, kind="stable")
    t, rgb = t[order], rgb[order]
    if len(t) > 1:
        keep = np.concatenate([[True], np.diff(t) > 0])
        t, rgb = t[keep], rgb[keep]
    duration = float(t[-1] - t[0]) if len(t) > 1 else 0.0
    fps = (len(t) - 1) / duration if duration > 0 else 0.0

    def fail(quality: str, note: str) -> RppgResult:
        return RppgResult(None, None, quality, fps, duration, method, note)

    if len(t) < 2:
        return fail("no_signal", "No skin region measured (no face).")
    if fps < MIN_FPS:
        return fail(
            "insufficient_fps",
            f"Insufficient frame rate: {fps:.1f} fps. Measuring up to {BPM_HI:.0f} bpm needs "
            f"more than {2 * F_HI:.0f} fps (Nyquist) and at least {MIN_FPS:.1f} fps with margin.",
        )
    if duration < min_window_s:
        return fail("warming_up", f"Collecting: {duration:.1f} of {min_window_s:.0f} s.")
    gaps = np.diff(t)
    if gaps.max() > MAX_GAP_S:
        return fail("gaps", "Face lost during the window; hold still facing the camera.")

    tu, cu = resample_uniform(t, rgb, fps)
    h = bandpass_fft(METHODS[method](cu, fps), fps)
    f0, snr, fb, pb = spectral_peak(h, fps)
    if f0 is None:
        return fail("no_signal", "Flat signal.")
    sd = h.std()
    trace = (h / sd) if sd > 0 else h
    consistent = _halves_agree(h, fps, f0)
    if snr is None or snr < SNR_FAIR_DB or not consistent:
        quality = "poor"
    elif snr < SNR_GOOD_DB or fps < BORDERLINE_FPS:
        quality = "fair"
    else:
        quality = "good"
    notes = []
    if fps < BORDERLINE_FPS:
        notes.append(f"Borderline frame rate ({fps:.0f} fps).")
    if quality == "poor":
        notes.append("Weak pulse peak: motion, talking or lighting changes dominate.")
        if not consistent:
            notes.append("The two halves of the window disagree on the rate.")
    pmax = float(pb.max()) if len(pb) else 1.0
    return RppgResult(
        bpm=60.0 * f0,
        snr_db=snr,
        quality=quality,
        fps=fps,
        duration_s=duration,
        method=method,
        note=" ".join(notes),
        trace_t=[float(v) for v in tu],
        trace=[float(v) for v in trace],
        spectrum_bpm=[float(v) for v in fb[::4] * 60.0],
        spectrum=[float(v) for v in (pb[::4] / pmax if pmax > 0 else pb[::4])],
    )


def skin_rois(
    box: tuple[float, float, float, float],
    landmarks: np.ndarray | None,
) -> list[tuple[int, int, int, int]]:
    """Forehead and two cheek rectangles (x, y, w, h) for a face.

    With 5-point landmarks (right eye, left eye, nose, right and left mouth corner, in image
    coordinates) the regions are placed relative to the eyes and nose, using the interocular
    distance (IOD) as the scale; otherwise relative to the face box. The regions avoid eyes,
    eyebrows, nostrils and mouth, which move or are not skin.
    """
    x, y, w, h = (float(v) for v in box)
    if landmarks is not None and np.isfinite(np.asarray(landmarks, dtype=float)).all():
        lm = np.asarray(landmarks, dtype=np.float64)
        e1, e2, nose = lm[0], lm[1], lm[2]
        eyes = (e1 + e2) / 2
        iod = float(np.linalg.norm(e2 - e1))
        if iod > 2:
            fw, fh = 0.9 * iod, 0.35 * iod
            fore = (eyes[0] - fw / 2, eyes[1] - 0.85 * iod, fw, fh)
            cw, ch = 0.35 * iod, 0.3 * iod
            cy = (eyes[1] + nose[1]) / 2 + 0.05 * iod
            left = (min(e1[0], e2[0]) - 0.05 * iod, cy, cw, ch)
            right = (max(e1[0], e2[0]) + 0.05 * iod - cw, cy, cw, ch)
            return [(round(a), round(b), round(c), round(d)) for a, b, c, d in (fore, left, right)]
    fore = (x + 0.3 * w, y + 0.1 * h, 0.4 * w, 0.14 * h)
    left = (x + 0.15 * w, y + 0.5 * h, 0.18 * w, 0.15 * h)
    right = (x + 0.67 * w, y + 0.5 * h, 0.18 * w, 0.15 * h)
    return [(round(a), round(b), round(c), round(d)) for a, b, c, d in (fore, left, right)]


def roi_mean_rgb(
    image_bgr: np.ndarray, rois: list[tuple[int, int, int, int]]
) -> tuple[list[float] | None, int]:
    """Mean (R, G, B) over the pixels of all ROIs that look like skin, and the pixel count.

    Pixels that are nearly black or saturated (shadows, highlights) are excluded.
    """
    ih, iw = image_bgr.shape[:2]
    parts = []
    for x, y, w, h in rois:
        x0, y0 = max(0, x), max(0, y)
        x1, y1 = min(iw, x + w), min(ih, y + h)
        if x1 - x0 >= 2 and y1 - y0 >= 2:
            parts.append(image_bgr[y0:y1, x0:x1].reshape(-1, 3))
    if not parts:
        return None, 0
    px = np.concatenate(parts).astype(np.float64)
    lum = px.mean(axis=1)
    keep = (lum > 25) & (px.max(axis=1) < 250)
    if keep.sum() < 20:
        return None, int(keep.sum())
    b, g, r = px[keep].mean(axis=0)
    return [float(r), float(g), float(b)], int(keep.sum())
