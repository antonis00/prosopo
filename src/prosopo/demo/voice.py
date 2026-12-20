"""Voice pitch (F0) and pause analysis: Python mirror of ``static/voice-dsp.js``.

The browser analyses the microphone with the Web Audio API; raw audio never leaves the
browser. This module implements exactly the same steps so they can be unit tested on
synthetic tones and silence, and ``tests/test_demo.py`` runs the JavaScript file under Node
(when available) on the same signals to check that both agree.

Pipeline (all constants below are shared with the JavaScript):

1. **Decimate** by an integer factor ``round(sr / 12000)`` using block means (a crude
   low-pass that is adequate for F0 up to 400 Hz).
2. **Frames** of 40 ms every 20 ms.
3. **Level**: RMS in dBFS (floored at -100 dB).
4. **Adaptive noise floor**: ``floor_i = min(level_i, floor_(i-1) + 0.5 dB/s * hop)``. It follows
   the level down immediately and creeps up slowly, so it settles on the quietest recent
   frames (room noise). A frame is **quiet** when its level is below ``floor + 9 dB`` or
   below -60 dBFS.
5. **Pitch** with YIN (de Cheveigne, A., & Kawahara, H. (2002). YIN, a fundamental frequency
   estimator for speech and music. *J. Acoust. Soc. Am.*, 111(4), 1917-1930): difference
   function, cumulative-mean-normalised difference ``d'``, first lag in 60-400 Hz where
   ``d' < 0.15`` (then the local minimum after it), parabolic interpolation. A frame is
   **voiced** when it is not quiet and such a lag exists.
6. **Pauses**: runs of quiet frames lasting at least 250 ms (run length x hop).
7. **Response latency**: time from the question marker to the first run of 3 voiced frames.

The microphone cannot tell voices apart: the operator's own question counts as speech.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

TARGET_SR = 12_000
FRAME_S = 0.040
HOP_S = 0.020
F0_MIN = 60.0
F0_MAX = 400.0
YIN_THRESHOLD = 0.15
SILENCE_DB = -60.0
LEVEL_FLOOR_DB = -100.0
FLOOR_RISE_DB_PER_S = 0.5
SPEECH_MARGIN_DB = 9.0
MIN_PAUSE_S = 0.25
MIN_VOICED_RUN = 3
SEMITONE_REF_HZ = 100.0


def decimation_factor(sr: float) -> int:
    return max(1, round(sr / TARGET_SR))


def decimate(x: np.ndarray, factor: int) -> np.ndarray:
    """Block-mean decimation; a trailing partial block is dropped."""
    x = np.asarray(x, dtype=np.float64)
    n = len(x) // factor
    return x[: n * factor].reshape(n, factor).mean(axis=1) if factor > 1 else x


def rms_db(frame: np.ndarray) -> float:
    r = math.sqrt(float(np.mean(np.square(frame)))) if len(frame) else 0.0
    return max(LEVEL_FLOOR_DB, 20 * math.log10(r)) if r > 0 else LEVEL_FLOOR_DB


def yin(
    frame: np.ndarray,
    sr: float,
    fmin: float = F0_MIN,
    fmax: float = F0_MAX,
    threshold: float = YIN_THRESHOLD,
) -> tuple[float | None, float]:
    """YIN F0 (Hz) of one frame, or None if no lag passes ``threshold``; plus min ``d'``."""
    x = np.asarray(frame, dtype=np.float64)
    tau_min = max(2, math.floor(sr / fmax))
    tau_max = min(math.ceil(sr / fmin), len(x) // 2)
    w = len(x) - tau_max
    if tau_max <= tau_min or w <= 0:
        return None, 1.0
    d = np.zeros(tau_max + 1)
    head = x[:w]
    for tau in range(1, tau_max + 1):
        diff = head - x[tau : tau + w]
        d[tau] = float(diff @ diff)
    cmnd = np.ones(tau_max + 1)
    running = 0.0
    for tau in range(1, tau_max + 1):
        running += d[tau]
        cmnd[tau] = d[tau] * tau / running if running > 0 else 1.0
    best = None
    for tau in range(tau_min, tau_max + 1):
        if cmnd[tau] < threshold:
            while tau + 1 <= tau_max and cmnd[tau + 1] < cmnd[tau]:
                tau += 1
            best = tau
            break
    dmin = float(np.min(cmnd[tau_min : tau_max + 1]))
    if best is None:
        return None, dmin
    t = float(best)
    if tau_min < best < tau_max:
        a, b, c = cmnd[best - 1], cmnd[best], cmnd[best + 1]
        den = a - 2 * b + c
        if den != 0:
            t = best + 0.5 * (a - c) / den
    return float(sr / t), float(cmnd[best])


@dataclass
class VoiceFrame:
    t: float  # frame centre, seconds from the first sample
    level_db: float
    floor_db: float
    quiet: bool
    voiced: bool
    f0: float | None


@dataclass
class VoiceTracker:
    """Streaming analyser over decimated samples (same state machine as the JavaScript)."""

    sr: float  # decimated sample rate
    floor_db: float | None = None
    buf: list[float] = field(default_factory=list)
    consumed: int = 0  # samples dropped from the front of buf so far

    @property
    def frame_len(self) -> int:
        return round(FRAME_S * self.sr)

    @property
    def hop_len(self) -> int:
        return round(HOP_S * self.sr)

    def push(self, samples: np.ndarray) -> list[VoiceFrame]:
        self.buf.extend(float(v) for v in samples)
        out = []
        n, hop = self.frame_len, self.hop_len
        while len(self.buf) >= n:
            frame = np.asarray(self.buf[:n])
            t = (self.consumed + n / 2) / self.sr
            out.append(self._analyse(frame, t))
            del self.buf[:hop]
            self.consumed += hop
        return out

    def _analyse(self, frame: np.ndarray, t: float) -> VoiceFrame:
        level = rms_db(frame)
        if self.floor_db is None:
            self.floor_db = level
        else:
            self.floor_db = min(level, self.floor_db + FLOOR_RISE_DB_PER_S * HOP_S)
        quiet = level < self.floor_db + SPEECH_MARGIN_DB or level < SILENCE_DB
        f0 = None
        if not quiet:
            f0, _ = yin(frame, self.sr)
        return VoiceFrame(t, level, self.floor_db, quiet, f0 is not None, f0)


def track(x: np.ndarray, sr: float) -> list[VoiceFrame]:
    """Analyse a whole recording at sample rate ``sr``."""
    fac = decimation_factor(sr)
    tr = VoiceTracker(sr / fac)
    return tr.push(decimate(x, fac))


def pauses(
    frames: list[VoiceFrame], min_pause_s: float = MIN_PAUSE_S, hop_s: float = HOP_S
) -> list[tuple[float, float]]:
    """(start, end) of runs of quiet frames lasting at least ``min_pause_s``.

    A run of k quiet frames lasts ``k * hop_s`` and spans from half a hop before the first
    frame's centre to half a hop after the last one.
    """
    out, run = [], []
    for f in [*frames, None]:
        if f is not None and f.quiet:
            run.append(f.t)
            continue
        if run and len(run) * hop_s >= min_pause_s - 1e-9:
            out.append((run[0] - hop_s / 2, run[-1] + hop_s / 2))
        run = []
    return out


def response_latency(
    frames: list[VoiceFrame], t_start: float, min_run: int = MIN_VOICED_RUN
) -> float | None:
    """Seconds from ``t_start`` to the first frame of the first run of ``min_run`` voiced frames."""
    run = 0
    first = 0.0
    for f in frames:
        if f.t < t_start:
            continue
        if f.voiced:
            if run == 0:
                first = f.t
            run += 1
            if run >= min_run:
                return max(0.0, first - t_start)
        else:
            run = 0
    return None


def semitones(f0_hz: float | np.ndarray, ref: float = SEMITONE_REF_HZ):
    """Pitch in semitones relative to ``ref`` Hz (12 per octave)."""
    return 12.0 * np.log2(np.asarray(f0_hz, dtype=np.float64) / ref)
