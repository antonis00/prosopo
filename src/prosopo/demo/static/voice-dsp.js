/* Voice pitch (YIN) and pause analysis, run in the browser on microphone samples.
 *
 * Mirror of prosopo/demo/voice.py: same constants, same steps, same results (checked by
 * tests/test_demo.py, which runs this file under Node on synthetic tones and silence).
 * Raw audio never leaves the browser; only per-frame numbers (F0, level, quiet/voiced) are
 * kept, and only F0 / pause flags are attached to the video-frame measurements.
 *
 * Usable as a classic browser script (defines window.VoiceDSP) or a CommonJS module.
 */
"use strict";

(function (root) {
  const C = {
    TARGET_SR: 12000,
    FRAME_S: 0.040,
    HOP_S: 0.020,
    F0_MIN: 60.0,
    F0_MAX: 400.0,
    YIN_THRESHOLD: 0.15,
    SILENCE_DB: -60.0,
    LEVEL_FLOOR_DB: -100.0,
    FLOOR_RISE_DB_PER_S: 0.5,
    SPEECH_MARGIN_DB: 9.0,
    MIN_PAUSE_S: 0.25,
    MIN_VOICED_RUN: 3,
    SEMITONE_REF_HZ: 100.0,
  };

  // Python's round() is banker's rounding; sample rates never hit .5 so Math.round matches.
  const decimationFactor = (sr) => Math.max(1, Math.round(sr / C.TARGET_SR));

  function rmsDb(frame) {
    let s = 0;
    for (let i = 0; i < frame.length; i++) s += frame[i] * frame[i];
    const r = frame.length ? Math.sqrt(s / frame.length) : 0;
    return r > 0 ? Math.max(C.LEVEL_FLOOR_DB, 20 * Math.log10(r)) : C.LEVEL_FLOOR_DB;
  }

  function yin(x, sr, fmin = C.F0_MIN, fmax = C.F0_MAX, threshold = C.YIN_THRESHOLD) {
    const tauMin = Math.max(2, Math.floor(sr / fmax));
    const tauMax = Math.min(Math.ceil(sr / fmin), Math.floor(x.length / 2));
    const w = x.length - tauMax;
    if (tauMax <= tauMin || w <= 0) return [null, 1.0];
    const d = new Float64Array(tauMax + 1);
    for (let tau = 1; tau <= tauMax; tau++) {
      let s = 0;
      for (let j = 0; j < w; j++) { const v = x[j] - x[j + tau]; s += v * v; }
      d[tau] = s;
    }
    const cmnd = new Float64Array(tauMax + 1).fill(1);
    let running = 0;
    for (let tau = 1; tau <= tauMax; tau++) {
      running += d[tau];
      cmnd[tau] = running > 0 ? (d[tau] * tau) / running : 1.0;
    }
    let best = null;
    for (let tau = tauMin; tau <= tauMax; tau++) {
      if (cmnd[tau] < threshold) {
        while (tau + 1 <= tauMax && cmnd[tau + 1] < cmnd[tau]) tau++;
        best = tau;
        break;
      }
    }
    let dmin = Infinity;
    for (let tau = tauMin; tau <= tauMax; tau++) dmin = Math.min(dmin, cmnd[tau]);
    if (best === null) return [null, dmin];
    let t = best;
    if (best > tauMin && best < tauMax) {
      const a = cmnd[best - 1], b = cmnd[best], c = cmnd[best + 1];
      const den = a - 2 * b + c;
      if (den !== 0) t = best + (0.5 * (a - c)) / den;
    }
    return [sr / t, cmnd[best]];
  }

  /* Streaming analyser. push() takes raw samples at the input rate and returns new frames
   * {t, level_db, floor_db, quiet, voiced, f0}; t is seconds since the first sample. */
  class VoiceTracker {
    constructor(inputSr) {
      this.factor = decimationFactor(inputSr);
      this.sr = inputSr / this.factor;
      this.frameLen = Math.round(C.FRAME_S * this.sr);
      this.hopLen = Math.round(C.HOP_S * this.sr);
      this.floorDb = null;
      this.acc = 0; // block-mean decimation state
      this.accN = 0;
      this.buf = new Float64Array(this.frameLen * 8);
      this.len = 0;
      this.consumed = 0;
    }

    push(samples) {
      const out = [];
      for (let i = 0; i < samples.length; i++) {
        this.acc += samples[i];
        if (++this.accN === this.factor) {
          if (this.len === this.buf.length) {
            const nb = new Float64Array(this.buf.length * 2);
            nb.set(this.buf);
            this.buf = nb;
          }
          this.buf[this.len++] = this.acc / this.factor;
          this.acc = 0;
          this.accN = 0;
        }
      }
      while (this.len >= this.frameLen) {
        const frame = this.buf.slice(0, this.frameLen);
        const t = (this.consumed + this.frameLen / 2) / this.sr;
        out.push(this.analyse(frame, t));
        this.buf.copyWithin(0, this.hopLen, this.len);
        this.len -= this.hopLen;
        this.consumed += this.hopLen;
      }
      return out;
    }

    analyse(frame, t) {
      const level = rmsDb(frame);
      this.floorDb = this.floorDb === null ? level : Math.min(level, this.floorDb + C.FLOOR_RISE_DB_PER_S * C.HOP_S);
      const quiet = level < this.floorDb + C.SPEECH_MARGIN_DB || level < C.SILENCE_DB;
      let f0 = null;
      if (!quiet) f0 = yin(frame, this.sr)[0];
      return { t, level_db: level, floor_db: this.floorDb, quiet, voiced: f0 !== null, f0 };
    }
  }

  function pauses(frames, minPauseS = C.MIN_PAUSE_S, hopS = C.HOP_S) {
    const out = [];
    let run = [];
    for (const f of [...frames, null]) {
      if (f !== null && f.quiet) { run.push(f.t); continue; }
      if (run.length && run.length * hopS >= minPauseS - 1e-9) out.push([run[0] - hopS / 2, run[run.length - 1] + hopS / 2]);
      run = [];
    }
    return out;
  }

  function responseLatency(frames, tStart, minRun = C.MIN_VOICED_RUN) {
    let run = 0, first = null;
    for (const f of frames) {
      if (f.t < tStart) continue;
      if (f.voiced) {
        if (run === 0) first = f.t;
        if (++run >= minRun) return Math.max(0, first - tStart);
      } else run = 0;
    }
    return null;
  }

  const semitones = (f0, ref = C.SEMITONE_REF_HZ) => 12 * Math.log2(f0 / ref);

  const api = { C, decimationFactor, rmsDb, yin, VoiceTracker, pauses, responseLatency, semitones };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.VoiceDSP = api;
})(typeof window !== "undefined" ? window : globalThis);
