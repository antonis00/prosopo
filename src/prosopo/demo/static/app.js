/* Prosopo classroom "polygraph" demo: browser side.
 *
 * The browser owns the session: after the operator clicks Start sensors it captures camera
 * frames, posts them to the local server (/api/frame), keeps the per-frame measurements, and
 * posts slices back to /api/baseline, /api/analyze, /api/score and /api/rppg (all stateless).
 * The microphone is analysed here (voice-dsp.js: YIN pitch, pauses); raw audio never leaves
 * this page. Nothing is stored: the session lives in memory until Reset or the tab closes,
 * and export needs the explicit "Allow export of this session" switch.
 *
 * Volatility and head motion are also computed here for live plotting with the same formulas
 * as prosopo/demo/signals.py; the index and calls always come from the server.
 *
 * Educational demo. Facial signals cannot reliably detect lies.
 */
"use strict";

const $ = (id) => document.getElementById(id);
const V = window.VoiceDSP;
const MAX_GAP = 0.5; // seconds, as signals.MAX_GAP_S
const WINDOW_S = 3.0; // index window, as the baseline window
const PREROLL_S = 1.5; // context sent before a window (micro-expression rolling baseline)
const LIVE_EVERY_MS = 1000;
const RPPG_EVERY_MS = 1000;
const RPPG_WINDOW_S = 12;
const HR_MAX_AGE_S = 3; // a frame's hr is the latest usable estimate no older than this
const MAX_FRAMES_KEPT = 200000;
const MAX_AUDIO_KEPT = 60 * 60 * 50; // 1 h of 20 ms voice frames (numbers only)

const C = {
  arousal: "#e2b358", valence: "#5fca8e", vol: "#5ea8e6", micro: "#c495ea",
  motion: "#5cc4d6", pupil: "#c9a873", pulse: "#f0727e", pitch: "#9f8ff5",
  accent: "#5ea8e6", warn: "#e2b358", grid: "rgba(255,255,255,0.05)", line: "rgba(255,255,255,0.09)",
  dim: "#8d97a6", text: "#d8dde4",
};

const CHANNELS = [
  {
    key: "arousal", name: "Arousal", sub: "model, -1..1", color: C.arousal, range: [-1, 1],
    tip: "Predicted arousal (activation) of the displayed expression. Rises with talking, laughing, effort and nerves alike; it is not a stress or lie sensor.",
  },
  {
    key: "valence", name: "Valence", sub: "model, -1..1", color: C.valence, range: [-1, 1],
    tip: "Predicted pleasantness of the displayed expression. Shown for context; not part of the index.",
  },
  {
    key: "vol", name: "Volatility", sub: "TV dist / s", color: C.vol, range: "auto0",
    tip: "Expression volatility: how fast the expression probabilities change (total-variation distance between consecutive frames, per second). Includes classifier flicker and speech-related mouth movement.",
  },
  {
    key: "micro", name: "Micro-expr.", sub: "events", color: C.micro, range: "events", flag: "LIMITED BY FPS",
    tip: "Brief (about 40-500 ms) rises of a non-neutral expression above its rolling 1 s baseline. At webcam frame rates many real micro-expressions fall between frames, and classifier noise produces false events. Research uses 100+ fps cameras and trained coders.",
  },
  {
    key: "motion", name: "Head motion", sub: "face sizes / s", color: C.motion, range: "auto0",
    tip: "Frame-to-frame movement of the face landmarks (or face box) divided by face size. Includes detector jitter.",
  },
  {
    key: "pupil", name: "Pupil size", sub: "", color: C.pupil, range: "auto",
    tip: "Pupil size estimate. Webcam mode: pupil-to-iris radius ratio from simple image processing, LOW CONFIDENCE (few pixels per iris, poor contrast for dark eyes). Pupil size is dominated by lighting, screen brightness and gaze distance.",
  },
  {
    key: "pulse", name: "Pulse", sub: "rPPG (POS)", color: C.pulse, range: "pulse",
    tip: "Pulse waveform from subtle skin-colour changes in the forehead and cheek regions (POS method, band-passed 40-180 bpm, unit variance). Motion, talking, lighting changes, low frame rate and JPEG compression degrade it.",
  },
  {
    key: "pitch", name: "Voice pitch", sub: "F0, Hz (log)", color: C.pitch, range: "pitch", flag: "",
    tip: "Voice fundamental frequency (YIN on 40 ms frames, computed in this browser). Hatched bands are pauses (quiet for 250 ms or more). The microphone hears everyone, including the operator.",
  },
];
const FEATURES = {
  arousal: { label: "arousal", unit: "", d: 3 },
  volatility: { label: "volatility", unit: "", d: 3 },
  micro_rate: { label: "micro rate", unit: "/s", d: 3 },
  head_motion: { label: "head motion", unit: "", d: 3 },
  pupil: { label: "pupil", unit: "", d: 3 },
  hr: { label: "heart rate", unit: " bpm", d: 1, optional: true },
  pitch: { label: "pitch", unit: " st", d: 2, optional: true },
  pause: { label: "pause frac.", unit: "", d: 2, optional: true },
};
const included = { hr: false, pitch: false, pause: false };

// ---------------------------------------------------------------- state

let S;
function freshState() {
  return {
    t0: performance.now(),
    frames: [],
    events: [],
    markers: [], // {n, tStart, tEnd, latency}
    calib: null, // {tStart, tEnd}
    baseline: null,
    phase: "idle", // idle | calibrating | ready | question | analyzing | awaiting
    rounds: [],
    current: null,
    live: null,
    score: null,
    audio: [], // voice frames {t, f0, level_db, floor_db, quiet, voiced} (numbers only)
    pauses: [], // [start, end] in session seconds
    pulse: [], // {t, v}
    hr: null, // latest /api/rppg result
    hrAt: -Infinity,
  };
}
S = freshState();
let CFG = { classes: [], detector: "—", pupil: { name: "none", unit: "ratio", low_confidence: true }, rppg: { min_fps: 7.5 } };
let lastResult = null;
let fps = 0;
let lastCapture = null;
let liveBusy = false;
let rppgBusy = false;
let serverOk = false;
let XAI = null; // {res, img, at}
let xaiBusy = false;

const sensors = { on: false, stream: null, audioCtx: null, tracker: null, audioT0: null, run: null, loopId: 0 };

const now = () => (performance.now() - S.t0) / 1000;

// ---------------------------------------------------------------- server

async function postJSON(url, body) {
  const r = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!r.ok) throw new Error(`${url}: ${r.status} ${await r.text()}`);
  return r.json();
}

async function loadHealth() {
  try {
    const r = await fetch("/api/health");
    const h = await r.json();
    CFG = { ...CFG, ...h };
    serverOk = h.status === "ok";
    $("st-server").textContent = serverOk ? "OK" : h.status.toUpperCase();
    buildBars();
    buildTraceLabels();
  } catch (e) {
    $("st-server").textContent = "OFFLINE";
    setTimeout(loadHealth, 2000);
  }
}

// ---------------------------------------------------------------- sensors (camera + mic)

const video = $("video");
const grab = document.createElement("canvas");

async function startSensors() {
  if (sensors.on) return;
  if (!$("in-subject-consent").checked) {
    $("cam-msg").textContent =
      "Confirm first that the subject is an adult volunteer who has agreed to be analysed.";
    return;
  }
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    $("cam-msg").textContent = "Camera API unavailable. Open this page via http://127.0.0.1 or localhost.";
    return;
  }
  const wantMic = $("in-mic").checked;
  $("cam-msg").textContent = "Requesting camera" + (wantMic ? " and microphone…" : "…");
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 1280 }, height: { ideal: 720 }, frameRate: { ideal: 30 } },
      // Raw signal for pitch/pause analysis: no automatic gain or noise suppression.
      audio: wantMic ? { echoCancellation: false, noiseSuppression: false, autoGainControl: false } : false,
    });
    sensors.stream = stream;
    video.srcObject = stream;
    await video.play();
    sensors.on = true;
    $("cam-msg").textContent = "";
    if (stream.getAudioTracks().length) await startAudio(stream);
    sensors.loopId++;
    frameLoop(sensors.loopId);
  } catch (e) {
    stopSensors();
    $("cam-msg").textContent = `Camera unavailable (${e.name || e}). Allow access and try again.`;
  }
  updateSensorUI();
}

async function startAudio(stream) {
  try {
    const ctx = new AudioContext();
    await ctx.audioWorklet.addModule("/static/audio-worklet.js");
    const src = ctx.createMediaStreamSource(stream);
    const tap = new AudioWorkletNode(ctx, "prosopo-tap", { numberOfInputs: 1, numberOfOutputs: 1 });
    const mute = ctx.createGain();
    mute.gain.value = 0; // keep the graph pulling without playing anything back
    src.connect(tap).connect(mute).connect(ctx.destination);
    sensors.audioCtx = ctx;
    sensors.tracker = new V.VoiceTracker(ctx.sampleRate);
    sensors.audioT0 = null;
    sensors.run = null;
    tap.port.onmessage = (ev) => onAudio(ev.data, ctx.sampleRate);
  } catch (e) {
    console.warn("Audio analysis unavailable", e);
    sensors.audioCtx = null;
  }
}

function stopSensors() {
  sensors.on = false;
  sensors.loopId++;
  if (sensors.stream) for (const tr of sensors.stream.getTracks()) tr.stop();
  sensors.stream = null;
  if (sensors.audioCtx) sensors.audioCtx.close();
  sensors.audioCtx = null;
  sensors.tracker = null;
  video.srcObject = null;
  $("cam-msg").innerHTML = "<span>Camera and microphone are off.<br>Click <b>Start sensors</b> to begin.</span>";
  const cv = $("overlay");
  cv.getContext("2d").clearRect(0, 0, cv.width, cv.height);
  updateSensorUI();
}

function updateSensorUI() {
  const cam = sensors.on;
  const mic = cam && !!sensors.audioCtx;
  const b = $("btn-sensors");
  b.textContent = cam ? "Stop sensors" : "Start sensors";
  b.classList.toggle("primary", !cam);
  b.setAttribute("aria-pressed", String(cam));
  $("in-mic").disabled = cam;
  for (const [id, on] of [["st-cam", cam], ["st-mic", mic]]) {
    $(id).textContent = on ? "ON" : "OFF";
    $(id).className = `v led ${on ? "on" : "off"}`;
  }
  $("voice-state").textContent = mic ? "LISTENING" : "MIC OFF";
  $("voice-state").className = `badge ${mic ? "" : "off"}`;
  updateControls();
}

function captureBlob(width) {
  const vw = video.videoWidth, vh = video.videoHeight;
  if (!vw || !vh) return Promise.resolve(null);
  const w = Math.min(width, vw), h = Math.round((vh * w) / vw);
  grab.width = w;
  grab.height = h;
  grab.getContext("2d").drawImage(video, 0, 0, w, h);
  return new Promise((res) => grab.toBlob(res, "image/jpeg", 0.85));
}

async function frameLoop(id) {
  while (sensors.on && id === sensors.loopId) {
    const width = parseInt($("in-width").value, 10) || 480;
    const t = now();
    const blob = await captureBlob(width);
    if (!blob) { await sleep(100); continue; }
    const fd = new FormData();
    fd.append("file", blob, "frame.jpg");
    try {
      const r = await fetch("/api/frame", { method: "POST", body: fd });
      if (!r.ok) throw new Error(`${r.status}`);
      const res = await r.json();
      if (!serverOk) { serverOk = true; $("st-server").textContent = "OK"; }
      if (sensors.on && id === sensors.loopId) ingest(res, t);
    } catch (e) {
      serverOk = false;
      $("st-server").textContent = "ERROR";
      await sleep(1000);
    }
  }
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

// ---------------------------------------------------------------- voice (in-browser only)

function onAudio(samples, sr) {
  if (!sensors.tracker) return;
  if (sensors.audioT0 === null) sensors.audioT0 = now() - samples.length / sr;
  const hop = V.C.HOP_S;
  for (const f of sensors.tracker.push(samples)) {
    const vf = { t: sensors.audioT0 + f.t, f0: f.f0, level_db: f.level_db, floor_db: f.floor_db, quiet: f.quiet, voiced: f.voiced };
    S.audio.push(vf);
    // Pauses: runs of quiet frames lasting >= MIN_PAUSE_S (same rule as voice.pauses).
    if (vf.quiet) {
      if (!sensors.run) sensors.run = { start: vf.t - hop / 2, seg: null };
      const end = vf.t + hop / 2;
      if (end - sensors.run.start >= V.C.MIN_PAUSE_S - 1e-9) {
        if (!sensors.run.seg) {
          sensors.run.seg = [sensors.run.start, end];
          S.pauses.push(sensors.run.seg);
          backfillPause(sensors.run.start);
        }
        sensors.run.seg[1] = end;
      }
    } else {
      sensors.run = null;
    }
    // Response latency: first run of MIN_VOICED_RUN voiced frames after the question marker.
    const q = S.current;
    if (q && q.latency === null && vf.t >= q.tStart && vf.voiced) {
      const lat = V.responseLatency(S.audio.slice(-V.C.MIN_VOICED_RUN), q.tStart);
      if (lat !== null) { q.latency = lat; renderVoice(); }
    }
  }
  if (S.audio.length > MAX_AUDIO_KEPT) S.audio.splice(0, S.audio.length - MAX_AUDIO_KEPT);
}

function backfillPause(t0) {
  for (let i = S.frames.length - 1; i >= 0 && S.frames[i].t >= t0; i--) S.frames[i].pause = 1;
}

function voiceAt(t) {
  // F0 near a video frame: median of voiced F0 over the preceding 100 ms; pause flag.
  if (!sensors.audioCtx) return { f0: null, pause: null };
  const f0s = [];
  for (let i = S.audio.length - 1; i >= 0; i--) {
    const a = S.audio[i];
    if (a.t > t) continue;
    if (a.t < t - 0.1) break;
    if (a.voiced) f0s.push(a.f0);
  }
  f0s.sort((a, b) => a - b);
  const f0 = f0s.length ? f0s[Math.floor(f0s.length / 2)] : null;
  const pause = sensors.run && sensors.run.seg && t >= sensors.run.start ? 1 : 0;
  return { f0, pause };
}

// ---------------------------------------------------------------- per-frame processing

function ingest(res, t) {
  if (lastCapture !== null) {
    const dt = t - lastCapture;
    if (dt > 0) fps = fps ? 0.9 * fps + 0.1 / dt : 1 / dt;
  }
  lastCapture = t;
  lastResult = res;
  CFG.detector = res.detector;
  if (res.classes && res.classes.length) CFG.classes = res.classes;
  const f = res.face;
  const pupil = res.pupil && res.pupil.available ? res.pupil.value : null;
  const hrOk = S.hr && S.hr.usable && t - S.hrAt <= HR_MAX_AGE_S;
  const voice = voiceAt(t);
  const fr = {
    t,
    probs: f ? f.probs : null,
    valence: f ? f.valence : null,
    arousal: f ? f.arousal : null,
    box: f ? f.box : null,
    landmarks: f ? f.landmarks : null,
    pupil,
    rgb: res.rppg && res.rppg.rgb ? res.rppg.rgb : null,
    hr: f && hrOk ? S.hr.bpm : null,
    f0: voice.f0,
    pause: voice.pause,
    expression: f ? f.expression : null,
    vol: null,
    motion: null,
    q: S.current ? S.current.n : null,
    phase: S.phase,
  };
  const prev = S.frames[S.frames.length - 1];
  if (prev && fr.probs && prev.probs) {
    const dt = t - prev.t;
    if (dt > 0 && dt <= MAX_GAP) {
      fr.vol = volatilityStep(prev.probs, fr.probs) / dt;
      fr.motion = motionStep(prev, fr, dt);
    }
  }
  S.frames.push(fr);
  if (S.frames.length > MAX_FRAMES_KEPT) S.frames.splice(0, S.frames.length - MAX_FRAMES_KEPT);
  renderFrame(res);
}

// Same definitions as signals.volatility / signals.head_motion.
function volatilityStep(p0, p1) {
  let s = 0;
  for (let i = 0; i < p1.length; i++) s += Math.abs(p1[i] - p0[i]);
  return 0.5 * s;
}
function motionStep(a, b, dt) {
  if (!a.box || !b.box) return null;
  const size = 0.5 * (Math.sqrt(a.box[2] * a.box[3]) + Math.sqrt(b.box[2] * b.box[3]));
  if (!(size > 0)) return null;
  let d;
  if (a.landmarks && b.landmarks) {
    d = 0;
    for (let i = 0; i < 5; i++) d += Math.hypot(b.landmarks[i][0] - a.landmarks[i][0], b.landmarks[i][1] - a.landmarks[i][1]);
    d /= 5;
  } else {
    d = Math.hypot(b.box[0] + b.box[2] / 2 - a.box[0] - a.box[2] / 2, b.box[1] + b.box[3] / 2 - a.box[1] - a.box[3] / 2);
  }
  return d / size / dt;
}

function serverFrames(t0, t1) {
  const out = [];
  for (const f of S.frames) {
    if (f.t < t0) continue;
    if (f.t > t1) break;
    out.push({
      t: f.t, probs: f.probs, valence: f.valence, arousal: f.arousal, box: f.box, landmarks: f.landmarks,
      pupil: f.pupil, hr: f.hr, f0: f.f0, pause: f.pause,
    });
  }
  return out;
}

function mergeEvents(evts) {
  for (const e of evts || []) {
    if (!S.events.some((x) => x.type === e.type && Math.abs(x.onset - e.onset) < 0.05)) S.events.push(e);
  }
  S.events.sort((a, b) => a.onset - b.onset);
}

function weights() {
  const w = {};
  for (const k of Object.keys(FEATURES)) w[k] = FEATURES[k].optional ? (included[k] ? 1 : 0) : 1;
  return w;
}

// ---------------------------------------------------------------- live analysis

async function liveTick() {
  if (liveBusy || !serverOk || !S.frames.length || S.phase === "calibrating") return;
  liveBusy = true;
  const t1 = S.frames[S.frames.length - 1].t;
  const t0 = Math.max(0, t1 - WINDOW_S);
  try {
    const res = await postJSON("/api/analyze", {
      frames: serverFrames(t0 - PREROLL_S, t1),
      baseline: S.baseline || { mean: {}, sd: {} },
      start: t0,
      end: t1,
      threshold: threshold(),
      classes: CFG.classes,
      weights: weights(),
    });
    mergeEvents(res.events);
    S.live = S.baseline ? res : null;
    renderIndex();
  } catch (e) {
    console.warn(e);
  } finally {
    liveBusy = false;
  }
}

async function rppgTick() {
  if (rppgBusy || !serverOk || !sensors.on || !S.frames.length) return;
  const tEnd = S.frames[S.frames.length - 1].t;
  const t = [], rgb = [];
  for (let i = S.frames.length - 1; i >= 0; i--) {
    const f = S.frames[i];
    if (f.t < tEnd - RPPG_WINDOW_S) break;
    t.push(f.t);
    rgb.push(f.rgb);
  }
  t.reverse();
  rgb.reverse();
  if (!rgb.some((v) => v)) { S.hr = null; renderHR(); return; }
  rppgBusy = true;
  try {
    const res = await postJSON("/api/rppg", { t, rgb, method: "pos" });
    S.hr = res;
    S.hrAt = tEnd;
    if (res.trace_t && res.trace_t.length) {
      const last = S.pulse.length ? S.pulse[S.pulse.length - 1].t : -Infinity;
      // Append only the new part; restart the line if there is a gap.
      for (let i = 0; i < res.trace_t.length; i++) {
        if (res.trace_t[i] > last + 1e-6) S.pulse.push({ t: res.trace_t[i], v: res.trace[i] });
      }
      if (S.pulse.length > 20000) S.pulse.splice(0, S.pulse.length - 20000);
    }
    renderHR();
  } catch (e) {
    console.warn(e);
  } finally {
    rppgBusy = false;
  }
}

// ---------------------------------------------------------------- explainability (on demand)

async function explainNow() {
  if (xaiBusy) return;
  if (!sensors.on) { $("xai-status").textContent = "Start sensors first."; return; }
  const width = Math.max(480, parseInt($("in-width").value, 10) || 480);
  const blob = await captureBlob(width);
  if (!blob) return;
  xaiBusy = true;
  const method = $("in-xai-method").value;
  $("btn-explain").disabled = true;
  $("xai-status").textContent = `computing ${method === "smoothgrad" ? "SmoothGrad" : "occlusion"}…`;
  const fd = new FormData();
  fd.append("file", blob, "frame.jpg");
  fd.append("method", method);
  try {
    const r = await fetch("/api/explain", { method: "POST", body: fd });
    if (!r.ok) {
      const j = await r.json().catch(() => ({}));
      throw new Error(j.detail || r.status);
    }
    const res = await r.json();
    const img = new Image();
    img.src = res.heatmap_png;
    await img.decode();
    XAI = { res, img, at: now() };
    $("xai-crop").src = res.crop_png;
    $("xai-caption").textContent = `${res.method === "smoothgrad" ? "SmoothGrad" : "Occlusion"} · ${res.target.toUpperCase()} ${(res.target_prob * 100).toFixed(0)}%`;
    $("xai-inset").hidden = false;
    $("btn-xai-clear").disabled = false;
    $("xai-status").textContent = `Snapshot ${mmss(XAI.at)} (${(res.elapsed_ms / 1000).toFixed(1)} s): pixels driving "${res.target}". Explains the model, not the person.`;
    applyOpacity();
    if (lastResult) drawOverlay(lastResult);
  } catch (e) {
    $("xai-status").textContent = `Explain failed: ${e.message}`;
  } finally {
    xaiBusy = false;
    $("btn-explain").disabled = false;
  }
}

function clearExplain() {
  XAI = null;
  $("xai-inset").hidden = true;
  $("btn-xai-clear").disabled = true;
  $("xai-status").textContent = "";
  if (lastResult) drawOverlay(lastResult);
}

function applyOpacity() {
  $("xai-crop").style.opacity = String(0.35 + 0.65 * xaiOpacity());
}
const xaiOpacity = () => (parseFloat($("in-xai-opacity").value) || 0) / 100;

// ---------------------------------------------------------------- workflow

function threshold() {
  const v = parseFloat($("in-threshold").value);
  return Number.isFinite(v) ? Math.min(99, Math.max(1, v)) : 50;
}

function setPhase(p) {
  S.phase = p;
  updateControls();
}

function calibrate() {
  if (!["idle", "ready"].includes(S.phase)) return;
  if (!sensors.on) { prompt("Start sensors first."); return; }
  if (!S.frames.length && !lastResult) { prompt("No frames yet: check the camera and server."); return; }
  const dur = Math.min(120, Math.max(10, parseFloat($("in-calib").value) || 20));
  S.calib = { tStart: now(), tEnd: null, dur };
  S.baseline = null;
  S.live = null;
  setPhase("calibrating");
  prompt("Calibrating: ask neutral questions (name, today's date, the room you are in) and have the subject answer aloud.");
}

async function finishCalibration() {
  S.calib.tEnd = now();
  setPhase("analyzing");
  try {
    const b = await postJSON("/api/baseline", {
      frames: serverFrames(S.calib.tStart, S.calib.tEnd),
      classes: CFG.classes,
      window_s: WINDOW_S,
    });
    mergeEvents(b.events);
    S.baseline = b;
    setPhase("ready");
    prompt(b.usable ? "Baseline recorded. Ask a question, then press Start question as you finish asking." : b.warning);
  } catch (e) {
    S.calib = null;
    setPhase("idle");
    prompt(`Calibration failed: ${e.message}`);
  }
  renderIndex();
}

function startQuestion() {
  if (S.phase !== "ready") return;
  const n = S.markers.length + 1;
  S.current = { n, tStart: now(), tEnd: null, latency: null };
  S.markers.push(S.current);
  setPhase("question");
  prompt(`Q${n} open. Press End answer when the subject finishes.`);
  renderVoice();
}

async function endAnswer() {
  if (S.phase !== "question") return;
  const q = S.current;
  q.tEnd = now();
  setPhase("analyzing");
  let res = null;
  try {
    res = await postJSON("/api/analyze", {
      frames: serverFrames(q.tStart - PREROLL_S, q.tEnd),
      baseline: S.baseline,
      start: q.tStart,
      end: q.tEnd,
      threshold: threshold(),
      classes: CFG.classes,
      weights: weights(),
    });
    mergeEvents(res.events);
  } catch (e) {
    prompt(`Analysis failed: ${e.message}`);
  }
  const round = {
    n: q.n,
    tStart: q.tStart,
    tEnd: q.tEnd,
    duration: q.tEnd - q.tStart,
    latency: q.latency,
    index: res ? res.index : null,
    call: res ? res.call : null,
    threshold: threshold(),
    weights: weights(),
    truth: null,
    z: res ? res.z : null,
    features: res ? res.features : null,
    events: res ? res.events.length : 0,
  };
  S.rounds.push(round);
  S.current = null;
  setPhase("awaiting");
  renderCall(round);
  renderRounds();
  renderVoice();
  prompt(round.call
    ? "Instrument call shown. Operator: record what actually happened (T = truth, L = lie)."
    : "No call (face not visible enough). Record the truth anyway (excluded from scoring) or continue.");
}

async function recordTruth(truth) {
  if (S.phase !== "awaiting") return;
  const r = S.rounds[S.rounds.length - 1];
  r.truth = truth;
  setPhase("ready");
  renderRounds();
  await updateScore();
  prompt("Recorded. Ask the next question, then press Start question.");
}

async function updateScore() {
  const scored = S.rounds.filter((r) => r.call && r.truth);
  try {
    S.score = await postJSON("/api/score", { calls: scored.map((r) => r.call), truths: scored.map((r) => r.truth) });
  } catch (e) {
    console.warn(e);
  }
  renderScore();
}

function reset() {
  if (!confirm("Reset the session? All frames, rounds and the baseline will be cleared from memory.")) return;
  S = freshState();
  lastCapture = null;
  if (sensors.tracker && sensors.audioCtx) {
    sensors.tracker = new V.VoiceTracker(sensors.audioCtx.sampleRate);
    sensors.audioT0 = null;
    sensors.run = null;
  }
  setConsent(false);
  clearExplain();
  renderAllStatic();
  prompt("Session cleared. Calibrate a baseline to begin.");
}

function prompt(text) {
  $("call-prompt").textContent = text || "";
}

function updateControls() {
  const p = S.phase;
  $("btn-calib").disabled = !sensors.on || !["idle", "ready"].includes(p);
  $("btn-start").disabled = p !== "ready";
  $("btn-end").disabled = p !== "question";
  $("btn-truth").disabled = p !== "awaiting";
  $("btn-lie").disabled = p !== "awaiting";
  $("btn-explain").disabled = !sensors.on || xaiBusy;
  const labels = {
    idle: "IDLE", calibrating: "CALIBRATING", ready: "READY", question: "QUESTION OPEN",
    analyzing: "ANALYSING", awaiting: "AWAITING TRUTH",
  };
  let txt = labels[p];
  if (p === "question" && S.current) txt = `Q${S.current.n} OPEN`;
  if (p === "calibrating" && S.calib) txt = `CALIBRATING ${Math.max(0, Math.ceil(S.calib.dur - (now() - S.calib.tStart)))} s`;
  $("st-phase").textContent = txt;
  $("st-baseline").textContent = S.baseline ? (S.baseline.usable ? "OK" : "POOR") : "NONE";
}

// ---------------------------------------------------------------- privacy: export consent

function setConsent(on) {
  $("in-consent").checked = on;
  for (const id of ["btn-json", "btn-csv-frames", "btn-csv-rounds"]) $(id).disabled = !on;
  const p = $("privacy");
  p.className = `privacy ${on ? "export" : "ok"}`;
  $("privacy-text").textContent = on ? "LOCAL · EXPORT ENABLED" : "LOCAL · NOTHING STORED";
}
const consented = () => $("in-consent").checked;

function download(name, text, type) {
  if (!consented()) return; // export requires the explicit switch
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([text], { type }));
  a.download = name;
  document.body.appendChild(a);
  a.click();
  setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 1000);
}
const stamp = () => new Date().toISOString().replace(/[:.]/g, "-").slice(0, 19);
const csvCell = (v) => (v === null || v === undefined || (typeof v === "number" && !Number.isFinite(v)) ? "" : String(v));

function exportJSON() {
  const doc = {
    disclaimer: "Educational demo. Facial signals cannot reliably detect lies.",
    exported_at: new Date().toISOString(),
    contents: "Numbers only: no images and no audio.",
    config: { classes: CFG.classes, detector: CFG.detector, pupil: CFG.pupil, index: CFG.index, threshold: threshold(), weights: weights() },
    baseline: S.baseline,
    calibration: S.calib,
    markers: S.markers,
    rounds: S.rounds,
    score: S.score,
    events: S.events,
    pauses: S.pauses,
    voice_frames: S.audio,
    frames: S.frames,
  };
  download(`prosopo-session-${stamp()}.json`, JSON.stringify(doc), "application/json");
}

function exportFramesCSV() {
  const cls = CFG.classes;
  const head = ["t", "phase", "question", "face", "expression", ...cls.map((c) => `p_${c}`), "valence", "arousal", "volatility", "head_motion", "pupil", "roi_r", "roi_g", "roi_b", "hr_bpm", "f0_hz", "pause", "box_x", "box_y", "box_w", "box_h"];
  const rows = [head.join(",")];
  for (const f of S.frames) {
    rows.push([
      f.t.toFixed(3), f.phase, f.q, f.probs ? 1 : 0, f.expression,
      ...cls.map((_, i) => (f.probs ? f.probs[i].toFixed(4) : "")),
      f.valence, f.arousal, f.vol, f.motion, f.pupil,
      ...(f.rgb || [null, null, null]), f.hr, f.f0, f.pause,
      ...(f.box || [null, null, null, null]),
    ].map(csvCell).join(","));
  }
  download(`prosopo-frames-${stamp()}.csv`, rows.join("\n"), "text/csv");
}

function exportRoundsCSV() {
  const feats = Object.keys(FEATURES);
  const head = ["question", "t_start", "t_end", "duration_s", "latency_s", "index", "threshold", "call", "truth", "match", "micro_events", ...feats.map((k) => `z_${k}`)];
  const rows = [head.join(",")];
  for (const r of S.rounds) {
    rows.push([
      r.n, r.tStart.toFixed(3), r.tEnd.toFixed(3), r.duration.toFixed(2), r.latency === null ? null : r.latency.toFixed(3),
      r.index === null ? null : r.index.toFixed(1), r.threshold, r.call, r.truth,
      r.call && r.truth ? (r.call === r.truth ? 1 : 0) : null, r.events,
      ...feats.map((k) => (r.z && r.z[k] !== null && r.z[k] !== undefined ? r.z[k].toFixed(3) : null)),
    ].map(csvCell).join(","));
  }
  download(`prosopo-rounds-${stamp()}.csv`, rows.join("\n"), "text/csv");
}

// ---------------------------------------------------------------- rendering: panels

const fmt = (v, d = 2, sign = false) =>
  v === null || v === undefined || !Number.isFinite(v) ? "—" : (sign && v >= 0 ? "+" : "") + v.toFixed(d);

function buildBars() {
  const el = $("bars");
  el.innerHTML = "";
  for (const c of CFG.classes) {
    el.insertAdjacentHTML("beforeend",
      `<span class="bar-name">${c}</span><div class="bar-track"><div class="bar-fill" data-c="${c}"></div></div><span class="bar-val num" data-v="${c}">—</span>`);
  }
}

function renderFrame(res) {
  const f = res.face;
  $("cam-readout").textContent = `DET ${String(res.detector).toUpperCase()} · ${fps.toFixed(1)} fps · ${Math.round(res.latency_ms)} ms`;
  $("fps-warning").textContent = fps > 0
    ? `micro-expr. < ${Math.round(2000 / fps)} ms missed`
    : "—";
  $("face-readout").textContent = f
    ? `FACE ${f.box[2]}×${f.box[3]} · ${f.score.toFixed(2)}${res.n_faces > 1 ? ` · ${res.n_faces} faces, largest` : ""}`
    : "NO FACE";
  $("expr-label").textContent = f ? f.expression : "—";
  $("expr-conf").textContent = f ? `${(f.confidence * 100).toFixed(0)}%` : "—";
  const top = f ? f.expression : null;
  CFG.classes.forEach((c, i) => {
    const bar = document.querySelector(`.bar-fill[data-c="${c}"]`);
    const val = document.querySelector(`.bar-val[data-v="${c}"]`);
    if (!bar) return;
    const p = f ? f.probs[i] : 0;
    bar.style.width = `${(p * 100).toFixed(1)}%`;
    bar.classList.toggle("top", c === top);
    val.textContent = f ? p.toFixed(2) : "—";
  });
  $("val").textContent = f ? fmt(f.valence, 2, true) : "—";
  $("aro").textContent = f ? fmt(f.arousal, 2, true) : "—";
  $("sent").textContent = f ? fmt(f.sentiment_score, 2, true) : "—";
  drawOverlay(res);
  drawVA();
  const pl = document.querySelector('.trace-label[data-k="pupil"] .flag');
  if (pl && res.pupil) pl.textContent = res.pupil.available ? (res.pupil.low_confidence ? "LOW CONFIDENCE" : "") : "UNAVAILABLE";
  const ps = document.querySelector('.trace-label[data-k="pupil"]');
  if (ps && res.pupil && res.pupil.note) ps.title = `${CHANNELS[5].tip}\n\nNow: ${res.pupil.note}`;
}

function drawOverlay(res) {
  const cv = $("overlay");
  const rect = cv.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  if (cv.width !== Math.round(rect.width * dpr) || cv.height !== Math.round(rect.height * dpr)) {
    cv.width = Math.round(rect.width * dpr);
    cv.height = Math.round(rect.height * dpr);
  }
  const g = cv.getContext("2d");
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, rect.width, rect.height);
  const iw = res.image.width, ih = res.image.height;
  const s = Math.min(rect.width / iw, rect.height / ih);
  const ox = (rect.width - iw * s) / 2, oy = (rect.height - ih * s) / 2;
  const X = (x) => ox + x * s, Y = (y) => oy + y * s;
  if (XAI) {
    // Heatmap snapshot, warped by the server onto the explained frame's coordinates.
    const xw = XAI.res.image.width, xh = XAI.res.image.height;
    const xs = Math.min(rect.width / xw, rect.height / xh);
    g.globalAlpha = xaiOpacity();
    g.drawImage(XAI.img, (rect.width - xw * xs) / 2, (rect.height - xh * xs) / 2, xw * xs, xh * xs);
    g.globalAlpha = 1;
  }
  const f = res.face;
  if (!f) return;
  const [x, y, w, h] = f.box;
  g.strokeStyle = "rgba(94,168,230,0.55)";
  g.lineWidth = 1;
  g.strokeRect(X(x) + 0.5, Y(y) + 0.5, w * s, h * s);
  g.strokeStyle = "rgba(94,168,230,1)";
  g.lineWidth = 2;
  const c = Math.min(w, h) * s * 0.14;
  for (const [cx, cy, dx, dy] of [[x, y, 1, 1], [x + w, y, -1, 1], [x, y + h, 1, -1], [x + w, y + h, -1, -1]]) {
    g.beginPath();
    g.moveTo(X(cx) + dx * c, Y(cy));
    g.lineTo(X(cx), Y(cy));
    g.lineTo(X(cx), Y(cy) + dy * c);
    g.stroke();
  }
  // label chip
  const label = `${f.expression.toUpperCase()} ${(f.confidence * 100).toFixed(0)}%`;
  g.font = "600 11px ui-monospace, SFMono-Regular, Menlo, monospace";
  const tw = g.measureText(label).width + 10;
  g.fillStyle = "rgba(10,13,17,0.78)";
  g.fillRect(X(x), Y(y) - 19, tw, 16);
  g.fillStyle = C.text;
  g.fillText(label, X(x) + 5, Y(y) - 7);
  // rPPG skin regions
  if (res.rppg && res.rppg.rois) {
    g.strokeStyle = "rgba(240,114,126,0.75)";
    g.lineWidth = 1;
    g.setLineDash([3, 2]);
    for (const [rx, ry, rw, rh] of res.rppg.rois) g.strokeRect(X(rx) + 0.5, Y(ry) + 0.5, rw * s, rh * s);
    g.setLineDash([]);
  }
  if (f.landmarks) {
    g.fillStyle = "rgba(226,179,88,0.95)";
    for (const [lx, ly] of f.landmarks) { g.beginPath(); g.arc(X(lx), Y(ly), 1.8, 0, 2 * Math.PI); g.fill(); }
  }
  if (res.pupil && res.pupil.eyes) {
    g.lineWidth = 1;
    for (const e of res.pupil.eyes) {
      g.strokeStyle = "rgba(201,168,115,0.8)";
      g.beginPath(); g.arc(X(e.centre[0]), Y(e.centre[1]), e.iris_radius * s, 0, 2 * Math.PI); g.stroke();
      if (e.pupil_radius) {
        g.beginPath(); g.arc(X(e.centre[0]), Y(e.centre[1]), e.pupil_radius * s, 0, 2 * Math.PI); g.stroke();
      }
    }
  }
}

function drawVA() {
  const cv = $("va-plot");
  const g = cv.getContext("2d");
  const W = cv.width, H = cv.height, m = 6;
  g.clearRect(0, 0, W, H);
  g.strokeStyle = C.grid;
  g.lineWidth = 1;
  for (let i = 0; i <= 4; i++) {
    const p = m + ((W - 2 * m) * i) / 4;
    g.beginPath(); g.moveTo(p + 0.5, m); g.lineTo(p + 0.5, H - m); g.stroke();
    g.beginPath(); g.moveTo(m, p + 0.5); g.lineTo(W - m, p + 0.5); g.stroke();
  }
  g.strokeStyle = "rgba(255,255,255,0.16)";
  g.beginPath(); g.moveTo(W / 2 + 0.5, m); g.lineTo(W / 2 + 0.5, H - m); g.moveTo(m, H / 2 + 0.5); g.lineTo(W - m, H / 2 + 0.5); g.stroke();
  g.fillStyle = C.dim;
  g.font = "9px ui-monospace, monospace";
  g.fillText("V+", W - m - 12, H / 2 - 3);
  g.fillText("A+", W / 2 + 3, m + 8);
  const P = (v, a) => [W / 2 + (v * (W - 2 * m)) / 2, H / 2 - (a * (H - 2 * m)) / 2];
  const tNow = S.frames.length ? S.frames[S.frames.length - 1].t : 0;
  const pts = [];
  for (let i = S.frames.length - 1; i >= 0; i--) {
    const f = S.frames[i];
    if (tNow - f.t > 3) break;
    if (f.valence !== null) pts.push([f.t, f.valence, f.arousal]);
  }
  pts.reverse();
  for (const [t, v, a] of pts) {
    const [x, y] = P(clamp(v, -1, 1), clamp(a, -1, 1));
    g.fillStyle = `rgba(94,168,230,${0.15 + 0.55 * (1 - (tNow - t) / 3)})`;
    g.fillRect(x - 1, y - 1, 2, 2);
  }
  if (pts.length) {
    const [, v, a] = pts[pts.length - 1];
    const [x, y] = P(clamp(v, -1, 1), clamp(a, -1, 1));
    g.strokeStyle = C.text;
    g.beginPath(); g.arc(x, y, 3.5, 0, 2 * Math.PI); g.stroke();
  }
}

const clamp = (x, a, b) => Math.min(b, Math.max(a, x));

function renderIndex() {
  const live = S.live;
  const idx = live && live.index !== null && live.index !== undefined ? live.index : null;
  $("idx-live").textContent = idx === null ? "—" : idx.toFixed(0);
  $("idx-live").classList.toggle("over", idx !== null && idx > threshold());
  $("gauge-fill").style.width = `${idx === null ? 0 : clamp(idx, 0, 100)}%`;
  $("gauge-thr").style.left = `${threshold()}%`;
  const tb = $("ztable");
  tb.innerHTML = "";
  for (const [k, meta] of Object.entries(FEATURES)) {
    const z = live && live.z ? live.z[k] : null;
    const v = live && live.features ? live.features[k] : null;
    const zz = z === null || z === undefined ? null : z;
    const w = zz === null ? 0 : (Math.min(Math.abs(zz), 4) / 4) * 50;
    const left = zz === null ? 50 : zz >= 0 ? 50 : 50 - w;
    const on = !meta.optional || included[k];
    const box = meta.optional
      ? `<input type="checkbox" class="inc" data-k="${k}" ${included[k] ? "checked" : ""} aria-label="Include ${meta.label} in the index" title="Include in the index (optional channel)">`
      : `<span class="fixed" title="Always included">●</span>`;
    tb.insertAdjacentHTML("beforeend",
      `<tr class="${on ? "" : "off"}${meta.optional ? " opt" : ""}"><td class="c">${box}</td><td>${meta.label}${meta.optional ? ' <span class="opt-tag">opt</span>' : ""}</td>` +
      `<td class="r">${fmt(v, meta.d)}${v === null || v === undefined ? "" : meta.unit}</td><td class="r">${fmt(zz, 2, true)}</td>` +
      `<td><div class="zbar"><span style="left:${left}%;width:${w}%"></span></div></td></tr>`);
  }
  for (const el of tb.querySelectorAll("input.inc")) {
    el.onchange = () => { included[el.dataset.k] = el.checked; renderIndex(); liveTick(); };
  }
}

function renderCall(r) {
  $("call-round").textContent = r ? `Q${r.n} · ${r.duration.toFixed(1)} s` : "—";
  $("call-index").textContent = r && r.index !== null ? `${r.index.toFixed(1)} / thr ${r.threshold}` : "—";
  const c = $("call-call");
  c.textContent = r && r.call ? r.call.toUpperCase() : r ? "NO CALL" : "—";
  c.className = `num call ${r && r.call ? r.call : ""}`;
}

function renderRounds() {
  const tb = $("rounds");
  tb.innerHTML = "";
  for (const r of [...S.rounds].reverse()) {
    const m = r.call && r.truth ? (r.call === r.truth ? "match" : "miss") : "";
    tb.insertAdjacentHTML("beforeend",
      `<tr><td>Q${r.n}</td><td class="r">${r.duration.toFixed(1)}s</td><td class="r">${r.latency === null ? "—" : r.latency.toFixed(2)}</td>` +
      `<td class="r">${r.index === null ? "—" : r.index.toFixed(1)}</td>` +
      `<td>${r.call || "—"}</td><td>${r.truth || "…"}</td><td class="${m}">${m === "match" ? "✓" : m === "miss" ? "✗" : ""}</td></tr>`);
  }
}

function renderScore() {
  const s = S.score;
  const pct = (x) => (x === null || x === undefined ? "—" : `${(x * 100).toFixed(0)}%`);
  $("sc-rounds").textContent = s ? s.rounds : 0;
  $("sc-correct").textContent = s ? s.correct : 0;
  $("sc-acc").textContent = s ? pct(s.accuracy) : "—";
  $("sc-ci").textContent = s && s.rounds ? `${pct(s.ci95[0])}–${pct(s.ci95[1])}` : "—";
  $("sc-p").textContent = s && s.rounds ? s.p_value.toFixed(3) : "—";
  $("sc-major").textContent = s ? pct(s.majority_baseline) : "—";
  $("sc-interp").textContent = s ? s.interpretation : "No rounds yet.";
}

const HR_TIP = "Pulse rate from subtle skin-colour changes on the forehead and cheeks (rPPG, POS method). Motion, talking, changing light and low frame rate degrade it; around 10 fps is borderline. Not a medical measurement.";
const HR_LABELS = {
  good: "GOOD", fair: "FAIR", poor: "POOR", insufficient_fps: "LOW FPS", warming_up: "COLLECTING",
  gaps: "FACE LOST", no_signal: "NO SIGNAL",
};

function renderHR() {
  const h = S.hr;
  const q = $("hr-quality");
  if (!sensors.on || !h) {
    $("hr-bpm").textContent = "—";
    q.textContent = sensors.on ? "NO FACE" : "OFF";
    q.className = "badge off";
    $("hr-note").textContent = sensors.on ? "needs a face" : "";
    return;
  }
  const usable = h.usable;
  $("hr-bpm").textContent = h.bpm !== null && h.bpm !== undefined && h.quality !== "poor" ? h.bpm.toFixed(0) : "—";
  $("hr-bpm").classList.toggle("muted", !usable);
  q.textContent = HR_LABELS[h.quality] || h.quality.toUpperCase();
  q.className = `badge ${h.quality === "good" ? "good" : h.quality === "fair" ? "fair" : "bad"}`;
  let note;
  if (h.quality === "insufficient_fps") note = `${h.fps.toFixed(1)} < ${h.min_fps.toFixed(1)} fps`;
  else if (h.quality === "warming_up") note = `${h.duration_s.toFixed(0)}/${CFG.rppg && CFG.rppg.min_window_s ? CFG.rppg.min_window_s : 6} s`;
  else if (h.snr_db !== null && h.snr_db !== undefined) note = `SNR ${h.snr_db.toFixed(1)} dB`;
  else note = "";
  $("hr-note").textContent = note;
  $("tile-hr").title = `${HR_TIP}\n\nNow: ${HR_LABELS[h.quality] || h.quality}. ${h.quality === "insufficient_fps" ? `Insufficient frame rate: ${h.fps.toFixed(1)} fps; 40-180 bpm needs more than 6 fps (Nyquist) and ${h.min_fps.toFixed(1)} fps with margin.` : h.note || ""}`;
  $("tile-hr").dataset.q = h.quality;
}

function renderVoice() {
  const mic = sensors.on && !!sensors.audioCtx;
  const last = S.audio.length ? S.audio[S.audio.length - 1] : null;
  const st = $("voice-state");
  if (!mic) {
    $("f0-hz").textContent = "—";
    st.textContent = "MIC OFF";
    st.className = "badge off";
    $("voice-level").textContent = "";
  } else if (last) {
    // Show the median F0 of the last 300 ms of voiced frames for a steadier readout.
    const rec = [];
    for (let i = S.audio.length - 1; i >= 0 && S.audio[i].t > last.t - 0.3; i--) if (S.audio[i].voiced) rec.push(S.audio[i].f0);
    rec.sort((a, b) => a - b);
    $("f0-hz").textContent = rec.length ? rec[Math.floor(rec.length / 2)].toFixed(0) : "—";
    const inPause = sensors.run && sensors.run.seg;
    st.textContent = last.voiced ? "VOICED" : inPause ? "PAUSE" : last.quiet ? "QUIET" : "UNVOICED";
    st.className = `badge ${last.voiced ? "good" : inPause ? "fair" : ""}`;
    $("voice-level").textContent = `${last.level_db.toFixed(0)} dBFS`;
    $("tile-pitch").dataset.floor = last.floor_db.toFixed(0);
  }
  // pauses in the last 30 s
  const tNow = now();
  const recent = S.pauses.filter((p) => p[1] >= tNow - 30);
  if (!mic) {
    $("pause-n").textContent = "—";
    $("pause-sub").textContent = "—";
  } else {
    $("pause-n").textContent = String(recent.length);
    $("pause-unit").textContent = recent.length === 1 ? "pause" : "pauses";
    const longest = recent.reduce((m, p) => Math.max(m, p[1] - p[0]), 0);
    const total = recent.reduce((m, p) => m + Math.min(p[1], tNow) - Math.max(p[0], tNow - 30), 0);
    $("pause-sub").textContent = recent.length ? `max ${longest.toFixed(1)} s · ${Math.round((100 * total) / 30)}%` : "≥ 250 ms quiet";
  }
  // response latency: open question first, otherwise the last round
  const q = S.current || (S.rounds.length ? S.rounds[S.rounds.length - 1] : null);
  if (!q) {
    $("lat-s").textContent = "—";
    $("lat-sub").textContent = mic ? "press S after asking" : "needs mic";
  } else if (q.latency === null || q.latency === undefined) {
    $("lat-s").textContent = "—";
    $("lat-sub").textContent = S.current ? `Q${q.n} · waiting…` : `Q${q.n} · no speech`;
  } else {
    $("lat-s").textContent = q.latency.toFixed(2);
    $("lat-sub").textContent = `Q${q.n} → first speech`;
  }
}

function renderAllStatic() {
  updateControls();
  renderIndex();
  renderCall(null);
  renderRounds();
  renderScore();
  renderHR();
  renderVoice();
}

// ---------------------------------------------------------------- rendering: traces

const AXIS_H = 18;
let ROW_H = 54;

function buildTraceLabels() {
  const el = $("trace-labels");
  el.innerHTML = "";
  for (const c of CHANNELS) {
    const sub = c.key === "pupil" ? (CFG.pupil.unit === "mm" ? "diameter, mm" : "pupil/iris ratio") : c.sub;
    const flag = c.key === "pupil" && CFG.pupil.low_confidence ? "LOW CONFIDENCE" : c.flag || "";
    el.insertAdjacentHTML("beforeend",
      `<div class="trace-label" data-k="${c.key}" style="height:${ROW_H}px;--c:${c.color}" title="${c.tip.replace(/"/g, "&quot;")}">` +
      `<span class="name">${c.name}</span><span class="sub">${sub}</span><span class="flag">${flag}</span></div>`);
  }
  el.insertAdjacentHTML("beforeend", `<div class="axis-spacer" style="height:${AXIS_H}px"></div>`);
}

function layoutTraces() {
  const wrap = $("trace-wrap");
  const H = Math.max(CHANNELS.length * 28 + AXIS_H, wrap.clientHeight);
  const rh = Math.max(28, Math.floor((H - AXIS_H) / CHANNELS.length));
  if (rh !== ROW_H) {
    ROW_H = rh;
    for (const el of document.querySelectorAll(".trace-label")) el.style.height = `${ROW_H}px`;
  }
}

function drawTraces() {
  layoutTraces();
  const cv = $("traces");
  const wrap = $("trace-wrap");
  const dpr = window.devicePixelRatio || 1;
  const W = wrap.clientWidth, H = CHANNELS.length * ROW_H + AXIS_H;
  if (cv.width !== Math.round(W * dpr) || cv.height !== Math.round(H * dpr)) {
    cv.width = Math.round(W * dpr);
    cv.height = Math.round(H * dpr);
    cv.style.height = `${H}px`;
  }
  const g = cv.getContext("2d");
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, W, H);
  const span = parseFloat($("in-span").value) || 60;
  const tEnd = Math.max(now(), span);
  const tStart = tEnd - span;
  const X = (t) => ((t - tStart) / span) * W;
  const plotH = CHANNELS.length * ROW_H;
  g.font = "10px ui-monospace, SFMono-Regular, Menlo, monospace";

  // alternating row bands
  CHANNELS.forEach((_, i) => {
    if (i % 2) { g.fillStyle = "rgba(255,255,255,0.012)"; g.fillRect(0, i * ROW_H, W, ROW_H); }
  });
  // baseline shading
  if (S.calib) {
    const a = X(S.calib.tStart), b = X(S.calib.tEnd ?? now());
    g.fillStyle = "rgba(94,168,230,0.07)";
    g.fillRect(a, 0, b - a, plotH);
    g.fillStyle = C.dim;
    g.fillText("BASELINE", Math.max(2, a + 4), plotH - 5);
  }
  // question windows
  for (const q of S.markers) {
    const a = X(q.tStart), b = X(q.tEnd ?? now());
    g.fillStyle = "rgba(226,179,88,0.06)";
    g.fillRect(a, 0, b - a, plotH);
  }
  // time grid
  g.strokeStyle = C.grid;
  g.lineWidth = 1;
  g.fillStyle = C.dim;
  const step = span <= 60 ? 5 : span <= 120 ? 10 : 30;
  for (let t = Math.ceil(tStart / step) * step; t <= tEnd; t += step) {
    const x = Math.round(X(t)) + 0.5;
    g.beginPath(); g.moveTo(x, 0); g.lineTo(x, plotH); g.stroke();
    if (x < W - 34) g.fillText(mmss(t), x + 3, plotH + 13);
  }
  // question markers
  for (const q of S.markers) {
    const a = Math.round(X(q.tStart)) + 0.5;
    g.strokeStyle = C.warn;
    g.beginPath(); g.moveTo(a, 0); g.lineTo(a, plotH); g.stroke();
    g.fillStyle = C.warn;
    g.fillText(`Q${q.n}`, a + 3, 10);
    if (q.tEnd !== null) {
      const b = Math.round(X(q.tEnd)) + 0.5;
      g.setLineDash([3, 3]);
      g.beginPath(); g.moveTo(b, 0); g.lineTo(b, plotH); g.stroke();
      g.setLineDash([]);
      const r = S.rounds.find((x) => x.n === q.n);
      if (r && r.index !== null) {
        g.fillStyle = C.dim;
        g.fillText(`${r.index.toFixed(0)}${r.call ? (r.call === "lie" ? " L" : " T") : ""}`, b + 3, 10);
      }
    }
  }
  // rows
  const vis = S.frames.filter((f) => f.t >= tStart - 1);
  CHANNELS.forEach((c, i) => {
    const y0 = i * ROW_H;
    g.strokeStyle = C.line;
    g.beginPath(); g.moveTo(0, y0 + ROW_H + 0.5); g.lineTo(W, y0 + ROW_H + 0.5); g.stroke();
    if (c.key === "micro") return drawEvents(g, c, y0, X, tStart);
    if (c.key === "pulse") return drawPulse(g, c, y0, X, tStart, W);
    if (c.key === "pitch") return drawPitch(g, c, y0, X, tStart, W);
    const vals = vis.map((f) => f[c.key]);
    const [lo, hi] = rangeFor(c, vals);
    const Y = (v) => y0 + ROW_H - 6 - ((v - lo) / (hi - lo || 1)) * (ROW_H - 12);
    if (lo < 0 && hi > 0) {
      g.strokeStyle = "rgba(255,255,255,0.08)";
      g.setLineDash([2, 3]);
      g.beginPath(); g.moveTo(0, Math.round(Y(0)) + 0.5); g.lineTo(W, Math.round(Y(0)) + 0.5); g.stroke();
      g.setLineDash([]);
    }
    line(g, vis.map((f) => [f.t, f[c.key]]), X, (v) => Y(clamp(v, lo, hi)), c.color);
    axisLabel(g, fmt(hi, hi >= 10 ? 0 : 2), W, y0 + 11);
    axisLabel(g, fmt(lo, lo <= -10 ? 0 : 2), W, y0 + ROW_H - 3);
    if (c.key === "pupil" && !vals.some((v) => v !== null && v !== undefined)) {
      g.fillStyle = C.dim;
      const note = lastResult && lastResult.pupil && lastResult.pupil.note ? lastResult.pupil.note : "no reading";
      g.fillText(`unavailable · ${note}`.slice(0, 140), 8, y0 + ROW_H / 2 + 4);
    }
  });
  g.strokeStyle = C.line;
  g.beginPath(); g.moveTo(0, plotH + 0.5); g.lineTo(W, plotH + 0.5); g.stroke();
}

function line(g, pts, X, Y, color, maxGap = MAX_GAP, width = 1.3) {
  g.strokeStyle = color;
  g.lineWidth = width;
  g.lineJoin = "round";
  g.beginPath();
  let pen = false, prevT = null;
  for (const [t, v] of pts) {
    const ok = v !== null && v !== undefined && Number.isFinite(v);
    if (!ok || (prevT !== null && t - prevT > maxGap)) pen = false;
    prevT = t;
    if (!ok) continue;
    const x = X(t), y = Y(v);
    if (pen) g.lineTo(x, y); else g.moveTo(x, y);
    pen = true;
  }
  g.stroke();
  g.lineWidth = 1;
}

function axisLabel(g, text, W, y) {
  const w = g.measureText(text).width + 6;
  g.fillStyle = "rgba(17,20,25,0.85)";
  g.fillRect(W - w, y - 9, w, 12);
  g.fillStyle = C.dim;
  g.fillText(text, W - w + 3, y);
}

function rowNote(g, text, y0) {
  g.fillStyle = C.dim;
  g.fillText(text, 8, y0 + ROW_H / 2 + 4);
}

function drawPulse(g, c, y0, X, tStart, W) {
  const pts = S.pulse.filter((p) => p.t >= tStart - 1).map((p) => [p.t, p.v]);
  if (!pts.length) {
    const h = S.hr;
    rowNote(g, !sensors.on ? "sensors off" : h && h.quality === "insufficient_fps"
      ? `insufficient frame rate (${h.fps.toFixed(1)} fps < ${h.min_fps.toFixed(1)} fps needed for 40-180 bpm)`
      : h ? (h.note || "collecting…") : "collecting skin-colour samples…", y0);
    return;
  }
  const mid = y0 + ROW_H / 2, amp = (ROW_H - 12) / 6; // +-3 sd fills the row
  line(g, pts, X, (v) => mid - clamp(v, -3, 3) * amp, c.color, 0.5, 1.2);
  const h = S.hr;
  if (h && h.bpm) axisLabel(g, `${h.bpm.toFixed(0)} bpm · ${(HR_LABELS[h.quality] || "").toLowerCase()}`, W, y0 + 11);
}

function drawPitch(g, c, y0, X, tStart, W) {
  const lo = Math.log(V.C.F0_MIN), hi = Math.log(V.C.F0_MAX);
  const Y = (f) => y0 + ROW_H - 5 - ((Math.log(f) - lo) / (hi - lo)) * (ROW_H - 10);
  // pauses: hatched bands
  g.save();
  g.beginPath();
  g.rect(0, y0, W, ROW_H);
  g.clip();
  for (const [a, b] of S.pauses) {
    if (b < tStart) continue;
    const xa = X(a), xb = X(b);
    g.fillStyle = "rgba(159,143,245,0.10)";
    g.fillRect(xa, y0, xb - xa, ROW_H);
    g.strokeStyle = "rgba(159,143,245,0.28)";
    for (let x = xa - ROW_H; x < xb; x += 6) {
      g.beginPath(); g.moveTo(Math.max(x, xa), y0 + ROW_H - Math.max(0, xa - x)); g.lineTo(Math.min(x + ROW_H, xb), y0 + Math.max(0, x + ROW_H - xb)); g.stroke();
    }
  }
  g.restore();
  // response-latency brackets (labels skipped where they would collide)
  let labelEnd = -Infinity;
  for (const q of S.markers) {
    if (q.latency === null || q.latency === undefined) continue;
    const a = X(q.tStart), b = X(q.tStart + q.latency), y = y0 + 8;
    g.strokeStyle = C.warn;
    g.beginPath(); g.moveTo(a, y); g.lineTo(b, y); g.moveTo(b, y - 3); g.lineTo(b, y + 3); g.stroke();
    const text = `${q.latency.toFixed(2)} s`;
    const tw = g.measureText(text).width;
    if (b + 3 > labelEnd && b + 3 + tw < W - 50) {
      g.fillStyle = C.warn;
      g.fillText(text, b + 3, y + 4);
      labelEnd = b + 3 + tw + 6;
    }
  }
  const pts = [];
  for (const a of S.audio) if (a.t >= tStart) pts.push([a.t, a.voiced ? a.f0 : null]);
  if (!sensors.audioCtx && !pts.length) { rowNote(g, "microphone off · audio is analysed in this browser only", y0); return; }
  line(g, pts, X, Y, c.color, 0.05, 1.6);
  axisLabel(g, `${V.C.F0_MAX} Hz`, W, y0 + 11);
  axisLabel(g, `${V.C.F0_MIN} Hz`, W, y0 + ROW_H - 3);
}

function drawEvents(g, c, y0, X, tStart) {
  g.font = "9px ui-monospace, monospace";
  let labelEnd = -Infinity;
  for (const e of S.events) {
    if (e.onset + e.duration < tStart) continue;
    const x = X(e.onset), w = Math.max(2, X(e.onset + e.duration) - x);
    const h = (ROW_H - 18) * clamp(e.peak - e.baseline, 0.1, 1);
    g.fillStyle = c.color;
    g.globalAlpha = 0.85;
    g.fillRect(x, y0 + ROW_H - 4 - h, w, h);
    g.globalAlpha = 1;
    const label = `${e.type.slice(0, 3)} ${Math.round(e.duration * 1000)}ms`;
    if (x + w + 2 > labelEnd) {
      g.fillStyle = C.dim;
      g.fillText(label, x + w + 2, y0 + ROW_H - 6);
      labelEnd = x + w + 2 + g.measureText(label).width + 4;
    }
  }
  g.font = "10px ui-monospace, SFMono-Regular, Menlo, monospace";
}

function rangeFor(c, vals) {
  if (Array.isArray(c.range)) return c.range;
  const v = vals.filter((x) => x !== null && x !== undefined && Number.isFinite(x)).sort((a, b) => a - b);
  if (!v.length) return [0, 1];
  const q = (p) => v[Math.min(v.length - 1, Math.floor(p * (v.length - 1)))];
  if (c.range === "auto0") return [0, Math.max(q(0.98) * 1.1, 0.05)];
  const lo = q(0.02), hi = q(0.98), pad = Math.max((hi - lo) * 0.15, 0.02);
  return [lo - pad, hi + pad];
}

function mmss(t) {
  const s = Math.max(0, Math.floor(t));
  return `${String(Math.floor(s / 60)).padStart(2, "0")}:${String(s % 60).padStart(2, "0")}`;
}

// ---------------------------------------------------------------- main loop

const TRACE_EVERY_MS = 66; // ~15 Hz redraw is smooth enough and keeps laptops cool
let lastVoiceRender = 0;
let lastTraceDraw = 0;
function tick() {
  if (S.phase === "calibrating" && now() - S.calib.tStart >= S.calib.dur) finishCalibration();
  const t = performance.now();
  if (t - lastTraceDraw >= TRACE_EVERY_MS) {
    lastTraceDraw = t;
    $("st-clock").textContent = mmss(now());
    $("st-frames").textContent = S.frames.length.toLocaleString("en-US");
    updateControls();
    drawTraces();
  }
  if (t - lastVoiceRender > 150) { renderVoice(); lastVoiceRender = t; }
  requestAnimationFrame(tick);
}

function bind() {
  $("btn-sensors").onclick = () => (sensors.on ? stopSensors() : startSensors());
  $("btn-calib").onclick = calibrate;
  $("btn-start").onclick = startQuestion;
  $("btn-end").onclick = endAnswer;
  $("btn-truth").onclick = () => recordTruth("truth");
  $("btn-lie").onclick = () => recordTruth("lie");
  $("btn-json").onclick = exportJSON;
  $("btn-csv-frames").onclick = exportFramesCSV;
  $("btn-csv-rounds").onclick = exportRoundsCSV;
  $("btn-reset").onclick = reset;
  $("in-consent").onchange = (e) => setConsent(e.target.checked);
  $("btn-explain").onclick = explainNow;
  $("btn-xai-clear").onclick = clearExplain;
  $("in-xai-opacity").oninput = () => { applyOpacity(); if (lastResult) drawOverlay(lastResult); };
  $("in-threshold").onchange = renderIndex;
  $("btn-info").onclick = () => {
    const p = $("formula");
    p.hidden = !p.hidden;
    $("btn-info").setAttribute("aria-expanded", String(!p.hidden));
  };
  document.addEventListener("keydown", (e) => {
    if ((e.target instanceof Element && e.target.matches("input, select, textarea")) || e.ctrlKey || e.metaKey || e.altKey) return;
    const k = e.key.toLowerCase();
    if (k === "c") calibrate();
    else if (k === "s") startQuestion();
    else if (k === "e") endAnswer();
    else if (k === "t") recordTruth("truth");
    else if (k === "l") recordTruth("lie");
    else if (k === "x") explainNow();
    else return;
    e.preventDefault();
  });
}

bind();
setConsent(false);
renderAllStatic();
drawVA();
buildTraceLabels();
updateSensorUI();
loadHealth();
setInterval(liveTick, LIVE_EVERY_MS);
setInterval(rppgTick, RPPG_EVERY_MS);
requestAnimationFrame(tick);
