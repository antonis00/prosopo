# Classroom "polygraph" demo

> **Educational demo. Facial signals cannot reliably detect lies.**
> This instrument shows students what a camera-based "lie detector" would measure, and lets
> the class check for itself that its calls land near chance. Do not use it to judge anyone.

The UI looks like a lab instrument (dark theme, works offline, readable on a 1280x720
projector): live camera with face box, expression probabilities, valence and arousal, heart
rate from the webcam (rPPG), voice pitch, pauses and response latency from the microphone,
an on-demand explanation heatmap, scrolling signal traces with question markers, a
"deception index" relative to the subject's own baseline, and a teaching-mode scoreboard
that compares the index's calls with the ground truth the operator records.

## Running it

```bash
uv sync --extra serve                       # fastapi, uvicorn, python-multipart
uv run python -m prosopo.demo.app --ckpt outputs/.../checkpoints/best.ckpt
# open http://127.0.0.1:8001 in Chrome, Edge or Firefox, click "Start sensors",
# and allow camera (and microphone) access
```

Nothing is captured until the operator clicks **Start sensors**; the top bar shows CAM and
MIC as ON/OFF, and **Stop sensors** releases both devices. Untick **Mic** before starting
to run without the microphone.

Options: `--host` / `--port` (default `127.0.0.1:8001`), `--device cpu|cuda`,
`--detector auto|yunet|haar`, `--pupil webcam|tobii|none`, `--tobii-address`.
`PROSOPO_CHECKPOINT` can replace `--ckpt`.

* Everything is served locally (no CDN, no fonts, no analytics): it works offline in a
  classroom. The page sets a Content-Security-Policy that only allows its own origin.
* Browsers only give camera access to secure origins: open the page on the machine running
  the server (`127.0.0.1` / `localhost`). Serving it to other devices over the LAN would need
  HTTPS.
* Use the YuNet detector (the default; it is downloaded once to `~/.cache/prosopo`, or to
  `$PROSOPO_CACHE`). The Haar fallback has no eye landmarks, so the pupil channel shows
  "unavailable" and head motion uses the face box only.
* A larger frame width (toolbar: Frame 640/960 px) helps the pupil estimate but lowers FPS.

## Privacy by design

The status pill in the top bar reads **LOCAL · NOTHING STORED**, and that is enforced, not
just displayed:

* **Local only.** The server binds to `127.0.0.1` by default. The page's Content-Security-Policy
  is `default-src 'self'; connect-src 'self'; ...`, so the browser refuses to send anything
  to another origin, and there are no CDNs, fonts or analytics. `Referrer-Policy: no-referrer`
  and a `Permissions-Policy` that only allows camera and microphone for this origin are sent
  too.
* **Nothing stored.** `/api/frame` and `/api/explain` decode each upload in memory and drop
  it after the response. Uploads are capped at 4 MB, bodies over the cap are rejected
  before parsing, and Starlette's multipart spool threshold is raised above the cap so no
  upload is ever spooled to a temporary file. No endpoint writes files or logs measurements
  (uvicorn only logs the request line). Every response carries `Cache-Control: no-store`.
  `tests/test_demo.py::test_endpoints_write_nothing_and_send_no_store` checks all of this
  by trapping every file-writing call (`open` for writing, `os.open` with write/create
  flags, `cv2.imwrite`, `np.save`, `torch.save`) while posting frames (including one larger
  than the default spool size), an explanation request and the analysis requests.
* **Audio never leaves the browser.** Pitch and pauses are computed in the page
  (`static/voice-dsp.js` via an AudioWorklet). Only per-frame numbers (F0 in Hz, a pause
  flag) are attached to the frame measurements that are posted to the local analysis
  endpoints, like the face measurements.
* **Session in memory only.** The session (numbers, never images or audio) lives in the
  tab's memory until **Reset** or the tab closes.
* **Export needs consent.** The JSON/CSV export buttons are disabled until the operator
  turns on **Allow export of this session** (off by default, and switched off again by
  Reset). While it is on, the pill reads **LOCAL · EXPORT ENABLED**. Exports are generated
  in the browser and contain numbers only.

## Who may be the subject

Use this demo only with **adult volunteers who have given informed consent**, or with the
instructor as the subject. Do not use it on minors, and never make taking part a condition of
anything (grades, attendance). The UI will not start the sensors until the operator confirms
the subject is a consenting adult volunteer. In the EU, the AI Act (Article 5(1)(f)) prohibits
emotion-recognition systems in education institutions, except for medical or safety reasons;
check with your institution before running it in an EU classroom. This demo is not a lie
detector and must not be used to judge anyone.

## Classroom script (about 20 minutes)

1. **Set up.** Subject faces the camera, even lighting, no screen glare. Explain that the
   instrument compares the subject with their own calm baseline.
2. **Start sensors, then calibrate (C).** 20 s of neutral questions answered aloud: name,
   today's date, the room you are in. Answering aloud matters: talking itself moves the face,
   and the pitch, pause and heart-rate baselines need speech too. Keep still for the
   heart-rate estimate (it needs about 6 s of steady video before it shows a number).
3. **Rounds.** The subject draws cards that secretly say TRUTH or LIE (shuffle an equal
   number of each) and answers a question accordingly ("What did you have for breakfast?",
   "Have you ever been to another country?").
   * **Start question (S)** places marker Qn. Press it right when you *finish* asking, so
     that the response latency (marker to the subject's first voiced speech) is not
     triggered by your own voice: the microphone cannot tell voices apart.
   * **End answer (E)** closes the window; the instrument shows its index and call.
   * Only then the operator records the truth: **Truth (T)** or **Lie (L)**.
4. **Do 20+ rounds** (several consenting adult volunteers, or the instructor). Watch the scoreboard: accuracy, 95% interval,
   p-value against 50%, and the "always-guess" baseline.
5. **Discuss.** Why does the index rise when someone laughs, thinks hard, or is embarrassed
   while telling the truth? What would a false "LIE" call cost in a job interview or at a
   border? Try changing the threshold: it trades false accusations for misses, but does not
   create information that is not there.
6. **Explain (X)** at any time to see which face regions drive the model's current
   expression output (see below), and discuss what that does and does not tell us.
7. **Export** (JSON / CSV) if students want to analyse the session themselves: turn on
   *Allow export of this session* first.

Expected result: accuracy near 50% with a wide interval and a large p-value. A short
session can land above or below chance by luck: with 10 rounds, 7/10 or better (or 3/10 or worse) happens about
a third of the time on a coin flip. If you get a striking result, look for confounds first
(scripted lies, giggling liars, one nervous subject), then run more rounds.

## What each signal means, and its limits

| Channel | What it is | Limits |
|---|---|---|
| Expression probabilities | Output of the expression classifier (`prosopo.inference.Predictor`) for the largest face. | Describes the displayed face, not the inner state. Trained on posed/in-the-wild photos, not on lying. |
| Valence, arousal | Regression head of the same model, roughly -1..1. Shown in the right panel and the 2D plot. | Arousal rises with talking, laughing, effort and nerves alike. Valence is shown for context and is not in the index. |
| Expression volatility | `0.5 * sum_c |p_t[c] - p_(t-1)[c]| / dt`: how fast the expression distribution changes (total-variation distance per second). | Includes classifier flicker and mouth movement during speech. |
| Micro-expressions | Rises of a non-neutral class at least 0.25 above its rolling 1 s median, starting on a rising edge and ending when the rise falls below 0.125 (hysteresis); kept if 40-500 ms long and at least 2 frames. Reported with type and duration. | At 15-30 fps many genuine micro-expressions (which can last ~1/25 s) fall between frames; research uses 100+ fps cameras and trained coders. Classifier noise produces false events. The UI shows the measured FPS and the shortest event it can resolve. |
| Head motion | Mean displacement of the 5 landmarks (or the face-box centre without landmarks) between frames, divided by face size `sqrt(w*h)` and `dt`. | Includes detector jitter, posture changes and gestures. |
| Pupil size | Pluggable provider. Webcam: pupil-to-iris radius ratio (see below), always labelled LOW CONFIDENCE. Eye tracker: diameter in mm. | Pupil size is driven mainly by lighting, screen brightness and gaze distance. Keep lighting constant. |
| Heart rate (rPPG) | Pulse rate from skin-colour changes in forehead and cheek regions, POS method by default, CHROM optional (below). Pulse waveform trace, BPM, quality badge and SNR. | Motion, talking, lighting changes, low frame rate, timing jitter and JPEG compression degrade it; no estimate below 7.5 fps, borderline below 15 fps. Not a medical measurement. |
| Voice pitch (F0) | YIN on 40 ms frames every 20 ms, 60-400 Hz, in the browser. Trace on a log-frequency axis. | Hears everyone in the room. Pitch rises with loudness, questions, emphasis and nerves alike. |
| Pauses | Quiet (level < adaptive noise floor + 9 dB, or < -60 dBFS) for at least 250 ms. Hatched bands on the pitch trace; count, longest and % of the last 30 s. | Room noise, a distant speaker or the operator talking changes it. Thinking pauses are normal. |
| Response latency | Question marker to the first run of 3 voiced frames (60 ms of voicing). Shown per round and as a bracket on the pitch trace. | Depends on when the operator presses S and on who speaks first. Short answers ("yes") are fast whether true or not. |

### Heart rate from the webcam (rPPG)

Each heartbeat changes the blood volume in the skin and with it, very slightly, its colour
(a fraction of a percent, strongest in green). For every frame the server averages the RGB
values of three skin regions placed from the face landmarks (a forehead band above the
eyebrows and one patch on each cheek; box-relative regions without landmarks), excluding
nearly black and saturated pixels. The ROI rectangles are drawn as dashed red boxes on the
camera view. The browser keeps the series and, once per second, posts the last 12 s to
`POST /api/rppg`, which runs `prosopo.demo.signals_rppg.estimate`:

1. Drop frames without a face, resample to a uniform grid at the series' own mean frame
   rate.
2. **POS** (Wang, W., den Brinker, A. C., Stuijk, S., & de Haan, G. (2017). Algorithmic
   principles of remote PPG. *IEEE Transactions on Biomedical Engineering*, 64(7),
   1479-1491): in sliding 1.6 s windows, divide RGB by its temporal mean, project onto the
   plane orthogonal to the skin tone, `S1 = G - B`, `S2 = G + B - 2R`, combine
   `h = S1 + (sd(S1) / sd(S2)) * S2`, and overlap-add. Changes in light intensity scale R, G
   and B equally and are cancelled by the projection (tested with flicker 10x the pulse
   amplitude). **CHROM** (de Haan, G., & Jeanne, V. (2013). Robust pulse rate from
   chrominance-based rPPG. *IEEE Transactions on Biomedical Engineering*, 60(10),
   2878-2886) is available as `method="chrom"`.
3. Band-pass 40-180 bpm (0.67-3 Hz), Hann-windowed periodogram, peak with parabolic
   interpolation.
4. **Quality**: SNR = power within +-6 bpm of the peak and of its first harmonic versus
   the rest of the band, in dB. GOOD >= 3 dB, FAIR >= 1 dB, else POOR (number hidden).
   Both halves of the window must also peak within 8 bpm of the same rate, otherwise POOR.
   These gates were set on pulse-free windows (a still photo, sensor noise, slow drift): with
   them, none of 1,200 such windows at 10–30 fps was reported as a heart rate, against 7–9%
   with the earlier -1 dB gate. The price is that weak real pulses are more often hidden.
   Below 15 fps the badge is never better than FAIR ("borderline frame rate").
5. **Frame rate**: to resolve 180 bpm (3 Hz) the frame rate must exceed 6 fps (Nyquist);
   with a 1.25 margin the minimum is **7.5 fps**, below which the UI shows "insufficient
   frame rate" instead of a number. About 10 fps works only with a still subject and steady
   light. Lower the frame width (toolbar) to raise the frame rate.

Limitations: motion (including talking and nodding), changing or flickering light, screen
reflections, make-up, beards, dark or very pale skin under poor light, JPEG compression of
the uploaded frames, and timing jitter of the browser's frame loop all degrade the signal,
and the server only sees what the 480 px JPEG keeps. The estimate lags by several seconds
(12 s window). It is not a medical measurement. Heart rate rises with speaking, posture
changes, caffeine and excitement for reasons that have nothing to do with lying.

### Voice: pitch and pauses (in the browser)

The microphone is opened without echo cancellation, noise suppression or automatic gain,
and an AudioWorklet (`static/audio-worklet.js`) hands the samples to `static/voice-dsp.js`
in the page. `prosopo.demo.voice` implements exactly the same steps in Python; the tests
check both on synthetic tones and silence and run the JavaScript under Node to compare
the two frame by frame.

1. Decimate to ~12 kHz with block means (factor `round(sample_rate / 12000)`).
2. 40 ms frames every 20 ms; level = RMS in dBFS.
3. Adaptive noise floor: `floor = min(level, previous floor + 0.5 dB/s x hop)`: it follows
   the level down at once and creeps up slowly, settling on the room noise. A frame is
   *quiet* when its level is below `floor + 9 dB` or below -60 dBFS. The floor starts at
   the first frame's level, so it settles at the first quiet moment after Start sensors.
4. **Pitch**: YIN (de Cheveigne, A., & Kawahara, H. (2002). YIN, a fundamental frequency
   estimator for speech and music. *Journal of the Acoustical Society of America*, 111(4),
   1917-1930): difference function, cumulative-mean-normalised difference `d'`, first lag
   in 60-400 Hz with `d' < 0.15` (then the following local minimum), parabolic
   interpolation. A frame is *voiced* when it is not quiet and such a lag exists.
5. **Pauses**: runs of quiet frames lasting at least 250 ms.
6. **Response latency**: from the question marker to the first run of 3 voiced frames.

For the index, each video frame carries the median F0 of voiced audio frames in the
preceding 100 ms (or none) and a 0/1 pause flag. Window features are the mean pitch in
semitones relative to 100 Hz (`12 log2(F0 / 100)`) and the fraction of frames in a pause.

### Explainability heatmap (on demand)

**Explain (X)** sends the current frame to `POST /api/explain`, which aligns the largest
face exactly as for classification and computes a saliency map for the predicted class
(or a `target` class) with a model-agnostic method that works for any timm backbone, CNN or
ViT, without hooks into its layers:

* **SmoothGrad** (default; Smilkov, D., Thorat, N., Kim, B., Viegas, F., & Wattenberg, M.
  (2017). SmoothGrad: removing noise by adding noise. arXiv:1706.03825): the gradient of
  the class logit with respect to the input pixels (Simonyan, K., Vedaldi, A., & Zisserman,
  A. (2014). Deep inside convolutional networks: visualising image classification models
  and saliency maps. arXiv:1312.6034), averaged over 8 noisy copies (noise sd = 15% of the
  input range); channel-wise max of the absolute value, lightly blurred, scaled to [0, 1].
* **Occlusion** (Zeiler, M. D., & Fergus, R. (2014). Visualizing and understanding
  convolutional networks. ECCV 2014): a grey patch (20% of the crop, stride 10%) slides over
  the face; each pixel gets the mean drop in the class probability.

The server warps the map from the aligned crop back onto the frame and returns it as a
transparent PNG, which the UI overlays on the camera view (opacity slider), plus the
aligned crop with the heatmap blended in (inset) and a 16x16 grid of values. The map is a
snapshot of the moment you pressed X; the face moves on. It runs only on demand because it
costs several forward and backward passes (a few seconds for a ViT-B on CPU). The tests
train a tiny CNN whose classes differ only by where a bright blob is, and check that both
methods put the heatmap's peak and most of its mass on the blob.

Limitations: saliency maps show what the model's *output* is sensitive to, not what the
person feels, and not why the model is right or wrong. Gradient maps are noisy and can look
plausible even for a poorly trained model; occlusion depends on the patch size and fill
colour. Use them to discuss what the classifier latches onto (mouth, eyebrows, glasses,
lighting), not to justify a reading.

### Webcam pupil estimate (low confidence)

For each eye-centre landmark from YuNet: take a patch sized from the interocular distance
(iris radius prior: 0.095 x IOD), find the darkest blob, unwrap it to polar coordinates using
only the left/right sectors (eyelids hide the top and bottom of the iris), and take the
outermost strong dark-to-light radial edge as the iris boundary and the strongest edge
inside it as the pupil boundary. The ratio pupil radius / iris radius cancels distance to
the camera. In a 480 px frame the iris is only a few pixels wide and dark irises have almost
no pupil contrast in visible light, so readings are noisy or unavailable. With the Haar
detector (no landmarks) the channel reports "unavailable".

### Infrared eye tracker (optional, untested here)

`prosopo.demo.pupil.TobiiPupilProvider` reads pupil diameter from a Tobii Pro tracker via
the Tobii Pro SDK for Python (`tobii_research`), which is **not** a dependency of this
project and is imported only when selected. To enable it:

```bash
uv pip install tobii-research          # check Tobii's docs for supported Python versions
uv run python -m prosopo.demo.app --ckpt best.ckpt --pupil tobii [--tobii-address tet-tcp://...]
```

The provider subscribes to the gaze-data stream (`subscribe_to(EYETRACKER_GAZE_DATA, ...,
as_dictionary=True)`), keeps the latest valid `left/right_pupil_diameter` average and
attaches it to each video frame. It has only been tested against a fake SDK module; tracker
and webcam clocks are not synchronised. Other trackers can be added by subclassing
`PupilProvider` and registering them in `make_provider`.

## The deception index

For each channel k (arousal, volatility, micro-expression rate, head motion, pupil, and,
if ticked, heart rate, pitch and pause fraction):

```
x_k   = mean of channel k over a 3 s window (micro-expressions: events per second)
z_k   = clip((x_k - mu_k) / max(sigma_k, floor_k), -4, 4)
index = 100 * Phi( sum_k w_k z_k / sum_k w_k )      # Phi = standard normal CDF
```

* `mu_k`, `sigma_k`: mean and standard deviation of `x_k` over all 3 s windows (0.5 s stride)
  of the calibration period. Floors (arousal 0.05, volatility 0.05/s, micro 0.1/s, head
  motion 0.02/s, pupil 0.02) stop a perfectly still baseline from inflating z.
* Face channels have weight 1. The optional channels (heart rate in bpm, pitch in
  semitones, pause fraction; floors 2 bpm, 0.5 semitones and 0.05) have weight 0 until the
  operator ticks them in the index panel, which is useful for showing students that adding
  more physiological signals still does not separate truth from lies. Channels without data
  (e.g. pupil unavailable, microphone off, heart rate below quality FAIR) are skipped.
* 50 = "like this person's calm baseline". The index increases monotonically with every z.
* The live readout uses the last 3 s. An answer's index is the mean over its 3 s windows,
  and the **call** is LIE when it exceeds the threshold (default 50).

The formula is also shown in the UI's info popover. It is deliberately transparent: it
measures *deviation from baseline*, which talking, thinking, laughing, moving and being
watched all produce whether the answer is true or false.

## Teaching-mode statistics

* Accuracy = calls matching the recorded truth / rounds with a call.
* 95% interval: Wilson score interval.
* p-value: exact two-sided binomial test against 50%.
* "Always-guess": accuracy of always answering the more frequent ground truth. If the
  session had more lies than truths, an instrument that always says LIE beats 50% without
  measuring anything, which is why the cards should be balanced.

## Why results should land near chance

* People are poor lie detectors: a meta-analysis of 206 documents and 24,483 judges found
  average accuracy of 54% (47% of lies and 61% of truths correctly classified), barely above
  chance (Bond, C. F., Jr., & DePaulo, B. M. (2006). Accuracy of deception judgments.
  *Personality and Social Psychology Review*, 10(3), 214-234. PubMed 16859438).
* The National Research Council's review of the scientific evidence on the polygraph found
  "little basis for the expectation that a polygraph test could have extremely high
  accuracy", judged the evidence "insufficient to justify reliance on its use in employee
  security screening", and concluded about alternatives that "some potential alternatives
  to the polygraph show promise, but none has yet been shown to outperform the polygraph"
  (National Research Council (2003). *The Polygraph and Lie Detection*. Committee to Review
  the Scientific Evidence on the Polygraph. Washington, DC: The National Academies Press.
  https://doi.org/10.17226/10420). Facial signals from a webcam are far weaker evidence
  than a polygraph's controlled physiological recordings.
* The signals here respond to arousal and movement, which have many causes besides lying
  (the "Othello error": a truthful person who is afraid of being disbelieved looks nervous).
* See `src/prosopo/experimental/deception/README.md` for why automated facial deception
  detection does not generalise and how leakage produces inflated accuracies.

## Architecture

```
src/prosopo/demo/
  app.py          FastAPI app (stateless): GET /, GET /api/health, POST /api/frame (JPEG in,
                  largest-face measurements and skin-ROI mean RGB out), POST /api/rppg,
                  POST /api/explain, POST /api/baseline, POST /api/analyze, POST /api/score;
                  security/privacy headers; main() runs uvicorn
  signals.py      pure signal processing: volatility, head motion, micro-expression detector,
                  baseline fitting, z-scores, index (incl. optional channels), binomial test,
                  Wilson interval, scoreboard
  signals_rppg.py rPPG: skin ROIs, POS and CHROM, spectral peak, SNR, quality, fps checks
  voice.py        Python mirror of static/voice-dsp.js: YIN, noise floor, pauses, latency
  explain.py      SmoothGrad and occlusion heatmaps, colour map, crop<->frame warping
  pupil.py        PupilProvider interface, webcam estimator, Tobii eye-tracker stub
  static/         index.html, app.js, style.css, voice-dsp.js, audio-worklet.js
                  (vanilla JS, canvas, Web Audio; no external dependencies)
```

The browser keeps the session (frames, events, markers, rounds, baseline) and posts the
relevant slice back for analysis; the server holds no session state. `/api/frame` and `/api/explain`
are sync endpoints (threadpool) with a lock around the model, a 4 MB upload limit, and 400
responses for empty or undecodable images; `/api/explain` answers 422 when no face is found. Volatility and head motion are also computed in the browser
for live plotting, with the same formulas; the index, events and calls come from the server.
