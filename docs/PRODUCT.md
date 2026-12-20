# prosopo: product specification

prosopo estimates **visible facial expression** in images and video. For each detected face
it returns one of 8 expression categories, a derived sentiment polarity (negative, neutral,
positive) and continuous valence/arousal. It does **not** read minds, measure felt emotion, or
detect lies. This document defines who it is for, what it must never be used for, what its
outputs mean, and the bar it must clear before any release.

See also: [`MODEL_CARD.md`](../MODEL_CARD.md) and the deception harness README at
[`src/prosopo/experimental/deception/README.md`](../src/prosopo/experimental/deception/README.md).

## 1. Scope in one paragraph

A pretrained image backbone (CLIP ViT-B/16 by default; DINOv2 ViT-B/14 and ConvNeXt-B are
alternatives) is fine-tuned on one of AffectNet-7, AffectNet-8, RAF-DB or FER+. At inference,
YuNet detects up to 10 faces (largest first), each is aligned to a 5-point template, and the
model predicts expression probabilities and valence/arousal, averaged with a horizontal-flip
copy. Interfaces: `prosopo-predict` (image, video, webcam), `prosopo-eval` (metrics with
bootstrap CIs) and a FastAPI service (`POST /predict`, `GET /health`).

## 2. Target users and use cases

| User | Use case | Why it is acceptable |
|---|---|---|
| Affective-computing researchers | Reproducible baselines on RAF-DB, AffectNet, FER+; ablations across backbones | Datasets are licensed for this; results are aggregate |
| HCI / UX researchers (with consenting participants) | Aggregate expression trends while participants use a prototype, alongside self-report | Informed consent, aggregate analysis, no decision about an individual |
| Media and film analysis researchers | Describe expressions of actors or characters across a corpus | Analyses depicted expressions, not people's inner states |
| Accessibility prototypes (research stage) | Optional cue for users who find expressions hard to read, controlled by that user | The user owns the camera and the output; advisory only |
| ML educators | Teaching FER, calibration, dataset bias and evaluation hygiene | Non-commercial, educational |

Common thread: **the person whose face is analysed has consented, or the analysis is aggregate
and research-only, and no consequential decision about an individual is made from the output.**

## 3. Non-goals

- **Lie or truthfulness detection.** There is no validated facial signature of deception; see
  the harness README. The deception module is an off-by-default research harness with
  speaker-grouped cross-validation and a permutation test. The classroom demo in
  `src/prosopo/demo/` is a teaching tool whose purpose is to show, live, that a "deception index"
  built from facial, pulse and voice signals lands near chance. It must never be presented or used
  as a working lie detector, and the production API has no deception endpoint.
- **Inferring felt emotion, personality, intent, mental health or trustworthiness.** Facial
  movements are not reliable read-outs of internal emotional states
  ([Barrett et al., 2019, *Psychological Science in the Public Interest*](https://www.psychologicalscience.org/publications/emotional-expressions-reconsidered-challenges-to-inferring-emotion-from-human-facial-movements.html)).
  Outputs describe what a face looks like, in the label vocabulary of the training data.
- **Face recognition or identification.** prosopo stores no identity embeddings and does no
  matching. Adding re-identification is out of scope.
- **Commercial products.** All three supported datasets are licensed for non-commercial
  research only (section 8). Weights trained on them inherit that restriction.
- **Clinical diagnosis.** No medical claims, no clinical validation.

## 4. Prohibited uses

The following are prohibited and must be listed in any LICENSE/terms shipped with weights:

1. Any lie-detection, credibility, "truthfulness" or polygraph-like use, including interviews,
   interrogations, insurance claims, border or migration control, and courts.
2. Emotion inference on employees or students in workplaces or education institutions. In the
   EU this is banned by
   [AI Act Article 5(1)(f)](https://artificialintelligenceact.eu/article/5/) (applies since
   2 February 2025), except for medical or safety reasons.
3. Hiring, promotion, admission, credit, insurance, policing, or any decision with legal or
   similarly significant effect on a person.
4. Covert analysis: surveillance of people who have not been told and have not agreed,
   including CCTV, retail footfall and public-space monitoring.
5. Inferring protected attributes (race, gender, age, health, sexual orientation, politics).

**Classroom demo scope.** The demo in `src/prosopo/demo/` is an educational exception to item 1
in one narrow sense: it exists to show, live, that a polygraph-style index performs near chance.
It may be run only with consenting adult volunteers or the instructor as the subject, never on
minors, never as a condition of anything, and never to judge anyone. Item 2 still applies: in an
EU education institution, check with the institution before running it, because the AI Act
prohibition on emotion recognition there has only medical and safety exceptions. The UI blocks
the sensors until the operator confirms the subject is a consenting adult volunteer.
6. Analysing children outside an ethics-approved research protocol with guardian consent.
7. Ranking, scoring or profiling individuals over time.

## 5. User-facing outputs

`POST /predict` with a multipart image (max 10 MB) returns `{"faces": [...]}`, one object per
detected face, largest face first, at most 10. An empty list means no face passed the detector
threshold (0.7 for YuNet); it does **not** mean "neutral".

| Field | Type | Meaning | How to interpret |
|---|---|---|---|
| `box` | `[x, y, w, h]` ints | Face bounding box in input-image pixels | Use to overlay or to match faces across frames |
| `detector_score` | float in [0, 1] | YuNet face confidence. Always `1.0` when the Haar fallback is active (see `/health` → `detector`) | Below ~0.8, expect poor crops; treat the expression output as unreliable |
| `expression` | one of `neutral, happy, sad, surprise, fear, disgust, anger, contempt` | Arg-max class | A label for the *appearance* of the face, in the training dataset's vocabulary. `contempt` is only emitted by 8-class checkpoints (AffectNet-8, FER+) |
| `confidence` | float in (0, 1] | Probability of the arg-max class (softmax, flip-averaged) | See "Confidence" below. Not a probability that the person feels this emotion |
| `probabilities` | map class → float, sums to 1 | Full distribution over the checkpoint's classes (7 or 8) | Prefer this over `expression` when two classes are close; ambiguity is real (e.g. fear vs surprise, disgust vs anger) |
| `sentiment` | `negative, neutral, positive` | Arg-max of expression probabilities collapsed by a fixed map: happy → positive; neutral and surprise → neutral; sad, fear, disgust, anger, contempt → negative | A coarse, rule-derived polarity of the visible expression. Surprise is mapped to neutral because it is valence-ambiguous |
| `sentiment_score` | float in [-1, 1] | P(positive) − P(negative) | Near 0 means neutral **or** conflicting evidence; check `probabilities` |
| `valence` | float in [-1, 1] | Regressed pleasantness of the expression | Only meaningful for checkpoints trained with AffectNet valence/arousal labels. RAF-DB and FER+ have no such labels, so on those checkpoints this head is untrained and the value must be ignored (see roadmap R1) |
| `arousal` | float in [-1, 1] | Regressed activation/intensity | Same caveat as `valence` |

### Confidence

- The model is trained with label smoothing (0.1) or FER+ soft crowd labels and evaluated with
  flip test-time augmentation, so raw confidences are compressed below 1 and are **not
  calibrated by default**. Expected calibration error (ECE, 15 bins) is reported by
  `prosopo-eval`; until post-hoc calibration ships (roadmap R2), treat `confidence` as a
  ranking score, not a probability.
- Interpretation guidance for integrators (to be re-derived from each checkpoint's
  reliability diagram before release):
  - `confidence` < 0.4, or top-2 margin < 0.15: report "uncertain"; do not display a single label.
  - Faces with `detector_score` < 0.8, heavy occlusion, extreme pose (> ~45° yaw) or crops
    smaller than ~48 px are outside the validated operating range.
- For video, aggregate over time (the CLI uses an EMA with factor 0.6) rather than reacting to
  single frames. Short-lived spikes are usually noise.
- Accuracy on benchmark test sets is roughly 2 in 3 correct on AffectNet. A wrong label on any
  given face is expected, not exceptional.

## 6. Success metrics

### 6.1 Accuracy against the published state of the art

Primary metric: top-1 accuracy on the standard test split (AffectNet: the official validation
set, 500 images per class, i.e. balanced; so accuracy equals mean per-class recall there).
Always also report macro-F1, per-class recall, ECE and the 95% bootstrap CI that
`prosopo-eval` produces. Model selection uses only our validation split carved from
training data; the test split is used once per reported run.

Published SOTA (self-reported, single-model, image-level), as of December 2026:

| Benchmark | Best reported | Method (venue) | Other strong references |
|---|---|---|---|
| RAF-DB (7-class) | **92.76%** | POSTER-Var (Sci. Rep. 2026) [1] | MTSD-CF 92.63, DCS 92.57 [1]; BTN 92.54 [3]; POSTER++ 92.21 [2] |
| AffectNet-7 | **67.91%** | POSTER-Var [1] | DCS 67.66 [1]; BTN 67.60 [3]; POSTER++ 67.49 [2] |
| AffectNet-8 | **64.40%** | DCS (AAAI 2025) [1] | BTN 64.29 [3]; POSTER-Var 64.27 [1]; POSTER++ 63.77 [2] |
| FER+ (8-class) | **91.89%** | POSTER-Var [1] | POSTER 91.62, DCS 91.41 [1]; APViT 90.86 [4]; ViT+MAE 90.18 [5] |

Sources:
[1] Facial expression recognition via variational inference, Scientific Reports 2026, Table 2:
<https://pmc.ncbi.nlm.nih.gov/articles/PMC12923884/> ·
[2] POSTER++: <https://arxiv.org/abs/2301.12149> ·
[3] Batch Transformer (BTN), IEEE Access 2025, DOI 10.1109/ACCESS.2025.3628323:
<https://www.researchgate.net/publication/397226946_Batch_Transformer_Look_for_Attention_in_Batch> ·
[4] APViT: <https://arxiv.org/abs/2212.05463> ·
[5] Vanilla ViT with MAE pretraining: <https://arxiv.org/abs/2207.11081>

The field has plateaued: the top five methods on each benchmark sit within about 0.5 to 1
point of each other, which is comparable to our bootstrap CI width on RAF-DB (3,068 test
images). Claims of "beating SOTA" therefore require a CI and multiple seeds.

Release targets (single model, no extra training data, flip TTA allowed, 3 seeds, report
mean ± std):

| Benchmark | Gate (v1 must meet) | Stretch (match SOTA) |
|---|---|---|
| RAF-DB | ≥ 91.0% | ≥ 92.5% |
| AffectNet-7 | ≥ 66.0% | ≥ 67.5% |
| AffectNet-8 | ≥ 62.5% | ≥ 64.0% |
| FER+ | ≥ 90.0% | ≥ 91.5% |

Protocol caveats we must state next to any number: FER+ uses the official "majority" protocol
of microsoft/FERPlus (single votes removed, images kept only if one emotion has > 50% of the
remaining votes; `--protocol plurality` is available, and papers differ here); RAF-DB has no official
validation split, so ours is a stratified 10% of training; AffectNet-8 includes `contempt`.

### 6.2 Other quality targets

| Metric | Target |
|---|---|
| ECE (15 bins) after calibration | ≤ 0.05 on each test set |
| Macro-F1 | reported; no class recall below 0.35 on AffectNet-8 (contempt and disgust are the usual failures) |
| Valence / arousal CCC (AffectNet checkpoints) | ≥ 0.70 valence, ≥ 0.55 arousal (internal targets; SOTA survey pending, roadmap R6) |
| Sentiment (3-way) accuracy | reported per dataset; expected to exceed expression accuracy (a sanity check, since it is derived) |
| Fairness | see section 9 gates |
| Cross-dataset | train on AffectNet-7, test on RAF-DB (and vice versa); report the drop, target drop ≤ 15 points |

### 6.3 Latency targets (end to end, one 640×480 image with one face)

These are targets to be verified by a benchmark script (roadmap R4); they are not yet measured.

| Setting | Model | p50 | p95 | Notes |
|---|---|---|---|---|
| GPU (single modern datacenter or RTX-class GPU, bf16, batch 1) | CLIP ViT-B/16, flip TTA | ≤ 15 ms | ≤ 25 ms | Includes YuNet detection and alignment |
| GPU throughput | same, batch 64 crops | ≥ 1,000 faces/s | | Offline evaluation |
| CPU (8 x86 cores, fp32, batch 1) | CLIP ViT-B/16, flip TTA | ≤ 200 ms | ≤ 350 ms | Flip TTA doubles backbone cost; offer `tta_flip=false` for real-time |
| CPU real-time video | ConvNeXt or distilled small model, no TTA | ≤ 40 ms | ≤ 66 ms | ≥ 15 fps webcam on a laptop CPU |
| API overhead | | ≤ 10 ms | | Decode + JSON, excluding model |

Model load time ≤ 10 s; peak RAM ≤ 2 GB on CPU for ViT-B.

## 7. Privacy

Face images are personal data. Under GDPR, facial images processed "through specific technical
means" to uniquely identify someone are biometric data, a special category under
[Article 9](https://gdpr-info.eu/art-9-gdpr/). prosopo does not identify people, but deployers
should treat face images and expression outputs as sensitive personal data, because
expression inferences can reveal health, mood and other special-category information.

Requirements for prosopo and anyone deploying it:

- **No retention by default.** The API decodes the upload in memory and returns results; it
  must not write images, crops or embeddings to disk or logs. Log only request id, latency,
  face count and error codes.
- **Consent and notice.** Deployers need a lawful basis (in practice explicit consent for
  research participants), a clear notice, and a data protection impact assessment (DPIA)
  before processing faces of people in the EU/UK.
- **Data minimisation.** Prefer on-device or on-premise inference; return only the fields the
  application needs; aggregate over time and people where possible.
- **Transport and access.** The bundled API has no authentication or TLS; it is for local
  research use. Any networked deployment must add authN/Z, TLS, rate limits and
  request-size limits (10 MB already enforced).
- **Training data.** Raw datasets stay on access-controlled storage, are never committed to the
  repository, and are deleted when the licence or research purpose ends. Do not publish
  dataset images in docs or demos beyond what each licence permits.
- **Subject rights.** Since nothing is stored, access and erasure requests reduce to the
  deployer's own logs; document this in the deployer's privacy notice.
- **Network calls.** The only runtime download is the YuNet ONNX model from the OpenCV Zoo
  GitHub repository; no image data leaves the machine.

## 8. Dataset licences

| Dataset | Licence / terms | Consequence |
|---|---|---|
| AffectNet | Academic use licence agreement from the dataset owners; non-commercial research only | Weights trained on it are research-only |
| RAF-DB | Research-only agreement with the dataset owners; no redistribution | Same |
| FER+ | Microsoft FER+ labels over FER2013 images (Kaggle). The images were scraped from the web and carry no commercial-use grant | Treat as research-only |

No commercial use is permitted for models trained on these datasets. A commercial path would
require licensed or consented data collected for that purpose (roadmap R8).

## 9. Fairness evaluation plan

Known risks: FER models trained on AffectNet and RAF-DB were found to assign negative
expressions more often to non-white faces even when smiling or neutral, and many "in the wild"
images turned out to be posed (46.5% of sampled AffectNet, 35.3% of sampled RAF-DB)
([arXiv:2507.10755](https://arxiv.org/abs/2507.10755)). Open-source FER models were 11.7 to
15.2 points less accurate on adults aged 69+ than on younger adults
([arXiv:2611.00045](https://arxiv.org/abs/2611.00045)).

Plan:

1. **Slices.** RAF-DB ships gender, race (3 groups) and age (5 bins) annotations
   ([Xu et al., arXiv:2007.10075](https://arxiv.org/abs/2007.10075)). Add these to the RAF-DB
   manifest and report accuracy, macro-F1, per-class recall and ECE per slice, with bootstrap
   CIs. For AffectNet (no demographic labels), evaluate on an external, consented benchmark
   with self-reported attributes (e.g. FACES for age) rather than inferring attributes from
   faces.
2. **Directional error check.** For each slice, report the rate at which true `happy` and
   `neutral` faces are predicted as a negative class (sad, anger, disgust, fear, contempt).
   This is the harm that matters most for sentiment outputs.
3. **Gates for release.** Max-minus-min slice accuracy ≤ 5 points where the CI allows a
   conclusion, and false-negative-sentiment rate ratio between any two slices ≤ 1.25. Slices
   with fewer than 100 test images are reported but flagged as underpowered rather than gated.
4. **Mitigation if gates fail.** Re-balance sampling by slice, add consented data for the
   failing group, or refit the head on balanced data (the age study above found head refitting
   closed most of the gap). Document residual gaps in the model card; do not ship silently.
5. **Image conditions.** Also slice by detector score, face size, pose and occlusion proxies.

## 10. Roadmap

| Id | Item | Why |
|---|---|---|
| R1 | Return `valence`/`arousal` as `null` when the checkpoint had no VA supervision; record this in checkpoint metadata | Avoid emitting meaningless numbers from RAF-DB/FER+ checkpoints |
| R2 | Temperature scaling on the validation split, saved in the checkpoint; reliability diagrams in reports | Make `confidence` interpretable |
| R3 | Fairness slices for RAF-DB in manifests and `prosopo-eval` | Section 9 |
| R4 | Latency benchmark script (CPU/GPU, TTA on/off) in CI on a fixed machine | Verify section 6.3 |
| R5 | Train and report all four benchmarks × 3 backbones × 3 seeds; fill the model card table | Release gate |
| R6 | Valence/arousal SOTA survey and evaluation on AffectNet | Firm up CCC targets |
| R7 | Abstain output (`"expression": "uncertain"`) driven by calibrated thresholds | Safer UX |
| R8 | Explore commercially licensable or consented training data | Only path to any non-research use |
| R9 | API hardening: auth, TLS termination guidance, structured logs without image data | Section 7 |

The deception harness stays experimental. It will not get an endpoint, a UI or a model
release, whatever its results.
