# Model card: prosopo expression recognition

Structure follows Mitchell et al., "Model Cards for Model Reporting" (FAT* 2019). Numbers marked
**TBD** are filled in from `prosopo-eval` reports after training; do not publish weights until
every TBD in section 8 is filled in. Product context, API semantics and release gates are in
[`docs/PRODUCT.md`](docs/PRODUCT.md).

## 1. Model details

- **Developed by:** the prosopo project. Version 0.1.0 (code); no released weights yet.
- **Task:** single-image facial expression recognition (FER) with an auxiliary valence/arousal
  regressor. Sentiment (negative/neutral/positive) is derived from the expression probabilities
  by a fixed mapping, not learned.
- **Label space:** 8 classes in canonical order `neutral, happy, sad, surprise, fear, disgust,
  anger, contempt`. 7-class checkpoints (RAF-DB, AffectNet-7) omit `contempt`.
- **Architecture:** a timm backbone with a LayerNorm on the pooled embedding, a linear
  expression head and a 2-layer MLP valence/arousal head with tanh output in [-1, 1].
  - Default: OpenAI CLIP ViT-B/16 with its native QuickGELU activation
    (`vit_base_patch16_clip_quickgelu_224.openai`), 224×224 input.
  - Alternatives: DINOv2 ViT-B/14 (`vit_base_patch14_dinov2.lvd142m`), ConvNeXt-B
    (`convnext_base.fb_in22k_ft_in1k`). A random-init ResNet-10t (`tiny`) exists for tests only.
- **Training:** AdamW; ViTs use layer-wise learning-rate decay 0.7 (heads at the base LR, each
  backbone layer below ×0.7), ConvNeXt a flat backbone LR × 0.1; weight decay 0.05 (none on
  norms, biases, position embeddings and class token), 1-epoch linear warm-up then cosine decay
  over all epochs, EMA of the weights (decay 0.9998 with warm-up), bf16 mixed precision,
  gradient clipping 1.0. Loss = cross-entropy with label smoothing 0.1 (or FER+ soft vote
  distributions where present) + 0.5 × [(1 − CCC) + MSE] on samples with valence/arousal labels.
  RandAugment (2 ops, magnitude 7) and random erasing (p = 0.25). AffectNet uses class-balanced
  sampling with 50,000 samples per epoch. Checkpoint selection (on the EMA weights; no early
  stopping by default) on our validation split: accuracy for RAF-DB/FER+, balanced accuracy for
  AffectNet. Balanced accuracy and macro F1 average over the classes present in the labels.
- **Inference:** YuNet face detection (OpenCV Zoo; Haar cascade fallback), 5-point similarity
  alignment with 25% margin, softmax probabilities averaged with a horizontally flipped copy.
- **Licence:** code licence TBD by the owner. **Weights trained on AffectNet, RAF-DB or FER+
  are for non-commercial research only** (section 7).
- **Citation / contact:** via the repository issue tracker.

## 2. Intended use

- **Primary uses:** research and education on facial expression recognition: benchmarking,
  ablations, calibration and fairness studies; aggregate analysis of visible expressions in
  consented research studies or media corpora.
- **Primary users:** ML and affective-computing researchers, HCI researchers working under
  ethics approval, educators.
- **What an output means:** the model's estimate of which training-set label annotators would
  give to the *appearance* of a face. It is not a measurement of a person's felt emotion,
  intent or honesty.

## 3. Out-of-scope uses

- **Deception, credibility or truthfulness assessment of any kind.** Faces are not a reliable
  lie signal. The `experimental/deception` harness exists only to test that hypothesis with
  speaker-grouped cross-validation and is off by default, with no API.
- Emotion inference on workers or students (prohibited in the EU by AI Act Art. 5(1)(f) except
  for medical or safety reasons), hiring, education, policing, border control, insurance,
  credit, or any decision about an individual.
- Covert or mass surveillance; analysis of people who have not consented.
- Identification, re-identification or inference of demographic or other protected attributes.
- Clinical or mental-health diagnosis.
- Any commercial use (dataset licences).
- Inputs outside the validated range: non-photographic faces, extreme pose, heavy occlusion,
  very small faces, infants and young children, non-human faces.

## 4. Factors

- **Groups:** age, gender presentation, skin tone / race (as annotated in RAF-DB: 3 race
  groups, 5 age bins, gender). Older adults and darker-skinned faces are documented risk groups
  for FER models (section 9).
- **Instrumentation:** camera quality, resolution and face size, compression, lighting,
  head pose, occlusion (masks, glasses, hands), and which face detector ran (YuNet vs Haar).
- **Environment:** posed vs spontaneous expressions. Audits found many "in the wild" images are
  posed; performance on spontaneous, subtle expressions is expected to be lower.
- **Cultural context:** the mapping between facial movements and emotion categories varies
  across cultures, people and situations. Label vocabularies reflect Western basic-emotion
  categories.
- **Evaluation factors reported:** per-class, per-dataset, per-demographic slice (RAF-DB),
  per detector-score bucket.

## 5. Metrics

- **Top-1 accuracy:** headline, for comparability with the literature. On AffectNet's balanced
  test set this equals mean per-class recall.
- **Balanced accuracy (mean per-class recall) and macro-F1:** robust to class imbalance
  (RAF-DB and FER+ test sets are dominated by happy and neutral).
- **Per-class F1 and recall, confusion matrix.**
- **95% bootstrap confidence intervals** (1,000 resamples) for accuracy and macro-F1.
- **Expected calibration error (ECE, 15 bins):** how far confidence is from empirical
  accuracy.
- **Valence/arousal:** concordance correlation coefficient (CCC) and RMSE, on AffectNet only.
- **Derived 3-way sentiment accuracy.**
- **Fairness:** max-minus-min slice accuracy and the rate at which true happy/neutral faces are
  predicted as negative classes, per slice.
- **Decision thresholds:** none by default; the API returns the full distribution. Abstention
  thresholds will be set from calibrated validation reliability curves.

## 6. Evaluation data

| Dataset | Test split used | Size | Notes |
|---|---|---|---|
| RAF-DB (basic) | Official test | 3,068 | 7 classes; no official val, so val = stratified 10% of train |
| AffectNet-7 | Official validation set (de-facto test in the literature) | 3,500 (500/class) | Balanced; val = 5% of train |
| AffectNet-8 | Official validation set | 4,000 (500/class) | Includes contempt |
| FER+ | FER2013 PrivateTest with FER+ labels | ≈3.1k after cleaning | FER+ "majority" protocol (microsoft/FERPlus): single votes removed as outliers, kept only if the top emotion has > 50% of the remaining votes (else, or if `unknown`/not-a-face wins, dropped); soft labels from the remaining votes; val = PublicTest |

Cross-dataset evaluation (AffectNet-7 ↔ RAF-DB) and demographic slices (RAF-DB) are planned.
Preprocessing at test time matches training: alignment, resize to 224, backbone normalisation,
flip TTA.

## 7. Training data

| Dataset | Content | Licence |
|---|---|---|
| AffectNet ([Mollahosseini et al.](https://arxiv.org/abs/1708.03985)) | ~440k manually annotated web images (roughly 290k in the 8 expression classes), with valence/arousal | Academic use licence agreement; non-commercial research only; no redistribution |
| RAF-DB | ~15k web images, 7 basic expressions, crowd-annotated; gender/race/age attributes | Research-only agreement with the dataset owners; no redistribution |
| FER+ ([labels](https://github.com/microsoft/FERPlus)) | 48×48 grayscale FER2013 web images (~35k) with 10 crowd votes each | FER+ labels from Microsoft; FER2013 images come from a Kaggle challenge and carry no commercial-use grant. Treated as research-only |

**Commercial use is not allowed** for any model trained on these datasets. Datasets are
downloaded by each user under their own agreement; the repository contains only manifest
builders (`scripts/prepare_data.py`) and never the images.

Known properties: heavy class imbalance (happy and neutral dominate; contempt and disgust are
rare), web-sourced images of mostly adults, many posed expressions, single-annotator labels on
most AffectNet images (noisy), crowd votes on FER+ and RAF-DB. AffectNet "None", "Uncertain"
and "No-Face" images are removed. Valence/arousal supervision exists **only** in AffectNet;
checkpoints trained on RAF-DB or FER+ alone have an untrained VA head whose outputs are
meaningless.

## 8. Quantitative analyses

### 8.1 Headline results vs published state of the art

Accuracy (%) on the test splits in section 6. Ours: mean ± std over 3 seeds with the 95%
bootstrap CI of the median seed. SOTA: best single-model result we could find, self-reported by
the authors, as of December 2026.

| Benchmark | prosopo CLIP ViT-B/16 | prosopo DINOv2 ViT-B/14 | prosopo ConvNeXt-B | SOTA reference |
|---|---|---|---|---|
| RAF-DB | TBD after training | TBD after training | TBD after training | 92.76 (POSTER-Var, 2026) [1] |
| AffectNet-7 | TBD after training | TBD after training | TBD after training | 67.91 (POSTER-Var, 2026) [1] |
| AffectNet-8 | TBD after training | TBD after training | TBD after training | 64.40 (DCS, AAAI 2025) [1] |
| FER+ | TBD after training | TBD after training | TBD after training | 91.89 (POSTER-Var, 2026) [1] |

Other reference points: POSTER++ 92.21 / 67.49 / 63.77 on RAF-DB / AffectNet-7 / AffectNet-8
[2]; BTN 92.54 / 67.60 / 64.29 [3]; APViT 91.98 RAF-DB, 66.91 AffectNet-7, 90.86 FER+ [4].

[1] Facial expression recognition via variational inference, *Scientific Reports* 2026, Table 2:
<https://pmc.ncbi.nlm.nih.gov/articles/PMC12923884/> ·
[2] POSTER++: <https://arxiv.org/abs/2301.12149> ·
[3] Batch Transformer, IEEE Access 2025:
<https://www.researchgate.net/publication/397226946_Batch_Transformer_Look_for_Attention_in_Batch> ·
[4] APViT: <https://arxiv.org/abs/2212.05463>

### 8.2 Secondary metrics (default backbone)

| Benchmark | Balanced acc. | Macro-F1 | ECE (raw) | ECE (calibrated) | Sentiment acc. | Valence CCC | Arousal CCC |
|---|---|---|---|---|---|---|---|
| RAF-DB | TBD after training | TBD | TBD | TBD | TBD | n/a | n/a |
| AffectNet-7 | TBD after training | TBD | TBD | TBD | TBD | TBD | TBD |
| AffectNet-8 | TBD after training | TBD | TBD | TBD | TBD | TBD | TBD |
| FER+ | TBD after training | TBD | TBD | TBD | TBD | n/a | n/a |

Per-class recall and confusion matrices: link `reports/<dataset>/metrics.json` and
`confusion_matrix.png` here once produced.

### 8.3 Disaggregated results (RAF-DB test, default backbone)

| Slice | n | Accuracy (95% CI) | Macro-F1 | Happy/neutral → negative rate |
|---|---|---|---|---|
| Gender: female / male | TBD | TBD after training | TBD | TBD |
| Race: Caucasian / African-American / Asian | TBD | TBD after training | TBD | TBD |
| Age: 0-3 / 4-19 / 20-39 / 40-69 / 70+ | TBD | TBD after training | TBD | TBD |
| Max − min gap | | TBD (gate ≤ 5 pts) | | TBD (ratio gate ≤ 1.25) |

### 8.4 Cross-dataset generalisation

| Train → Test | Accuracy | Drop vs in-domain |
|---|---|---|
| AffectNet-7 → RAF-DB | TBD after training | TBD |
| RAF-DB → AffectNet-7 | TBD after training | TBD |

## 9. Ethical considerations

- **Sensitive data:** face images are personal data, and biometric data under GDPR Art. 9 when
  processed to identify people. Expression outputs can reveal health or mood. The API keeps
  images in memory only; deployers need a lawful basis, notice, and a DPIA.
- **Scientific validity:** facial movements do not reliably reveal internal emotional states
  ([Barrett et al., 2019](https://www.psychologicalscience.org/publications/emotional-expressions-reconsidered-challenges-to-inferring-emotion-from-human-facial-movements.html)).
  Presenting outputs as "what someone feels", or as evidence of honesty, would mislead users
  and can harm the person analysed.
- **Bias:** models trained on AffectNet and RAF-DB were found to over-predict negative
  expressions for non-white faces, and audits estimate 35 to 47% of sampled images are posed
  ([arXiv:2507.10755](https://arxiv.org/abs/2507.10755)). Open-source FER models were 11.7 to
  15.2 points less accurate for adults aged 69+ ([arXiv:2611.00045](https://arxiv.org/abs/2611.00045)).
  We expect similar effects until section 8.3 shows otherwise.
- **Regulation:** EU AI Act Art. 5(1)(f) prohibits emotion recognition in workplaces and
  education (except medical or safety reasons); emotion recognition systems are otherwise
  high-risk or subject to transparency duties.
- **Deception:** deliberately not offered as a product feature. The experimental harness reports
  chance baselines and permutation tests, and its README explains why high scores usually mean
  leakage.
- **Dual use:** the same outputs could power covert surveillance or employee monitoring. Weights
  should ship only with terms that prohibit the uses in section 3.

## 10. Caveats and recommendations

- Benchmark accuracy is about 2 in 3 on AffectNet and about 9 in 10 on RAF-DB/FER+, which are
  easier and dominated by happy/neutral. Real-world, spontaneous, low-quality video will be
  worse; validate on your own consented data before drawing conclusions.
- Confidence is uncalibrated until temperature scaling ships; use the full probability vector
  and treat low-margin predictions as uncertain.
- `valence`/`arousal` are only meaningful for AffectNet-trained checkpoints.
- Sentiment is a fixed rule over expression probabilities (surprise → neutral), not a separate
  model; it inherits every expression error.
- 7-class and 8-class checkpoints are not interchangeable; `contempt` is never predicted by
  7-class models.
- If YuNet cannot be downloaded the Haar fallback runs, with lower recall, no landmarks (no
  alignment) and a constant `detector_score` of 1.0. Check `/health`.
- FER+ images are 48×48 grayscale; a FER+-only checkpoint is a poor choice for colour,
  high-resolution input.
- SOTA numbers are self-reported by their authors under slightly different protocols; compare
  with care and with confidence intervals.
