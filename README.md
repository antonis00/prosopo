# prosopo

Facial expression and sentiment recognition with reproducible training and evaluation.

For each face in an image or video frame, prosopo predicts one of 8 expression categories
(`neutral, happy, sad, surprise, fear, disgust, anger, contempt`), a sentiment polarity derived
from them (negative / neutral / positive) and continuous valence and arousal. A pretrained
backbone (OpenAI CLIP ViT-B/16 by default; DINOv2 ViT-B/14 and ConvNeXt-B are alternatives) is
fine-tuned on AffectNet, RAF-DB or FER+, with a training and evaluation pipeline built for
honest numbers: a validation split carved from training data, a test split used once, bootstrap
confidence intervals, and metrics defined to match scikit-learn (see Evaluation).

## What it is, and what it is not

* It describes **visible facial expressions**. It does not measure felt emotion, intent,
  personality or truthfulness. The same expression has different causes in different people,
  cultures and situations.
* Accuracy on the benchmarks is far from perfect (the best published results are around 92% on
  RAF-DB and 64-68% on AffectNet) and varies across demographic groups. Treat every output as a
  noisy estimate, never as a basis for a decision about a person.
* Models trained on these datasets are for **non-commercial research and education** only
  (see [Datasets and licences](#datasets-and-licences)).
* It is **not a lie detector**. `src/prosopo/experimental/deception/` is an evaluation harness
  that measures, with speaker-grouped cross-validation and a permutation test, how little
  deception signal facial expressions carry. The classroom demo (below) lets students see the
  same thing for themselves.

Intended and prohibited uses, output semantics and release gates are in
[`docs/PRODUCT.md`](docs/PRODUCT.md); model details, evaluation protocol and limitations in
[`MODEL_CARD.md`](MODEL_CARD.md).

## Quickstart

Requires [uv](https://docs.astral.sh/uv/) and Python 3.11+.

```bash
uv sync --all-extras            # .venv from uv.lock: serve, experimental and tracking extras + dev tools
make smoke                      # tiny model, synthetic data, CPU, about a minute
uv run pytest                   # test suite (offline; never downloads data or weights)
```

`make help` lists all developer targets. [`CONTRIBUTING.md`](CONTRIBUTING.md) covers the daily
workflow, adding datasets or backbones, and reporting results reproducibly.

## Datasets and licences

None of the datasets can be redistributed, so none are included. Request access from their
owners, then convert each release into prosopo's manifest format (a CSV of image paths, splits
and canonical labels; see `src/prosopo/data/manifests.py`):

| Dataset | Access and terms | Prepare |
|---|---|---|
| **FER+** | FER2013 images (`fer2013.csv`, Kaggle "Challenges in Representation Learning: Facial Expression Recognition") + Microsoft FER+ votes (`fer2013new.csv`, [microsoft/FERPlus](https://github.com/microsoft/FERPlus)). The images were scraped from the web and carry no commercial-use grant: research only. | `uv run python scripts/prepare_data.py ferplus --fer2013 raw/fer2013.csv --ferplus raw/fer2013new.csv --out data/processed/ferplus` |
| **RAF-DB** (basic) | Research-only agreement with the dataset owners; no redistribution. Uses `EmoLabel/list_patition_label.txt` and `Image/aligned/`. | `uv run python scripts/prepare_data.py rafdb --root raw/RAF-DB/basic --out data/processed/rafdb` |
| **AffectNet** (manually annotated) | Academic licence agreement with the dataset owners; non-commercial research only. Uses `training.csv`, `validation.csv` and `Manually_Annotated_Images/`. | `uv run python scripts/prepare_data.py affectnet --root raw/AffectNet --classes 8 --out data/processed/affectnet8` (and `--classes 7 --out data/processed/affectnet7`) |

Protocol notes:

* **FER+** follows the official "majority" protocol of microsoft/FERPlus: single votes are
  removed as outliers, an image is kept only if one emotion has more than half of the remaining
  votes (and it is not `unknown` or not-a-face), and the remaining votes become a soft label.
  `--protocol plurality` keeps the plurality emotion instead. Splits: Training / PublicTest
  (validation) / PrivateTest (test).
* **RAF-DB** has no official validation split: 10% of training, stratified by class and seeded,
  becomes ours. Contempt does not exist in RAF-DB (7 classes).
* **AffectNet**: the official validation set is the de-facto test set in the literature and is
  used as our test split; our validation split is 5% of training. Faces are cropped once with
  the provided boxes (empty or out-of-image boxes are skipped and logged), a header-less
  `validation.csv` is detected and read with the training columns, and the per-split per-class
  counts are logged. `--classes 7` drops contempt.

Each command writes `manifest.csv` (plus images where needed) under `--out`; the data configs in
`src/prosopo/configs/data/` point at these default locations.

## Training

Training is configured with [Hydra](https://hydra.cc/); every run writes its resolved config,
`env.json` (git commit, torch version, seed), checkpoints, CSV logs and `result.json` under
`outputs/<data>/<model>/<timestamp>/`.

```bash
uv run prosopo-train                                  # FER+ with CLIP ViT-B/16 (defaults)
uv run prosopo-train +experiment=affectnet8_clip      # AffectNet-8, CLIP ViT-B/16, 20 epochs
uv run prosopo-train +experiment=rafdb_clip           # RAF-DB, CLIP ViT-B/16, 30 epochs
uv run prosopo-train data=affectnet7 model=dinov2_vit_b14
uv run prosopo-train data=rafdb seed=1,2,3 --multirun # three seeds
uv run prosopo-train logger=wandb                     # Weights & Biases instead of CSV
```

Config groups: `data=` `ferplus | rafdb | affectnet7 | affectnet8`, `model=` `clip_vit_b16 |
dinov2_vit_b14 | convnext_base | tiny` (random-init, tests only), `trainer=` `default | smoke`,
`+experiment=` `affectnet8_clip | rafdb_clip`. Any key can be overridden on the command line,
for example `model.lr=2e-4 data.batch_size=128 trainer.max_epochs=40`.

The recipe (details in the model card): AdamW with layer-wise learning-rate decay for ViTs
(`model.layer_decay`, 0.7; `null` gives a flat `backbone_lr_mult`), no weight decay on norms,
biases and position embeddings, warm-up then cosine decay over the full run (early stopping is
off by default, `early_stopping_patience=5` enables it), an EMA of the weights
(`model.ema_decay`, 0.9998, used for validation, checkpoint selection and the saved
`best.ckpt`), bf16 mixed precision, RandAugment (`data.randaugment_magnitude`, 7) and random
erasing, label smoothing or FER+ soft labels, an auxiliary valence/arousal loss, and
class-balanced sampling for AffectNet (`data.samples_per_epoch`, 50,000 per epoch). Checkpoints
are selected on the validation split: accuracy for FER+ and RAF-DB, balanced accuracy for
AffectNet.

Pretrained backbone weights are downloaded from the Hugging Face Hub through timm on first use.
For training on rented GPUs see [`docs/RUNPOD.md`](docs/RUNPOD.md).

## Evaluation

After training, the best checkpoint is evaluated once on the test split (`run_test=true`,
the default), and the result goes to `result.json` and `eval_test/`. To evaluate any checkpoint
on any split:

```bash
uv run prosopo-eval --ckpt outputs/.../checkpoints/best.ckpt \
    --manifest data/processed/rafdb/manifest.csv --split test --out reports/rafdb
```

This writes `metrics.json` and `confusion_matrix.png`: accuracy, balanced accuracy (mean
per-class recall), macro F1, ECE, sentiment accuracy, per-class F1/recall/support, 95% bootstrap
intervals, valence/arousal CCC and RMSE where labels exist, and the same point metrics without
flip test-time augmentation (`no_tta`) next to the default TTA numbers. Balanced accuracy and
macro F1 average over the classes present in the ground truth, so an 8-class model evaluated
on 7-class data is not penalised for the missing class. Balanced accuracy matches
`sklearn.metrics.balanced_accuracy_score`; macro F1 matches `sklearn.metrics.f1_score(average="macro",
labels=<classes in y_true>)`. scikit-learn's default macro F1 also averages over classes that
are only predicted, which gives lower numbers when the model predicts a class the test set lacks.

## Inference

Command line (image, video file or webcam):

```bash
uv run prosopo-predict --ckpt best.ckpt --image face.jpg --out annotated.jpg   # JSON to stdout
uv run prosopo-predict --ckpt best.ckpt --video clip.mp4 --out annotated.mp4
uv run prosopo-predict --ckpt best.ckpt --webcam 0                             # needs an OpenCV build with GUI
```

Faces are detected with OpenCV's YuNet (downloaded once to `~/.cache/prosopo` from a pinned
opencv_zoo commit and checked against its SHA-256; Haar cascade fallback offline), aligned to a
5-point template and classified. In videos, each face is tracked across frames by box overlap and
its probabilities are smoothed (`--smooth 0.6`, `0` = off); the label is recomputed from the
smoothed probabilities. The declared dependency is `opencv-python-headless`, which has no preview
window: for the webcam, pass `--out` to record instead, or install `opencv-python`.

REST API (FastAPI):

```bash
uv sync --extra serve
PROSOPO_CHECKPOINT=outputs/.../checkpoints/best.ckpt \
    uv run uvicorn prosopo.serve.api:app --host 127.0.0.1 --port 8000   # or: make serve CKPT=...
curl -F file=@face.jpg localhost:8000/predict
curl localhost:8000/health
```

`POST /predict` returns `{"faces": [...]}` with box, detector score, expression, confidence,
per-class probabilities, sentiment, sentiment score, valence and arousal for up to 10 faces.
Uploads are capped at 10 MB (oversized bodies are rejected before parsing and never spooled to
disk) and 40 megapixels; larger images are downscaled for detection; responses are
`Cache-Control: no-store`. A CPU inference image is defined in [`Dockerfile`](Dockerfile).

From Python:

```python
import cv2
from prosopo.inference import Predictor

predictor = Predictor("best.ckpt")
for face in predictor.predict(cv2.imread("face.jpg")):
    print(face.expression, face.confidence, face.sentiment, face.valence, face.arousal)
```

## Classroom demo

[`src/prosopo/demo/`](src/prosopo/demo/README.md) is an educational "polygraph" instrument for
teaching: a local web app that shows live expression probabilities, valence and arousal,
micro-expression events, head motion, a low-confidence webcam pupil estimate, heart rate from the
webcam and voice pitch and pauses, combines them into a transparent "deception index", and keeps
a scoreboard of its calls against the truth recorded by the operator. Its purpose is to let
students discover that the calls land **near chance**. It runs locally and stores nothing.

```bash
uv sync --extra serve
uv run prosopo-demo --ckpt outputs/.../checkpoints/best.ckpt   # http://127.0.0.1:8001
```

Read its [README](src/prosopo/demo/README.md) (classroom script, what each signal means and its
limits, privacy design) before using it with a class.

## Project layout

```
src/prosopo/
  configs/              Hydra configs: data/, model/, trainer/, experiment/
  data/                 manifests (dataset conversion), dataset, datamodule, transforms,
                        face detection and alignment
  models/               ExpressionNet (timm backbone + heads), losses
  lit_module.py         LightningModule: optimisation, TTA, validation metrics
  callbacks.py          EMA of the weights
  train.py              prosopo-train (Hydra entry point)
  evaluate.py           prosopo-eval
  metrics.py            metrics, bootstrap CIs, reports, confusion matrix plot
  inference.py          Predictor, temporal smoothing, drawing
  predict.py            prosopo-predict (image / video / webcam)
  serve/                FastAPI app and upload hardening
  labels.py             canonical label space, dataset label maps, sentiment mapping
  demo/                 classroom demo (prosopo-demo)
  experimental/deception/  deception-cue evaluation harness (not a lie detector)
scripts/                prepare_data.py, make_synthetic_dataset.py
tests/                  offline test suite (synthetic data, tiny model)
docs/                   PRODUCT.md, RUNPOD.md
```

## Results

Single model, flip TTA, mean ± std over 3 seeds on the official test split (AffectNet: the
official validation set). To be filled in from `result.json` / `prosopo-eval` reports; the
release gates are in [`docs/PRODUCT.md`](docs/PRODUCT.md#6-success-metrics).

| Benchmark | Backbone | Accuracy | Balanced accuracy | Macro F1 | No-TTA accuracy |
|---|---|---|---|---|---|
| RAF-DB (7) | CLIP ViT-B/16 | TBD | TBD | TBD | TBD |
| AffectNet-7 | CLIP ViT-B/16 | TBD | TBD | TBD | TBD |
| AffectNet-8 | CLIP ViT-B/16 | TBD | TBD | TBD | TBD |
| FER+ (8, majority) | CLIP ViT-B/16 | TBD | TBD | TBD | TBD |

## Documentation

* [`docs/PRODUCT.md`](docs/PRODUCT.md): scope, intended and prohibited uses, outputs, success
  metrics, privacy, dataset licences, fairness plan.
* [`MODEL_CARD.md`](MODEL_CARD.md): model details, training recipe, evaluation, limitations.
* [`CONTRIBUTING.md`](CONTRIBUTING.md): development setup and workflow.
* [`src/prosopo/demo/README.md`](src/prosopo/demo/README.md): classroom demo.
* [`src/prosopo/experimental/deception/README.md`](src/prosopo/experimental/deception/README.md):
  why facial deception detection does not work, and the harness that measures it.
* [`docs/RUNPOD.md`](docs/RUNPOD.md): training on RunPod GPUs.

## Licence

Code licence: TBD by the owner. Models trained on AffectNet, RAF-DB or FER+ inherit those
datasets' non-commercial research-only terms, whatever the code licence.
