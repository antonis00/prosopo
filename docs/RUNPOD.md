# Training on RunPod

One command per training run, with datasets, pretrained-weight caches and outputs on a RunPod
**network volume** so nothing is lost when a pod stops.

```bash
bash /workspace/prosopo/scripts/runpod/train.sh rafdb_clip
```

Files involved:

| File | Purpose |
|---|---|
| `scripts/runpod/setup.sh` | Idempotent pod setup: installs uv onto the volume, clones or updates the repo into `/workspace/prosopo`, `uv sync --frozen`, checks the GPU |
| `scripts/runpod/prepare_data.sh` | Builds manifests from `/workspace/raw` into `/workspace/data/processed` |
| `scripts/runpod/train.sh` | Train (one run per seed), evaluate, bias check, summary, optional pod stop |
| `scripts/runpod/env.sh` | Shared paths and cache locations (sourced by the others) |
| `docker/Dockerfile.train` | Optional custom image with the locked environment preinstalled |

> **Dataset licences.** AffectNet and RAF-DB are released for non-commercial research only,
> under agreements that forbid redistribution. Keep them on your **private** network volume.
> Never bake them into a container image, push such an image to a public registry, or put
> them in a public bucket. Treat checkpoints trained on them as research artefacts under the
> same terms.

---

## 0. Before you start: what costs money

RunPod bills **running pods per second of GPU time** and **storage per GB per month**.
Storage is billed even when nothing is running:

* **A stopped pod is not free.** Stopping releases the GPU (compute billing ends) but its
  volume disk keeps being billed, at a *higher* rate while idle ($0.20/GB/month idle vs
  $0.10/GB/month running). With a network volume, keep the pod's own volume disk at the
  minimum and terminate pods you no longer need.
* **A network volume is billed every month until you delete it**, whether or not any pod is
  attached ($0.09/GB/month standard tier). Deleting it destroys the data.
* If your balance reaches $0, pods stop; if storage charges still cannot be paid, RunPod may
  delete the volume and its data cannot be recovered. Download what you need (section 8).

**End-of-session checklist** (Pods page and Storage page of the console):

1. `STOP_POD=1` was set, or you stopped the pod yourself after the run.
2. Terminate pods you will not restart (a stopped pod still bills its disk).
3. When the project is over: download outputs, then **delete the network volume**.

Prices are from RunPod's [pricing page](https://www.runpod.io/pricing) ("Updated December 15,
2026"; read 2026-12-20). They change; check before relying on them.

---

## 1. Create a network volume

Console → **Storage** → **New Network Volume**.

* **Datacenter.** A network volume lives in one datacenter and can only be attached to pods
  in that datacenter (Secure Cloud only). Choose one that (a) lists the GPUs you want (RTX
  4090 for FER+/RAF-DB; A100 80GB or H100 for AffectNet; check the GPU availability shown when
  creating the volume) and (b) supports RunPod's S3-compatible API if you want to upload
  without a running pod. At the time of writing the S3 API covers EU-CZ-1, EU-RO-1, EUR-IS-1,
  EUR-NO-1, US-CA-2, US-GA-2, US-IL-1, US-KS-2, US-MD-1, US-MO-1, US-MO-2, US-NC-1, US-NC-2,
  US-NE-1 and US-WA-1 ([docs](https://docs.runpod.io/storage/s3-api)). Pick the one closest to
  you with the GPUs available.
* **Size.** Volumes can be grown later but not shrunk. Rough needs:
  FER+ ≈ 1 GB, RAF-DB ≈ 1 GB, AffectNet manually annotated set ≈ 60-120 GB depending on the
  release you have, plus ≈ 5 GB of 256 px crops per AffectNet manifest, ≈ 10 GB for the Python
  environment, uv cache and pretrained weights, and ≈ 1-2 GB per training run (checkpoints are
  ~1 GB each for ViT-B; `best.ckpt` and `last.ckpt` are kept).
  Suggested: **30 GB** without AffectNet (≈ $2.70/month), **200 GB** with it (≈ $18/month).

Layout used by the scripts:

```
/workspace/
  prosopo/                  code (git clone) + .venv
  raw/                      original dataset releases (private)
    ferplus/fer2013.csv, ferplus/fer2013new.csv
    RAF-DB/basic/{EmoLabel,Image/aligned,Annotation/manual}
    AffectNet/{training.csv,validation.csv,Manually_Annotated_Images}
  data/processed/<dataset>/manifest.csv
  outputs/<experiment>/<UTC timestamp>/seed<N>/...
  .cache/{huggingface,torch,prosopo,uv}
```

## 2. Upload datasets

Pick one:

* **S3-compatible API, no pod needed** (volume must be in a supported datacenter). Create an
  S3 API key under Console → Settings/Credentials → *S3 API keys*, then `aws configure` with the
  key's user id as access key and its secret. Upload:

  ```bash
  DC=eur-is-1            # your volume's datacenter, lower case
  VOL=<network volume id>
  aws s3 cp --recursive --region "${DC^^}" --endpoint-url "https://s3api-$DC.runpod.io/" \
      ./RAF-DB/basic "s3://$VOL/raw/RAF-DB/basic/"
  ```

  For many small files, upload one archive and extract it on the pod instead
  (`tar -xf /workspace/raw/rafdb.tar -C /workspace/raw`); it is much faster.

* **From a running pod**: `runpodctl send <file>` on your machine and `runpodctl receive
  <code>` on the pod, or `scp`/`rsync` over the pod's SSH (TCP port shown in *Connect*).
  Start a cheap pod (CPU or the cheapest GPU) in the volume's datacenter for this; do not pay
  for an A100 while uploading.

## 3. Choose how the code runs

### Option A (recommended): RunPod's official PyTorch template + `setup.sh`

Simplest: no image to build or host. The template only provides a CUDA-capable container with
SSH/Jupyter; `setup.sh` creates the project's own locked environment with uv
(`/workspace/prosopo/.venv`), so the template's preinstalled torch version does not matter.

Deploy a pod (section 4) with the template **RunPod PyTorch** (any recent tag), then in its
web terminal or over SSH:

```bash
# first time: clone (private repo: use a read-only deploy token, or upload the repo
# to /workspace/prosopo instead; setup.sh then uses that copy as is)
git clone https://github.com/<org>/prosopo.git /workspace/prosopo
bash /workspace/prosopo/scripts/runpod/setup.sh

# every later pod (re-installs uv on the fresh container disk, fast-forwards the repo, syncs)
bash /workspace/prosopo/scripts/runpod/setup.sh
```

The first `uv sync` downloads ≈ 5 GB of wheels (torch 2.16.0 with its bundled CUDA 13.2 libraries)
into the uv cache on the volume; later pods reuse it. The `.venv` lives on the network volume;
if imports feel slow, set `UV_PROJECT_ENVIRONMENT=/root/venv` before `setup.sh` and
`train.sh` to keep it on the (faster, but wiped on stop) container disk.

### Option B: custom image (`docker/Dockerfile.train`)

Useful when you start many pods or want a fixed, pre-built environment. Build on a machine with
Docker, push to a **private** registry, and create a RunPod template that uses it (registry
credentials under *Settings → Container registry auth*):

```bash
docker build -f docker/Dockerfile.train -t <registry>/<you>/prosopo-train:$(git rev-parse --short HEAD) .
docker push <registry>/<you>/prosopo-train:<tag>
```

* Base image: `nvidia/cuda:13.2.1-base-ubuntu24.04` by default. The torch 2.16.0 wheel pinned in
  `uv.lock` already bundles CUDA 13.2, cuDNN 9 and NCCL, so a large base adds nothing. The
  official image with matching versions, `pytorch/pytorch:2.16.0-cuda13.2-cudnn9-runtime`,
  also works (`--build-arg BASE_IMAGE=...`) but carries a second, unused copy of torch.
* The image contains code and Python packages only, no data and no weights.
* Container start command: arguments go to `train.sh`, e.g. set the template's *Container Start
  Command* to `rafdb_clip` (and env `STOP_POD=1`) for a fire-and-forget run, or `bash` for an
  interactive pod. `prepare` runs `prepare_data.sh`.
* `--build-arg RUN_AS=prosopo` gives a non-root user; it then needs write access to `/workspace`.

## 4. Start a pod

Console → **Pods** → **Deploy**:

1. **Network volume**: select yours (this pins the datacenter). It mounts at `/workspace`.
2. **GPU**: see the table below.
3. **CUDA version filter**: choose **13.2 or newer**. The locked torch build needs an NVIDIA
   driver that supports CUDA 13.2 (driver ≥ 580); on older hosts `torch.cuda.is_available()` is
   False and `setup.sh` stops with a message.
4. **Template**: RunPod PyTorch (option A) or your own (option B).
5. **Container disk**: 30 GB is plenty (the venv and caches are on the volume). **Volume disk**:
   not needed with a network volume.
6. **Environment variables** (optional): `WANDB_API_KEY` (as a RunPod *secret*), `STOP_POD=1`.
7. Shared memory: PyTorch DataLoader workers use `/dev/shm`. If you see `bus error` or
   `DataLoader worker ... killed`, lower `data.num_workers` (e.g. `data.num_workers=4`).

### GPU choice

| Dataset | Train images | GPU | Batch | Rough time / epoch* | Rough cost / run* |
|---|---:|---|---:|---:|---:|
| RAF-DB (`rafdb_clip`, 30 epochs) | ≈ 11k | RTX 4090 24 GB ($0.89/h) | 64 (default) | 0.5-1.5 min | < $1 |
| FER+ (`data=ferplus`, 25 epochs) | ≈ 25k | RTX 4090 24 GB | 64 (default) | 1-3 min | ≈ $0.5-1.5 |
| AffectNet-8 (`affectnet8_clip`, 20 epochs) | ≈ 285k | A100 80 GB ($2.09-2.19/h) | 128 (experiment default) | 6-15 min | ≈ $5-12 |
| AffectNet-8 | ≈ 285k | H100 SXM 80 GB ($4.39/h) | 128-256 | 4-10 min | ≈ $6-15 |

\* **Estimates, not measurements**: back-of-the-envelope for CLIP ViT-B/16 at 224 px in
bf16, assuming data loading keeps up (it often does not with RandAugment on few vCPUs; watch GPU
utilisation in `nvidia-smi`). Early stopping (patience 5) usually ends runs before the epoch
cap. Multiply by the number of seeds. Replace this table with your measured times after the
first run (the CSV log has a timestamped row per epoch).

Notes:

* An RTX 4090 also runs AffectNet at batch 64-128 in bf16; it is just slower. Prefer it if A100s
  are unavailable in your datacenter.
* If you raise `data.batch_size`, consider scaling `model.lr` with it; the shipped learning
  rates were set for the default batch sizes.
* `trainer.devices=auto` uses every GPU on the pod, but the scripts are designed for one GPU;
  multi-GPU pods cost more and DDP was not tuned here.

## 5. Prepare manifests (once per volume)

Run on the pod (RAF-DB and uncropped AffectNet manifests reference the raw images by relative path, so keep `raw/` and `data/processed/` side by side as below):

```bash
bash /workspace/prosopo/scripts/runpod/prepare_data.sh            # every dataset found in /workspace/raw
bash /workspace/prosopo/scripts/runpod/prepare_data.sh rafdb affectnet8
```

Existing manifests are skipped (`FORCE=1` rebuilds). If RAF-DB's `Annotation/manual` folder is
present, `manifest_attributes.csv` (gender, race, age group) is written too and the bias check
uses it automatically. AffectNet preparation crops ≈ 285k faces once; it takes a while and is
CPU-bound, so you can do it on a cheap CPU pod in the same datacenter.

## 6. Train: one command

```bash
cd /workspace/prosopo
bash scripts/runpod/train.sh rafdb_clip
SEEDS="1 2 3" bash scripts/runpod/train.sh rafdb_clip
SEEDS="1 2 3" STOP_POD=1 bash scripts/runpod/train.sh affectnet8_clip logger=wandb
bash scripts/runpod/train.sh none data=ferplus model=dinov2_vit_b14 trainer.max_epochs=20
```

Arguments: an experiment from `src/prosopo/configs/experiment` (or `none`), then any Hydra
overrides. Do not pass `seed=`; use `SEEDS`. What it does:

1. Composes the config to find the dataset, points `data.manifest` at
   `/workspace/data/processed/<dataset>/manifest.csv` (unless you override it), and checks
   that the manifest and a sample of its images exist.
2. Sets `HF_HOME`, `TORCH_HOME` and `PROSOPO_CACHE` to `/workspace/.cache/...` so the CLIP /
   DINOv2 weights and the YuNet face detector are downloaded once per volume.
3. For each seed: `prosopo-train ... hydra.run.dir=/workspace/outputs/<experiment>/<stamp>/seed<N>`.
   Training evaluates the best checkpoint on the test split (`eval_test/`); if that is missing
   it runs `prosopo-eval`. Then `scripts/bias_check.py` writes the slice report (`bias_test/`).
   Set `BIAS_CHECK=0` to skip it.
4. Writes `summary.json` and `summary.md` (per-seed test accuracy, balanced accuracy,
   macro-F1, ECE, largest slice gap; mean ± std across seeds).
5. With `STOP_POD=1`, stops the pod when the script exits, **including on failure**, via
   `runpodctl pod stop $RUNPOD_POD_ID` (older CLI: `runpodctl stop pod`), or RunPod's REST API
   if only `RUNPOD_API_KEY` is available. RunPod sets `RUNPOD_POD_ID` inside pods. Check once
   with `which runpodctl` and `echo $RUNPOD_POD_ID`; if neither stop method is available the
   script says so and **you must stop the pod yourself**.

Run it inside `tmux` (or `nohup ... &`) so it survives a closed browser tab or SSH session:

```bash
tmux new -s train
SEEDS="1 2 3" STOP_POD=1 bash scripts/runpod/train.sh rafdb_clip
# detach: Ctrl-b d    re-attach: tmux attach -t train
```

## 7. Monitor

* Live log: `tail -f /workspace/outputs/<experiment>/<stamp>/seed<N>/train.log`
* Metrics per epoch (CSV logger, default):
  `/workspace/outputs/.../seed<N>/logs/version_0/metrics.csv`, e.g.

  ```bash
  uv run --project /workspace/prosopo python -c "import pandas as pd, sys; \
  print(pd.read_csv(sys.argv[1]).groupby('epoch').last().filter(like='val/').tail())" \
      /workspace/outputs/rafdb_clip/<stamp>/seed1/logs/version_0/metrics.csv
  ```
* Weights & Biases: add `logger=wandb` (and optionally `wandb_project=...`) and set
  `WANDB_API_KEY` as a pod secret. Note that W&B then holds your metrics and configs (not the
  images).
* GPU: `watch -n 5 nvidia-smi`; low utilisation usually means the data loader is the
  bottleneck.

## 8. Download results

Everything is under `/workspace/outputs/<experiment>/<stamp>/`:
`summary.md`, `summary.json`, `run_info.txt`, and per seed `checkpoints/best.ckpt`,
`eval_test/metrics.json` + `confusion_matrix.png`, `bias_test/` (bias_report.md, PNG, JSON,
per-image attributes.csv), `logs/`, `config.yaml`, `train.log`.

* S3 API (no pod needed):
  `aws s3 sync --region "${DC^^}" --endpoint-url "https://s3api-$DC.runpod.io/" "s3://$VOL/outputs/rafdb_clip/" ./outputs/rafdb_clip/`
  (add `--exclude "*/last.ckpt"` to skip the extra checkpoints).
* From a running pod: `runpodctl send /workspace/outputs/rafdb_clip/<stamp>` then
  `runpodctl receive <code>` locally, or `scp -P <port> -r root@<ip>:/workspace/outputs/... .`

Then serve or evaluate locally, e.g. `make serve CKPT=outputs/rafdb_clip/<stamp>/seed1/checkpoints/best.ckpt`.

## 9. Stop and clean up (again)

| Thing | Billing while unused | Action |
|---|---|---|
| Running pod | GPU per hour | Stop it (`STOP_POD=1`, or console) |
| Stopped pod | its volume disk, at the idle rate | Terminate it if you will not restart it |
| Network volume | $/GB/month, always | Delete it when the project is done, after downloading |

A pod left running over a weekend costs ≈ $43 on an RTX 4090 and ≈ $105-210 on an A100/H100 at
the prices above.

## Make-style shortcuts

The repo's `Makefile` targets are for local development and are unchanged. On a pod:

```bash
bash scripts/runpod/setup.sh                       # ≈ make install + GPU check
bash scripts/runpod/prepare_data.sh                # build manifests
bash scripts/runpod/train.sh rafdb_clip            # train + eval + bias check + summary
uv run python scripts/bias_check.py --ckpt <best.ckpt> \
    --manifest /workspace/data/processed/rafdb/manifest_attributes.csv --split test \
    --out /workspace/reports/bias_rafdb            # bias check on its own
```

## Sources

* RunPod pricing (GPU and storage), page updated December 15, 2026: <https://www.runpod.io/pricing>
* Network volumes: <https://docs.runpod.io/storage/network-volumes>
* S3-compatible API: <https://docs.runpod.io/storage/s3-api>
* Stopping pods (`runpodctl pod stop $RUNPOD_POD_ID`, REST alternative):
  <https://docs.runpod.io/pods/manage-pods>, <https://docs.runpod.io/runpodctl/reference/runpodctl-stop-pod>
* Pod lifecycle and storage billing when stopped: <https://docs.runpod.io/pods/pod-lifecycle>
* Official PyTorch image tags (`2.16.0-cuda13.2-cudnn9-runtime`, pushed 2026-12-17):
  <https://hub.docker.com/r/pytorch/pytorch/tags>
