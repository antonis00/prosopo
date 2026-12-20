# Contributing

## Setup

Requires [uv](https://docs.astral.sh/uv/) and Python 3.11+.

```bash
make install   # uv sync --all-extras: .venv from uv.lock, with serve/experimental/tracking extras + dev tools
make hooks     # install the pre-commit hooks (ruff, whitespace, YAML, large files, private keys)
make smoke     # end-to-end check: tiny model, synthetic data, CPU, under a minute
```

`uv.lock` is the single source of truth for versions. Add or bump dependencies with
`uv add <pkg>` / `uv lock --upgrade-package <pkg>` and commit `pyproject.toml` and `uv.lock` together.

## Daily workflow

| Command          | What it does                                                    |
| ---------------- | --------------------------------------------------------------- |
| `make format`    | `ruff check --fix` + `ruff format`                              |
| `make lint`      | ruff lint and format check, exactly as CI runs it               |
| `make test`      | pytest with coverage                                            |
| `make typecheck` | mypy on `src/` (advisory in CI for now)                         |
| `make smoke`     | synthetic dataset + 1-epoch tiny-model training run             |
| `make serve`     | REST API on port 8000: `make serve CKPT=path/to/best.ckpt`      |
| `make check`     | lint + typecheck + test                                         |

Before opening a pull request run `make lint test smoke`. CI runs lint, then tests and the smoke
run on Python 3.11 and 3.12 with CPU-only torch. Pre-commit runs on staged files at commit time;
run it on everything with `uv run pre-commit run --all-files`. Keep the ruff `rev` in
`.pre-commit-config.yaml` equal to the ruff version in `uv.lock`.

Never commit data, checkpoints or run outputs (`data/`, `outputs/`, `*.ckpt` are ignored; the
large-file hook blocks anything over 1 MB). Keep tests fast and offline: use the `tiny` model
(`pretrained: false`) and the synthetic manifest from `tests/conftest.py`, never real datasets
or downloaded weights.

## Adding a dataset

1. Write a `prepare_<name>()` function in `src/prosopo/data/manifests.py` that converts the
   native release into the manifest CSV format documented at the top of that file (`path`,
   `split`, `label` in the canonical expression order of `prosopo.labels.EXPRESSIONS`, optional
   `soft_*`, `valence`, `arousal`). Map native labels through a dict in `prosopo/labels.py`.
   Carve validation from train with the existing stratified, seeded helper; never select models
   on the official test split.
2. Add a subcommand to `scripts/prepare_data.py`.
3. Add `src/prosopo/configs/data/<name>.yaml` (copy `ferplus.yaml`: `name`, `manifest`,
   `num_classes`, `monitor`, loader and augmentation settings).
4. Add a test that builds a tiny fake release in `tmp_path` and checks the manifest (label
   mapping, splits, no test leakage). See `tests/test_manifests.py`.
5. Document the dataset's licence and access terms in the pull request. Do not commit the data.

## Adding a backbone

1. Add `src/prosopo/configs/model/<name>.yaml` (copy `convnext_base.yaml`). `backbone` is a
   [timm](https://github.com/huggingface/pytorch-image-models) model name, including the
   pretrained tag; set `img_size` to the backbone's native input size and tune `lr`,
   `layer_decay` (or `backbone_lr_mult` with `layer_decay: null`), `ema_decay` and
   `drop_path_rate`.
2. Check it builds: `uv run prosopo-train model=<name> model.pretrained=false trainer=smoke
   data.manifest=data/processed/synthetic/manifest.csv data.num_workers=0`.
3. Optionally add `configs/experiment/<dataset>_<name>.yaml` with the tuned recipe.

## Reporting results reproducibly

A result is reportable only if someone else can regenerate it from the repository:

- Train from a committed state with a clean working tree. Each run directory under
  `outputs/<data>/<model>/<timestamp>/` holds the resolved Hydra config (`.hydra/`), `env.json`
  (git commit, torch version) and `result.json` (test metrics with 95% bootstrap intervals).
- Report the full command line, the run directory's `.hydra/config.yaml` and `env.json`, the
  dataset version and how the manifest was built (`scripts/prepare_data.py ...`), and the
  hardware.
- Run at least three seeds (`seed=1,2,3 --multirun`) and report mean ± std plus the per-seed
  numbers. Report accuracy, balanced accuracy and macro-F1, not accuracy alone.
- Report test-split numbers only for the checkpoint chosen on validation; never tune on test.
- Compare against published numbers only under the same protocol (class set, split, face
  alignment), and say where the protocol differs.
- Results from `src/prosopo/experimental/` (for example deception) are research-only; read
  that package's README for the caveats that must go with any reported number.
