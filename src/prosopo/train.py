"""Training entry point.

uv run prosopo-train                                   # FER+ with CLIP ViT-B/16
uv run prosopo-train +experiment=affectnet8_clip       # headline AffectNet run
uv run prosopo-train data=rafdb model=dinov2_vit_b14 seed=1,2,3 --multirun
"""

from __future__ import annotations

import json
import logging
import subprocess
from pathlib import Path
from typing import Any

import hydra
import lightning as L
import torch
from hydra.core.hydra_config import HydraConfig
from lightning.pytorch.callbacks import (
    Callback,
    EarlyStopping,
    LearningRateMonitor,
    ModelCheckpoint,
)
from lightning.pytorch.loggers import CSVLogger, Logger
from omegaconf import DictConfig, OmegaConf

from prosopo.callbacks import EMAWithWarmup
from prosopo.data.datamodule import FERDataModule
from prosopo.evaluate import evaluate_checkpoint
from prosopo.lit_module import ExpressionModule

log = logging.getLogger(__name__)


def build_module(cfg: DictConfig, class_weights: list[float] | None = None) -> ExpressionModule:
    m = cfg.model
    return ExpressionModule(
        backbone=m.backbone,
        num_classes=cfg.data.num_classes,
        pretrained=m.pretrained,
        img_size=m.img_size,
        drop_rate=m.drop_rate,
        drop_path_rate=m.drop_path_rate,
        lr=m.lr,
        backbone_lr_mult=m.backbone_lr_mult,
        layer_decay=OmegaConf.select(m, "layer_decay", default=None),
        weight_decay=m.weight_decay,
        warmup_epochs=m.warmup_epochs,
        label_smoothing=m.label_smoothing,
        va_weight=m.va_weight,
        class_weights=class_weights,
        tta_flip=m.tta_flip,
    )


def build_datamodule(cfg: DictConfig, module: ExpressionModule) -> FERDataModule:
    d = cfg.data
    dc = module.model.data_config
    return FERDataModule(
        manifest=d.manifest,
        num_classes=d.num_classes,
        image_size=cfg.model.img_size,
        batch_size=d.batch_size,
        num_workers=d.num_workers,
        balanced_sampling=d.balanced_sampling,
        randaugment=d.randaugment,
        randaugment_magnitude=OmegaConf.select(d, "randaugment_magnitude", default=7),
        samples_per_epoch=OmegaConf.select(d, "samples_per_epoch", default=None),
        random_erasing=d.random_erasing,
        mean=dc["mean"],
        std=dc["std"],
        extra_train_manifests=list(d.extra_train_manifests),
    )


def _git_commit() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return None


def run(cfg: DictConfig, out_dir: Path) -> dict:
    L.seed_everything(cfg.seed, workers=True)
    torch.set_float32_matmul_precision("high")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.yaml").write_text(OmegaConf.to_yaml(cfg, resolve=True))
    (out_dir / "env.json").write_text(
        json.dumps(
            {"git_commit": _git_commit(), "torch": torch.__version__, "seed": int(cfg.seed)},
            indent=2,
        )
    )

    class_weights = None
    if cfg.data.class_weighting:
        probe = build_module(cfg)
        dm = build_datamodule(cfg, probe)
        dm.setup("fit")
        counts = dm.class_counts().float().clamp(min=1)
        w = (counts.sum() / counts).sqrt()
        class_weights = (w / w.mean()).tolist()
        del probe

    module = build_module(cfg, class_weights)
    dm = build_datamodule(cfg, module)

    ckpt = ModelCheckpoint(
        dirpath=out_dir / "checkpoints",
        filename="best",
        monitor=cfg.monitor,
        mode="max",
        save_last=True,
    )
    callbacks: list[Callback] = [ckpt, LearningRateMonitor("step")]
    # Off by default so the cosine schedule runs to the end (stopping early would leave the LR
    # high and the run would not match its schedule); set a patience to enable it.
    patience = OmegaConf.select(cfg, "early_stopping_patience", default=None)
    if patience is not None:
        callbacks.append(EarlyStopping(cfg.monitor, mode="max", patience=int(patience)))
    ema_decay = OmegaConf.select(cfg, "model.ema_decay", default=None)
    if ema_decay:
        # Validation, checkpoint selection and the saved weights all use the EMA weights.
        callbacks.append(EMAWithWarmup(decay=float(ema_decay)))

    hparams = _to_dict(cfg)
    logger: Logger
    if cfg.logger == "wandb":
        from lightning.pytorch.loggers import WandbLogger

        logger = WandbLogger(project=cfg.wandb_project, save_dir=str(out_dir))
        logger.log_hyperparams(hparams)
    else:
        logger = CSVLogger(str(out_dir), name="logs")

    trainer = L.Trainer(
        default_root_dir=str(out_dir),
        callbacks=callbacks,
        logger=logger,
        **_to_dict(cfg.trainer),
    )
    trainer.fit(module, datamodule=dm)

    score = ckpt.best_model_score
    result: dict[str, Any] = {
        "seed": int(cfg.seed),
        "best_checkpoint": ckpt.best_model_path,
        "best_val": float(score) if score is not None else None,
        "monitor": cfg.monitor,
        "ema_decay": float(ema_decay) if ema_decay else None,
    }
    if score is None:
        log.warning(
            "No best checkpoint score (monitor %s was never logged, or no validation ran)",
            cfg.monitor,
        )
    if cfg.run_test and ckpt.best_model_path:
        report = evaluate_checkpoint(
            ckpt.best_model_path,
            cfg.data.manifest,
            split="test",
            out_dir=out_dir / "eval_test",
            batch_size=cfg.data.batch_size,
            num_workers=cfg.data.num_workers,
        )
        result["test"] = {
            **{k: report[k] for k in ("acc", "balanced_acc", "macro_f1", "ci95")},
            "tta_flip": report["tta_flip"],
            # Single forward pass, no flip: shows how much of the score comes from TTA.
            "no_tta": report["no_tta"],
        }
    (out_dir / "result.json").write_text(json.dumps(result, indent=2))
    log.info("Result: %s", json.dumps(result, indent=2))
    return result


def _to_dict(cfg: DictConfig) -> dict[str, Any]:
    out = OmegaConf.to_container(cfg, resolve=True)
    assert isinstance(out, dict)
    return {str(k): v for k, v in out.items()}


@hydra.main(version_base="1.3", config_path="configs", config_name="config")
def main(cfg: DictConfig) -> float | None:
    # Returned for Hydra sweepers (e.g. Optuna); None if no validation score was recorded.
    result = run(cfg, Path(HydraConfig.get().runtime.output_dir))
    return result["best_val"]


if __name__ == "__main__":
    main()
