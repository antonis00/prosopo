"""Evaluate a checkpoint on a manifest split and write metrics.json + confusion_matrix.png.

    uv run prosopo-eval --ckpt outputs/.../checkpoints/best.ckpt \
        --manifest data/processed/rafdb/manifest.csv --split test --out reports/rafdb
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from prosopo.data.dataset import ManifestDataset
from prosopo.data.transforms import build_transforms
from prosopo.lit_module import ExpressionModule
from prosopo.metrics import full_report, point_metrics, save_report

log = logging.getLogger(__name__)


def load_module(ckpt: str | Path, device: str | torch.device = "cpu") -> ExpressionModule:
    # Weights come from the checkpoint, so skip downloading pretrained backbone weights.
    module = ExpressionModule.load_from_checkpoint(str(ckpt), map_location=device, pretrained=False)
    return module.eval().to(device)


@torch.no_grad()
def predict_dataset(
    module: ExpressionModule,
    ds: ManifestDataset,
    batch_size: int = 128,
    num_workers: int = 4,
    tta_flip: bool | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """(probs, va_pred, labels, va_true). ``tta_flip=None`` uses the module's setting."""
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    probs, vas, labels, va_true = [], [], [], []
    for batch in loader:
        p, va = module.predict_probs(batch["image"].to(module.device), tta_flip=tta_flip)
        probs.append(p.float().cpu())
        vas.append(va.float().cpu())
        labels.append(batch["label"])
        va_true.append(batch["va"])
    return torch.cat(probs), torch.cat(vas), torch.cat(labels), torch.cat(va_true)


def evaluate_checkpoint(
    ckpt: str | Path,
    manifest: str | Path,
    split: str = "test",
    out_dir: str | Path | None = None,
    batch_size: int = 128,
    num_workers: int = 4,
    device: str | None = None,
) -> dict:
    """Full report (see :func:`prosopo.metrics.full_report`) with the checkpoint's test-time
    augmentation setting, plus ``no_tta``: point metrics of a single pass without the flip, so
    the gain from TTA is visible (identical to the main metrics if TTA is off)."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    module = load_module(ckpt, device)
    dc = module.model.data_config
    tf = build_transforms(False, module.img_size, dc["mean"], dc["std"])
    ds = ManifestDataset(manifest, split, tf, module.num_classes)
    tta = bool(module.hp("tta_flip"))
    probs, va, labels, va_true = predict_dataset(module, ds, batch_size, num_workers, tta)
    report = full_report(probs, labels, va, va_true)
    if tta:
        probs_1, *_ = predict_dataset(module, ds, batch_size, num_workers, tta_flip=False)
        no_tta = point_metrics(probs_1, labels)
    else:
        no_tta = point_metrics(probs, labels)
    report.update(
        {
            "tta_flip": tta,
            "no_tta": no_tta,
            "checkpoint": str(ckpt),
            "manifest": str(manifest),
            "split": split,
        }
    )
    if out_dir is not None:
        save_report(report, Path(out_dir), title=f"{Path(manifest).parent.name} / {split}")
    return report


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--out", default=None)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    report = evaluate_checkpoint(
        args.ckpt,
        args.manifest,
        args.split,
        args.out,
        args.batch_size,
        args.num_workers,
        args.device,
    )
    keys = ["n", "acc", "balanced_acc", "macro_f1", "ece", "sentiment_acc", "ci95"]
    keys += ["tta_flip", "no_tta"]
    print(json.dumps({k: report[k] for k in keys if k in report}, indent=2))


if __name__ == "__main__":
    main()
