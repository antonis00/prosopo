import numpy as np
import pandas as pd
import torch

from prosopo.data.datamodule import FERDataModule
from prosopo.data.dataset import ManifestDataset
from prosopo.data.face import Face, align_face, square_crop
from prosopo.data.transforms import build_transforms


def test_dataset_item(synthetic_manifest):
    ds = ManifestDataset(synthetic_manifest, "train", build_transforms(True, 64))
    item = ds[0]
    assert item["image"].shape == (3, 64, 64)
    assert item["soft"].shape == (8,)
    assert torch.isclose(item["soft"].sum(), torch.tensor(1.0))
    assert item["va"].shape == (2,)


def test_dataset_num_classes_filter_and_invalid_va(tmp_path, synthetic_manifest):
    df = pd.read_csv(synthetic_manifest)
    df.loc[0, "valence"] = -2.0  # AffectNet "not annotated"
    df = df.drop(columns=[c for c in df.columns if c.startswith("soft_")])
    path = synthetic_manifest.parent / "m2.csv"
    df.to_csv(path, index=False)
    ds = ManifestDataset(path, "train", num_classes=7)
    assert int(ds.labels.max()) <= 6
    assert torch.isnan(ds.va[0, 0])
    assert (ds.soft == -1).all()


def test_balanced_sampler(synthetic_manifest):
    dm = FERDataModule(
        str(synthetic_manifest), image_size=32, batch_size=8, num_workers=0, balanced_sampling=True
    )
    dm.setup("fit")
    batch = next(iter(dm.train_dataloader()))
    assert batch["image"].shape == (8, 3, 32, 32)


def test_square_crop_pads_out_of_bounds():
    img = np.zeros((50, 50, 3), np.uint8)
    out = square_crop(img, (40, 40, 30, 30), 64, 0.25)
    assert out.shape == (64, 64, 3)


def test_align_with_landmarks():
    img = np.random.default_rng(0).integers(0, 255, (200, 200, 3), dtype=np.uint8)
    lm = np.array([[80, 90], [120, 90], [100, 110], [85, 130], [115, 130]], np.float32)
    out = align_face(img, Face((60, 60, 80, 90), 0.9, lm), size=112)
    assert out.shape == (112, 112, 3)
