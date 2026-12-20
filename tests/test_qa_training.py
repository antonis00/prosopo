"""QA: reproducibility, checkpoint round-trip and the 7-class path (model=tiny, trainer=smoke)."""

from __future__ import annotations

import json

import lightning as L
import numpy as np
import pandas as pd
import pytest
import torch

from prosopo.data.dataset import ManifestDataset
from prosopo.data.transforms import build_transforms
from prosopo.evaluate import evaluate_checkpoint, load_module, predict_dataset
from prosopo.inference import Predictor
from prosopo.labels import EXPRESSIONS
from prosopo.train import build_datamodule, build_module, run
from tests.conftest import compose_cfg


def _train_losses(out) -> np.ndarray:
    df = pd.read_csv(out / "logs" / "version_0" / "metrics.csv")
    return df["train/loss_step"].dropna().to_numpy()


# --- reproducibility ----------------------------------------------------------------------


@pytest.fixture(scope="module")
def seeded_runs(synthetic_manifest, tmp_path_factory):
    outs = {}
    for name, seed in (("a", 123), ("b", 123), ("c", 7)):
        out = tmp_path_factory.mktemp(f"repro_{name}")
        cfg = compose_cfg(synthetic_manifest, [f"seed={seed}", "run_test=false"])
        outs[name] = (out, run(cfg, out))
    return outs


def test_same_seed_same_losses_and_metrics(seeded_runs):
    (oa, ra), (ob, rb) = seeded_runs["a"], seeded_runs["b"]
    la, lb = _train_losses(oa), _train_losses(ob)
    assert len(la) == 4  # limit_train_batches
    np.testing.assert_array_equal(la, lb)
    assert ra["best_val"] == rb["best_val"]
    va = pd.read_csv(oa / "logs" / "version_0" / "metrics.csv")
    vb = pd.read_csv(ob / "logs" / "version_0" / "metrics.csv")
    pd.testing.assert_frame_equal(
        va.drop(columns=[c for c in va if c.startswith("lr")]),
        vb.drop(columns=[c for c in vb if c.startswith("lr")]),
    )


def test_same_seed_identical_weights(seeded_runs):
    sa = torch.load(seeded_runs["a"][0] / "checkpoints" / "last.ckpt", weights_only=False)
    sb = torch.load(seeded_runs["b"][0] / "checkpoints" / "last.ckpt", weights_only=False)
    assert sa["state_dict"].keys() == sb["state_dict"].keys()
    for k in sa["state_dict"]:
        assert torch.equal(sa["state_dict"][k], sb["state_dict"][k]), k


def test_different_seed_differs(seeded_runs):
    assert not np.array_equal(
        _train_losses(seeded_runs["a"][0]), _train_losses(seeded_runs["c"][0])
    )


def test_run_writes_resolved_config_and_env(seeded_runs):
    out, result = seeded_runs["a"]
    cfg = (out / "config.yaml").read_text()
    assert "${" not in cfg  # fully resolved
    assert "monitor: val/acc" in cfg
    env = json.loads((out / "env.json").read_text())
    assert env["torch"] == torch.__version__
    assert "test" not in result  # run_test=false honoured
    assert not (out / "eval_test").exists()
    assert (out / "checkpoints" / "last.ckpt").exists()


# --- checkpoint round-trip ----------------------------------------------------------------


def test_checkpoint_roundtrip_identical_predictions(synthetic_manifest, tmp_path):
    cfg = compose_cfg(synthetic_manifest)
    L.seed_everything(0)
    module = build_module(cfg)
    dm = build_datamodule(cfg, module)
    trainer = L.Trainer(
        default_root_dir=str(tmp_path),
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        **{k: v for k, v in cfg.trainer.items()},
    )
    trainer.fit(module, datamodule=dm)
    ckpt = tmp_path / "m.ckpt"
    trainer.save_checkpoint(ckpt)

    module.eval()
    x = torch.randn(5, 3, 64, 64)
    want_p, want_va = module.predict_probs(x)
    loaded = load_module(ckpt, "cpu")
    assert not loaded.training
    got_p, got_va = loaded.predict_probs(x)
    torch.testing.assert_close(got_p, want_p, rtol=0, atol=0)
    torch.testing.assert_close(got_va, want_va, rtol=0, atol=0)
    assert loaded.hparams.num_classes == module.hparams.num_classes
    assert loaded.hparams.tta_flip == module.hparams.tta_flip
    assert loaded.hparams.pretrained is False  # never re-downloads weights on load

    # Same predictions through the dataset path as well.
    ds = ManifestDataset(synthetic_manifest, "test", build_transforms(False, 64, *_norm(module)))
    a = predict_dataset(module, ds, batch_size=7, num_workers=0)
    b = predict_dataset(loaded, ds, batch_size=7, num_workers=0)
    for ta, tb in zip(a, b, strict=True):
        torch.testing.assert_close(ta, tb, rtol=0, atol=0, equal_nan=True)


def _norm(module):
    dc = module.model.data_config
    return dc["mean"], dc["std"]


def test_evaluate_checkpoint_is_deterministic(trained, synthetic_manifest):
    out, _ = trained
    ck = out / "checkpoints" / "best.ckpt"
    r1 = evaluate_checkpoint(
        ck, synthetic_manifest, "test", num_workers=0, device="cpu", batch_size=5
    )
    r2 = evaluate_checkpoint(
        ck, synthetic_manifest, "test", num_workers=0, device="cpu", batch_size=16
    )
    for k in ("acc", "balanced_acc", "macro_f1", "ece", "sentiment_acc"):
        assert r1[k] == pytest.approx(r2[k], abs=1e-6), k
    assert r1["confusion_matrix"] == r2["confusion_matrix"]
    for k in ("acc", "macro_f1"):
        assert r1["ci95"][k] == pytest.approx(r2["ci95"][k], abs=1e-6)


def test_best_ckpt_matches_reported_test_metrics(trained, synthetic_manifest):
    out, result = trained
    saved = json.loads((out / "eval_test" / "metrics.json").read_text())
    assert saved["acc"] == pytest.approx(result["test"]["acc"])
    assert saved["split"] == "test"
    assert sum(map(sum, saved["confusion_matrix"])) == saved["n"] == 16


# --- 7-class path -------------------------------------------------------------------------


@pytest.fixture(scope="module")
def trained7(synthetic_manifest, tmp_path_factory):
    out = tmp_path_factory.mktemp("run7")
    cfg = compose_cfg(
        synthetic_manifest,
        ["data.num_classes=7", "data.class_weighting=true", "data.balanced_sampling=true"],
    )
    return out, run(cfg, out)


def test_seven_class_training_end_to_end(trained7):
    out, result = trained7
    assert set(result["test"]) >= {"acc", "balanced_acc", "macro_f1", "ci95"}
    rep = json.loads((out / "eval_test" / "metrics.json").read_text())
    # Synthetic test split has 16 rows with labels i % 8; the two contempt rows are dropped.
    assert rep["n"] == 14
    assert list(rep["per_class"]) == list(EXPRESSIONS[:7])
    assert np.array(rep["confusion_matrix"]).shape == (7, 7)
    assert (out / "eval_test" / "confusion_matrix.png").exists()


def test_seven_class_checkpoint_hparams(trained7):
    out, _ = trained7
    m = load_module(out / "checkpoints" / "best.ckpt")
    assert m.hparams.num_classes == 7
    assert m.model.expr_head.out_features == 7
    assert len(m.hparams.class_weights) == 7
    assert m.class_weights.shape == (7,)
    p, va = m.predict_probs(torch.randn(3, 3, 64, 64))
    assert p.shape == (3, 7) and va.shape == (3, 2)
    torch.testing.assert_close(p.sum(-1), torch.ones(3))


def test_seven_class_predictor_names(trained7, monkeypatch):
    from prosopo.data.face import Face

    out, _ = trained7
    pred = Predictor(out / "checkpoints" / "best.ckpt", device="cpu", detector_backend="haar")
    monkeypatch.setattr(pred.detector, "detect", lambda img: [Face((10, 10, 40, 40), 0.9)])
    img = np.random.default_rng(0).integers(0, 255, (80, 80, 3), dtype=np.uint8)
    (face,) = pred.predict(img)
    assert list(face.probabilities) == list(EXPRESSIONS[:7])
    assert "contempt" not in face.probabilities
    assert sum(face.probabilities.values()) == pytest.approx(1.0, abs=1e-5)
    assert face.expression == max(face.probabilities, key=face.probabilities.get)
    assert face.confidence == pytest.approx(face.probabilities[face.expression])


def test_predictor_face_outputs_consistent(trained, monkeypatch):
    """Predictor fields agree with each other for a detected face (8-class model)."""
    from prosopo.data.face import Face
    from prosopo.inference import draw
    from prosopo.labels import expression_probs_to_sentiment

    out, _ = trained
    pred = Predictor(out / "checkpoints" / "best.ckpt", device="cpu", detector_backend="haar")
    monkeypatch.setattr(
        pred.detector, "detect", lambda img: [Face((5, 5, 50, 50), 0.9), Face((60, 5, 30, 30), 0.8)]
    )
    img = np.random.default_rng(1).integers(0, 255, (100, 120, 3), dtype=np.uint8)
    faces = pred.predict(img)
    assert len(faces) == 2
    for f in faces:
        probs = torch.tensor(list(f.probabilities.values()))
        s = expression_probs_to_sentiment(probs)
        assert f.sentiment == ("negative", "neutral", "positive")[int(s.argmax())]
        assert f.sentiment_score == pytest.approx(float(s[2] - s[0]), abs=1e-6)
        assert -1 <= f.valence <= 1 and -1 <= f.arousal <= 1
        json.dumps(f.to_dict())  # serialisable for the API
    assert draw(img, faces).shape == img.shape
    pred.max_faces = 1
    assert len(pred.predict(img)) == 1
