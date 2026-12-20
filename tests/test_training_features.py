"""EMA weights, schedule options, result.json contents, sampler length, augmentation and
per-face temporal smoothing."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from prosopo.callbacks import EMAWithWarmup, ema_decay_at
from prosopo.evaluate import load_module
from prosopo.inference import FacePrediction, TemporalSmoother, box_iou
from prosopo.labels import EXPRESSIONS
from prosopo.train import build_datamodule, build_module, run
from tests.conftest import compose_cfg

# --- EMA ----------------------------------------------------------------------------------


def test_ema_decay_warmup():
    assert ema_decay_at(0.9998, 0) == pytest.approx(0.1)
    assert ema_decay_at(0.9998, 90) == pytest.approx(0.91)
    assert ema_decay_at(0.9998, 10**7) == 0.9998
    assert ema_decay_at(0.9998, 0, warmup=False) == 0.9998
    with pytest.raises(ValueError):
        EMAWithWarmup(decay=1.0)


@pytest.fixture(scope="module")
def ema_run(synthetic_manifest, tmp_path_factory):
    out = tmp_path_factory.mktemp("ema")
    cfg = compose_cfg(
        synthetic_manifest,
        ["model.ema_decay=0.5", "trainer.max_epochs=2", "run_test=false"],
    )
    return out, run(cfg, out)


def test_ema_checkpoint_stores_ema_weights(ema_run):
    out, result = ema_run
    assert result["ema_decay"] == 0.5
    ck = torch.load(out / "checkpoints" / "best.ckpt", weights_only=False)
    # Lightning's WeightAveraging: EMA weights under state_dict, raw weights for resuming.
    assert "current_model_state" in ck and "averaging_state" in ck
    ema, raw = ck["state_dict"], ck["current_model_state"]
    assert ema.keys() == raw.keys()
    w = "model.expr_head.weight"
    assert not torch.equal(ema[w], raw[w])
    # load_module (evaluation, inference) gets the EMA weights
    m = load_module(out / "checkpoints" / "best.ckpt")
    assert torch.equal(m.model.expr_head.weight, ema[w])


def test_best_val_is_computed_with_ema_weights(ema_run, synthetic_manifest):
    from prosopo.evaluate import evaluate_checkpoint

    out, result = ema_run
    rep = evaluate_checkpoint(
        out / "checkpoints" / "best.ckpt", synthetic_manifest, "val", num_workers=0, device="cpu"
    )
    # trainer=smoke limits validation to 2 batches of 8 = the whole 16-row val split
    assert rep["n"] == 16
    assert result["best_val"] == pytest.approx(rep["acc"], abs=1e-6)


# --- schedule, result.json ----------------------------------------------------------------


def test_result_json_records_seed_and_no_tta(trained):
    out, _ = trained
    saved = json.loads((out / "result.json").read_text())
    assert saved["seed"] == 42
    assert saved["test"]["tta_flip"] is True
    assert set(saved["test"]["no_tta"]) >= {"acc", "balanced_acc", "macro_f1"}
    assert json.loads((out / "env.json").read_text())["seed"] == 42
    metrics = json.loads((out / "eval_test" / "metrics.json").read_text())
    assert metrics["no_tta"]["acc"] == pytest.approx(saved["test"]["no_tta"]["acc"])


def test_early_stopping_off_by_default_and_optional(synthetic_manifest, tmp_path, monkeypatch):
    import lightning as L
    from lightning.pytorch.callbacks import EarlyStopping

    seen = []
    orig = L.Trainer.__init__

    def spy(self, *a, **k):
        seen.append(k["callbacks"])
        orig(self, *a, **k)

    monkeypatch.setattr(L.Trainer, "__init__", spy)
    run(compose_cfg(synthetic_manifest, ["run_test=false"]), tmp_path / "a")
    run(
        compose_cfg(synthetic_manifest, ["run_test=false", "early_stopping_patience=3"]),
        tmp_path / "b",
    )
    assert not any(isinstance(c, EarlyStopping) for c in seen[0])
    (es,) = [c for c in seen[1] if isinstance(c, EarlyStopping)]
    assert es.patience == 3
    assert not any(isinstance(c, EMAWithWarmup) for c in seen[0])  # tiny + smoke: no EMA


def test_missing_best_score_does_not_crash(synthetic_manifest, tmp_path):
    # No validation at all -> ModelCheckpoint never gets a score.
    cfg = compose_cfg(synthetic_manifest, ["run_test=false", "trainer.limit_val_batches=0"])
    result = run(cfg, tmp_path)
    assert result["best_val"] is None
    assert json.loads((tmp_path / "result.json").read_text())["best_val"] is None


# --- data ---------------------------------------------------------------------------------


def test_samples_per_epoch_sets_balanced_sampler_length(synthetic_manifest):
    cfg = compose_cfg(
        synthetic_manifest, ["data.balanced_sampling=true", "data.samples_per_epoch=40"]
    )
    dm = build_datamodule(cfg, build_module(cfg))
    dm.setup("fit")
    loader = dm.train_dataloader()
    assert loader.sampler.num_samples == 40
    assert len(loader) == 40 // cfg.data.batch_size


def test_randaugment_magnitude_configurable(synthetic_manifest):
    from torchvision.transforms import v2

    cfg = compose_cfg(synthetic_manifest, ["data.randaugment_magnitude=3"])
    dm = build_datamodule(cfg, build_module(cfg))
    (ra,) = [t for t in dm.train_tf.transforms if isinstance(t, v2.RandAugment)]
    assert ra.magnitude == 3


# --- temporal smoothing -------------------------------------------------------------------


NAMES = list(EXPRESSIONS[:3])


def _pred(box, probs, va=(0.0, 0.0)):
    from prosopo.inference import make_prediction

    return make_prediction(box, 0.9, torch.tensor(probs), torch.tensor(va), NAMES)


def test_box_iou():
    assert box_iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert box_iou((0, 0, 10, 10), (20, 20, 5, 5)) == 0.0
    assert box_iou((0, 0, 10, 10), (5, 0, 10, 10)) == pytest.approx(50 / 150)


def test_smoother_tracks_faces_and_recomputes_labels():
    s = TemporalSmoother(NAMES, alpha=0.5)
    a, b = (0, 0, 50, 50), (200, 0, 50, 50)
    out = s([_pred(a, [0.9, 0.05, 0.05]), _pred(b, [0.05, 0.05, 0.9])])
    assert [o.expression for o in out] == ["neutral", "sad"]
    # Order of detections changes (size sort) and face A moves slightly: matched by IoU.
    out = s([_pred(b, [0.05, 0.05, 0.9]), _pred((2, 1, 50, 50), [0.1, 0.8, 0.1])])
    face_a = out[1]
    assert face_a.probabilities["neutral"] == pytest.approx(0.5)
    assert face_a.probabilities["happy"] == pytest.approx(0.425)
    assert face_a.expression == "neutral"  # label follows the smoothed distribution
    assert face_a.confidence == pytest.approx(0.5)
    assert sum(face_a.probabilities.values()) == pytest.approx(1.0)
    assert out[0].expression == "sad"
    # Face A lost for a frame -> its track resets.
    s([_pred(b, [0.05, 0.05, 0.9])])
    (fresh,) = [o for o in s([_pred(a, [0.1, 0.8, 0.1])]) if o.box == a]
    assert fresh.probabilities["happy"] == pytest.approx(0.8)
    assert fresh.expression == "happy"


def test_smoother_alpha_zero_is_identity():
    s = TemporalSmoother(NAMES, alpha=0.0)
    p = _pred((0, 0, 10, 10), [0.2, 0.5, 0.3], (0.1, -0.2))
    s([_pred((0, 0, 10, 10), [1.0, 0.0, 0.0])])
    (out,) = s([p])
    assert isinstance(out, FacePrediction)
    assert out.probabilities == pytest.approx(p.probabilities)
    assert np.isclose(out.valence, 0.1)
