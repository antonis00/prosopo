"""QA: Hydra composition of every data / model / experiment config.

Pretrained backbones are never downloaded here (huggingface.co is unreachable in CI); models that
need pretrained weights are composed and checked against timm's registry, and built with
``pretrained=False`` only to verify architecture/kwargs compatibility.
"""

from __future__ import annotations

import inspect
from importlib import resources

import pytest
import timm
from hydra import compose, initialize_config_module
from omegaconf import OmegaConf

from prosopo.labels import NUM_EXPRESSIONS
from prosopo.lit_module import ExpressionModule
from prosopo.metrics import classification_metrics


def _options(group: str) -> list[str]:
    root = resources.files("prosopo.configs") / group
    return sorted(p.name.removesuffix(".yaml") for p in root.iterdir() if p.name.endswith(".yaml"))


DATA = _options("data")
MODELS = _options("model")
EXPERIMENTS = _options("experiment")
TRAINERS = _options("trainer")

DATA_KEYS = {
    "name",
    "manifest",
    "num_classes",
    "monitor",
    "batch_size",
    "num_workers",
    "balanced_sampling",
    "class_weighting",
    "randaugment",
    "randaugment_magnitude",
    "samples_per_epoch",
    "random_erasing",
    "extra_train_manifests",
}
MODEL_KEYS = {
    "name",
    "backbone",
    "pretrained",
    "img_size",
    "drop_rate",
    "drop_path_rate",
    "lr",
    "backbone_lr_mult",
    "layer_decay",
    "ema_decay",
    "weight_decay",
    "warmup_epochs",
    "label_smoothing",
    "va_weight",
    "tta_flip",
}
TOP_KEYS = {"seed", "monitor", "early_stopping_patience", "logger", "run_test", "data", "model"}


def _compose(overrides: list[str]):
    with initialize_config_module("prosopo.configs", version_base="1.3"):
        return compose("config", overrides=overrides)


def _check_resolves(cfg) -> dict:
    # Raises on any interpolation that cannot be resolved or any ??? value.
    return OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)


def test_config_groups_discovered():
    assert {"affectnet7", "affectnet8", "ferplus", "rafdb"} <= set(DATA)
    assert {"tiny", "clip_vit_b16", "convnext_base", "dinov2_vit_b14"} <= set(MODELS)
    assert {"affectnet8_clip", "rafdb_clip"} <= set(EXPERIMENTS)
    assert {"default", "smoke"} <= set(TRAINERS)


def test_default_config_composes():
    cfg = _compose([])
    c = _check_resolves(cfg)
    assert set(c) >= TOP_KEYS
    assert c["data"]["name"] == "ferplus"
    assert c["model"]["name"] == "clip_vit_b16"


@pytest.mark.parametrize("data", DATA)
@pytest.mark.parametrize("model", MODELS)
def test_every_data_model_pair_composes(data, model):
    cfg = _compose([f"data={data}", f"model={model}"])
    c = _check_resolves(cfg)
    assert set(c["data"]) >= DATA_KEYS, DATA_KEYS - set(c["data"])
    assert set(c["model"]) >= MODEL_KEYS, MODEL_KEYS - set(c["model"])
    assert c["data"]["name"] == data
    assert c["model"]["name"] == model
    assert c["data"]["num_classes"] in (7, NUM_EXPRESSIONS)
    # The monitored key must be one the LightningModule actually logs.
    logged = set(classification_metrics(c["data"]["num_classes"]).clone(prefix="val/").keys())
    assert c["monitor"] in logged


@pytest.mark.parametrize("data", DATA)
def test_data_config_name_matches_file_and_manifest(data):
    c = _check_resolves(_compose([f"data={data}"]))["data"]
    assert c["name"] == data
    assert f"/{data}/" in c["manifest"]


@pytest.mark.parametrize("trainer", TRAINERS)
def test_trainer_configs_are_valid_lightning_kwargs(trainer):
    import lightning as L

    c = _check_resolves(_compose([f"trainer={trainer}"]))["trainer"]
    params = set(inspect.signature(L.Trainer.__init__).parameters)
    assert set(c) <= params, set(c) - params


@pytest.mark.parametrize("model", MODELS)
def test_model_config_keys_cover_build_module(model):
    """Every ExpressionModule hyperparameter that train.build_module reads must exist."""
    c = _check_resolves(_compose([f"model={model}"]))["model"]
    sig = set(inspect.signature(ExpressionModule.__init__).parameters) - {
        "self",
        "num_classes",
        "class_weights",
    }
    assert sig <= set(c), sig - set(c)


@pytest.mark.parametrize("model", MODELS)
def test_model_backbone_exists_in_timm(model):
    c = _check_resolves(_compose([f"model={model}"]))["model"]
    arch = c["backbone"].partition(".")[0]
    assert timm.is_model(arch), c["backbone"]
    if c["pretrained"]:
        # Pretrained tag must be one timm knows about (checked without network access).
        assert c["backbone"] in timm.list_pretrained(arch + "*"), c["backbone"]


@pytest.mark.parametrize("model", [m for m in MODELS if m != "tiny"])
def test_large_model_builds_without_pretrained_weights(model):
    """Instantiate with pretrained=False to check kwargs (img_size, drop_path) are compatible."""
    import torch

    from prosopo.models.classifier import ExpressionNet

    c = _check_resolves(_compose([f"model={model}"]))["model"]
    net = ExpressionNet(
        c["backbone"], 7, False, c["drop_rate"], c["drop_path_rate"], c["img_size"]
    ).eval()
    with torch.no_grad():
        out = net(torch.zeros(1, 3, c["img_size"], c["img_size"]))
    assert out.logits.shape == (1, 7)
    assert out.va.shape == (1, 2)
    dc = net.data_config
    assert len(dc["mean"]) == 3 and len(dc["std"]) == 3


def test_tiny_model_is_not_pretrained():
    assert _compose(["model=tiny"]).model.pretrained is False


@pytest.mark.parametrize("experiment", EXPERIMENTS)
def test_every_experiment_composes(experiment):
    cfg = _compose([f"+experiment={experiment}"])
    c = _check_resolves(cfg)
    assert set(c["data"]) >= DATA_KEYS
    assert set(c["model"]) >= MODEL_KEYS
    assert c["monitor"] == f"val/{c['data']['monitor']}"


def test_experiment_overrides_applied():
    a = _compose(["+experiment=affectnet8_clip"])
    assert a.data.name == "affectnet8"
    assert a.data.num_classes == 8
    assert a.data.batch_size == 128
    assert a.trainer.max_epochs == 20
    assert a.model.name == "clip_vit_b16"
    assert a.monitor == "val/balanced_acc"
    r = _compose(["+experiment=rafdb_clip"])
    assert r.data.name == "rafdb"
    assert r.data.num_classes == 7
    assert r.trainer.max_epochs == 30


def test_experiment_then_cli_override_wins():
    cfg = _compose(["+experiment=affectnet8_clip", "model=tiny", "data.batch_size=4"])
    assert cfg.model.name == "tiny"
    assert cfg.data.batch_size == 4


def test_affectnet7_and_rafdb_drop_contempt():
    assert _compose(["data=affectnet7"]).data.num_classes == 7
    assert _compose(["data=rafdb"]).data.num_classes == 7
    assert _compose(["data=affectnet8"]).data.num_classes == 8
    assert _compose(["data=ferplus"]).data.num_classes == 8


def test_schedule_and_regularisation_defaults():
    c = _compose([])
    assert c.early_stopping_patience is None  # cosine schedule runs to the end
    assert c.model.backbone == "vit_base_patch16_clip_quickgelu_224.openai"
    assert c.model.layer_decay == 0.7
    assert c.model.ema_decay == 0.9998
    assert c.data.randaugment_magnitude == 7
    assert _compose(["data=affectnet8"]).data.samples_per_epoch == 50000
    assert _compose(["data=affectnet7"]).data.samples_per_epoch == 50000


def test_ema_off_for_smoke_and_tiny():
    assert _compose(["model=tiny"]).model.ema_decay is None
    assert _compose(["trainer=smoke"]).model.ema_decay is None  # even with a real model
    assert _compose(["trainer=smoke", "model.ema_decay=0.99"]).model.ema_decay == 0.99


def test_clip_config_uses_quickgelu():
    import timm

    c = _compose(["model=clip_vit_b16"]).model
    net = timm.create_model(c.backbone.partition(".")[0], pretrained=False)
    assert type(net.blocks[0].mlp.act).__name__ == "QuickGELU"
