import pytest
import torch

from prosopo.models.classifier import ExpressionNet
from prosopo.models.losses import ccc, expression_loss, va_loss


def test_model_forward_shapes():
    m = ExpressionNet("resnet10t", num_classes=7, pretrained=False)
    out = m(torch.randn(2, 3, 64, 64))
    assert out.logits.shape == (2, 7)
    assert out.va.shape == (2, 2)
    assert out.va.abs().max() <= 1


def _check_cover(m, groups):
    ids = [id(p) for g in groups for p in g["params"]]
    assert len(ids) == len(set(ids))  # no parameter in two groups
    assert set(ids) == {id(p) for p in m.parameters()}


def test_param_groups_cover_all_params():
    m = ExpressionNet("resnet10t", pretrained=False)
    groups = m.param_groups(1e-3, 0.1, 0.05)
    _check_cover(m, groups)
    assert {g["lr"] for g in groups} == {1e-3, 1e-4}
    # no weight decay on 1-D params (norms, biases)
    for g in groups:
        if g["weight_decay"] > 0:
            assert all(p.ndim > 1 for p in g["params"])


def test_param_groups_layer_decay_vit():
    m = ExpressionNet("vit_tiny_patch16_224", num_classes=7, pretrained=False, img_size=32)
    groups = m.param_groups(1e-3, 0.1, 0.05, layer_decay=0.5)
    _check_cover(m, groups)
    by_param = {id(p): g for g in groups for p in g["params"]}
    named = dict(m.named_parameters())
    # heads at full lr
    for n in ("expr_head.weight", "va_head.0.weight", "norm.weight"):
        assert by_param[id(named[n])]["lr"] == 1e-3
    depth = len(m.backbone.blocks)
    last = by_param[id(named[f"backbone.blocks.{depth - 1}.mlp.fc1.weight"])]["lr"]
    first = by_param[id(named["backbone.blocks.0.mlp.fc1.weight"])]["lr"]
    embed = by_param[id(named["backbone.patch_embed.proj.weight"])]["lr"]
    assert last == pytest.approx(1e-3 * 0.5)
    assert first == pytest.approx(1e-3 * 0.5**depth)
    assert embed == pytest.approx(1e-3 * 0.5 ** (depth + 1))
    assert "lr_scale" not in groups[-1]
    # no weight decay on pos_embed, cls_token, norms and biases
    for n in ("backbone.pos_embed", "backbone.cls_token", "backbone.blocks.0.norm1.weight"):
        assert by_param[id(named[n])]["weight_decay"] == 0.0
    assert by_param[id(named["backbone.blocks.0.attn.qkv.weight"])]["weight_decay"] == 0.05


def test_layer_decay_none_is_flat_backbone_multiplier():
    m = ExpressionNet("vit_tiny_patch16_224", pretrained=False, img_size=32)
    a = m.param_groups(1e-3, 0.1, 0.05, layer_decay=None)
    assert {g["lr"] for g in a} == {1e-3, 1e-4}


def test_data_config_reports_img_size():
    m = ExpressionNet("vit_tiny_patch16_224", pretrained=False, img_size=96)
    assert m.data_config["input_size"] == (3, 96, 96)
    assert ExpressionNet("resnet10t", pretrained=False, img_size=64).data_config["input_size"] == (
        3,
        64,
        64,
    )


def test_va_loss_is_float32_under_bf16_autocast():
    x = torch.randn(16, 2)
    t = torch.rand(16, 2) * 2 - 1
    with torch.autocast("cpu", dtype=torch.bfloat16):
        pred = torch.nn.Linear(2, 2)(x)
        assert pred.dtype == torch.bfloat16
        loss = va_loss(pred, t)
        c = ccc(pred, t)
    assert loss.dtype == torch.float32 and c.dtype == torch.float32
    ref = va_loss(pred.float(), t)
    assert torch.allclose(loss, ref)


def test_expression_loss_uses_soft_targets():
    logits = torch.tensor([[2.0, 0.0], [2.0, 0.0]])
    labels = torch.tensor([0, 0])
    soft = torch.tensor([[-1.0, -1.0], [0.0, 1.0]])
    mixed = expression_loss(logits, labels, soft, label_smoothing=0.0)
    hard = expression_loss(logits, labels, None, label_smoothing=0.0)
    assert mixed > hard


def test_ccc_and_va_loss():
    x = torch.randn(32, 2)
    assert torch.allclose(ccc(x, x), torch.ones(2), atol=1e-5)
    target = x.clone()
    target[:5] = float("nan")
    assert va_loss(x, target).item() < 1e-4
    assert va_loss(x, torch.full_like(x, float("nan"))).item() == 0.0
