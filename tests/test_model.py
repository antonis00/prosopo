import torch

from prosopo.models.classifier import ExpressionNet
from prosopo.models.losses import ccc, expression_loss, va_loss


def test_model_forward_shapes():
    m = ExpressionNet("resnet10t", num_classes=7, pretrained=False)
    out = m(torch.randn(2, 3, 64, 64))
    assert out.logits.shape == (2, 7)
    assert out.va.shape == (2, 2)
    assert out.va.abs().max() <= 1


def test_param_groups_cover_all_params():
    m = ExpressionNet("resnet10t", pretrained=False)
    groups = m.param_groups(1e-3, 0.1, 0.05)
    n = sum(p.numel() for g in groups for p in g["params"])
    assert n == sum(p.numel() for p in m.parameters())
    assert {g["lr"] for g in groups} == {1e-3, 1e-4}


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
