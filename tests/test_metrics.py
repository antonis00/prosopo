import torch

from prosopo.metrics import full_report, save_report


def test_full_report_perfect(tmp_path):
    labels = torch.arange(7).repeat(5)
    probs = torch.nn.functional.one_hot(labels, 7).float()
    va = torch.zeros(35, 2)
    r = full_report(probs, labels, va + torch.randn(35, 2) * 0.01, va + 0.0, n_bootstrap=50)
    assert r["acc"] == 1.0
    assert r["macro_f1"] == 1.0
    assert r["ci95"]["acc"] == [1.0, 1.0]
    assert r["sentiment_acc"] == 1.0
    assert "valence_ccc" in r
    save_report(r, tmp_path)
    assert (tmp_path / "metrics.json").exists()
    assert (tmp_path / "confusion_matrix.png").exists()
