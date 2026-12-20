import torch

from prosopo.labels import (
    EXPR_TO_IDX,
    EXPRESSIONS,
    RAFDB_TO_CANON,
    expression_probs_to_sentiment,
    sentiment_score,
)


def test_canonical_order_has_contempt_last():
    assert EXPRESSIONS[-1] == "contempt"
    assert len(EXPRESSIONS) == 8


def test_sentiment_mapping_one_hot():
    probs = torch.eye(8)
    s = expression_probs_to_sentiment(probs)
    assert torch.allclose(s.sum(-1), torch.ones(8))
    assert s[EXPR_TO_IDX["happy"]].argmax() == 2
    assert s[EXPR_TO_IDX["anger"]].argmax() == 0
    assert s[EXPR_TO_IDX["neutral"]].argmax() == 1


def test_sentiment_seven_classes_and_score_range():
    probs = torch.softmax(torch.randn(5, 7), -1)
    s = expression_probs_to_sentiment(probs)
    assert s.shape == (5, 3)
    assert torch.allclose(s.sum(-1), torch.ones(5), atol=1e-6)
    score = sentiment_score(probs)
    assert ((score >= -1) & (score <= 1)).all()


def test_rafdb_map_covers_seven_basic():
    assert set(RAFDB_TO_CANON.values()) == set(EXPRESSIONS[:7])
