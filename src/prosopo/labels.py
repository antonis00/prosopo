"""Canonical label space shared by every dataset, model and output.

All datasets are remapped to the 8 AffectNet basic expressions in a fixed order.
Datasets without ``contempt`` (RAF-DB basic, 7-class AffectNet protocol) simply never
emit index 7; evaluation restricts the label set to the classes a dataset contains.
"""

from __future__ import annotations

from enum import StrEnum

import torch

EXPRESSIONS: tuple[str, ...] = (
    "neutral",
    "happy",
    "sad",
    "surprise",
    "fear",
    "disgust",
    "anger",
    "contempt",
)
NUM_EXPRESSIONS = len(EXPRESSIONS)
EXPR_TO_IDX = {name: i for i, name in enumerate(EXPRESSIONS)}


class Sentiment(StrEnum):
    NEGATIVE = "negative"
    NEUTRAL = "neutral"
    POSITIVE = "positive"


SENTIMENTS: tuple[Sentiment, ...] = (Sentiment.NEGATIVE, Sentiment.NEUTRAL, Sentiment.POSITIVE)

# Expression -> sentiment polarity. Surprise is valence-ambiguous (pleasant or unpleasant
# surprise), so it is treated as neutral; when the model predicts valence we use that instead.
EXPRESSION_SENTIMENT: dict[str, Sentiment] = {
    "neutral": Sentiment.NEUTRAL,
    "happy": Sentiment.POSITIVE,
    "sad": Sentiment.NEGATIVE,
    "surprise": Sentiment.NEUTRAL,
    "fear": Sentiment.NEGATIVE,
    "disgust": Sentiment.NEGATIVE,
    "anger": Sentiment.NEGATIVE,
    "contempt": Sentiment.NEGATIVE,
}


def sentiment_matrix() -> torch.Tensor:
    """(NUM_EXPRESSIONS, 3) matrix mapping expression probabilities to sentiment probabilities."""
    m = torch.zeros(NUM_EXPRESSIONS, len(SENTIMENTS))
    for i, name in enumerate(EXPRESSIONS):
        m[i, SENTIMENTS.index(EXPRESSION_SENTIMENT[name])] = 1.0
    return m


def expression_probs_to_sentiment(probs: torch.Tensor) -> torch.Tensor:
    """Collapse (..., C) expression probabilities into (..., 3) [neg, neu, pos] probabilities.

    ``C`` may be 7 (no contempt) or 8; classes follow the canonical order.
    """
    return probs @ sentiment_matrix()[: probs.shape[-1]].to(probs)


def sentiment_score(probs: torch.Tensor) -> torch.Tensor:
    """Scalar polarity in [-1, 1]: P(positive) - P(negative)."""
    s = expression_probs_to_sentiment(probs)
    return s[..., 2] - s[..., 0]


# --- Per-dataset label maps (dataset-native id -> canonical expression name) -------------

# FER2013 / FER+ column order in fer2013new.csv
FERPLUS_COLUMNS: tuple[str, ...] = (
    "neutral",
    "happiness",
    "surprise",
    "sadness",
    "anger",
    "disgust",
    "fear",
    "contempt",
    "unknown",
    "NF",
)
FERPLUS_TO_CANON = {
    "neutral": "neutral",
    "happiness": "happy",
    "surprise": "surprise",
    "sadness": "sad",
    "anger": "anger",
    "disgust": "disgust",
    "fear": "fear",
    "contempt": "contempt",
}

# RAF-DB basic: 1 Surprise, 2 Fear, 3 Disgust, 4 Happiness, 5 Sadness, 6 Anger, 7 Neutral
RAFDB_TO_CANON = {
    1: "surprise",
    2: "fear",
    3: "disgust",
    4: "happy",
    5: "sad",
    6: "anger",
    7: "neutral",
}

# AffectNet: 0 Neutral, 1 Happy, 2 Sad, 3 Surprise, 4 Fear, 5 Disgust, 6 Anger, 7 Contempt
# (8 None, 9 Uncertain, 10 No-Face are dropped). This matches the canonical order.
AFFECTNET_TO_CANON = {i: name for i, name in enumerate(EXPRESSIONS)}
