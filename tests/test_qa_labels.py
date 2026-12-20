"""QA: label-map consistency across datasets and the manifest builders that use them."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from prosopo.data.dataset import ManifestDataset
from prosopo.data.manifests import (
    SOFT_COLS,
    prepare_affectnet,
    prepare_ferplus,
    prepare_rafdb,
    stratified_val_split,
)
from prosopo.labels import (
    AFFECTNET_TO_CANON,
    EXPR_TO_IDX,
    EXPRESSION_SENTIMENT,
    EXPRESSIONS,
    FERPLUS_COLUMNS,
    FERPLUS_TO_CANON,
    NUM_EXPRESSIONS,
    RAFDB_TO_CANON,
    SENTIMENTS,
    Sentiment,
    expression_probs_to_sentiment,
    sentiment_matrix,
)


def test_canonical_names_unique_and_indexed():
    assert len(set(EXPRESSIONS)) == NUM_EXPRESSIONS == 8
    assert all(EXPRESSIONS[i] == n for n, i in EXPR_TO_IDX.items())


def test_every_map_targets_canonical_names():
    for m in (FERPLUS_TO_CANON, RAFDB_TO_CANON, AFFECTNET_TO_CANON):
        assert set(m.values()) <= set(EXPRESSIONS)
        assert len(set(m.values())) == len(m), "map must be injective"


def test_ferplus_map_matches_column_order():
    # The first 8 FER+ vote columns are the emotions, in file order; the rest are dropped.
    assert tuple(FERPLUS_TO_CANON) == FERPLUS_COLUMNS[:8]
    assert set(FERPLUS_TO_CANON.values()) == set(EXPRESSIONS)
    assert FERPLUS_COLUMNS[8:] == ("unknown", "NF")


def test_rafdb_ids_are_one_based_and_exclude_contempt():
    assert sorted(RAFDB_TO_CANON) == list(range(1, 8))
    assert "contempt" not in RAFDB_TO_CANON.values()
    assert max(EXPR_TO_IDX[v] for v in RAFDB_TO_CANON.values()) == 6


def test_affectnet_is_identity_and_seven_class_drops_only_contempt():
    assert [EXPR_TO_IDX[AFFECTNET_TO_CANON[i]] for i in range(8)] == list(range(8))
    seven = {AFFECTNET_TO_CANON[i] for i in range(7)}
    assert set(EXPRESSIONS) - seven == {"contempt"}


@pytest.mark.parametrize("name", EXPRESSIONS[:7])
def test_same_emotion_same_index_across_datasets(name):
    idx = EXPR_TO_IDX[name]
    fer = next(k for k, v in FERPLUS_TO_CANON.items() if v == name)
    raf = next(k for k, v in RAFDB_TO_CANON.items() if v == name)
    aff = next(k for k, v in AFFECTNET_TO_CANON.items() if v == name)
    assert EXPR_TO_IDX[FERPLUS_TO_CANON[fer]] == idx
    assert EXPR_TO_IDX[RAFDB_TO_CANON[raf]] == idx
    assert EXPR_TO_IDX[AFFECTNET_TO_CANON[aff]] == idx


def test_sentiment_matrix_rows_one_hot_and_consistent():
    m = sentiment_matrix()
    assert m.shape == (8, 3)
    assert torch.equal(m.sum(1), torch.ones(8))
    for i, name in enumerate(EXPRESSIONS):
        assert SENTIMENTS[int(m[i].argmax())] == EXPRESSION_SENTIMENT[name]
    assert set(EXPRESSION_SENTIMENT) == set(EXPRESSIONS)
    assert [s.value for s in SENTIMENTS] == ["negative", "neutral", "positive"]
    assert EXPRESSION_SENTIMENT["happy"] is Sentiment.POSITIVE


def test_sentiment_batched_leading_dims():
    p = torch.softmax(torch.randn(2, 3, 8), -1)
    s = expression_probs_to_sentiment(p)
    assert s.shape == (2, 3, 3)
    assert torch.allclose(s.sum(-1), torch.ones(2, 3), atol=1e-6)


# --- manifest builders on tiny fake raw releases ------------------------------------------


def test_prepare_ferplus_labels_and_soft(tmp_path):
    pixels = " ".join(["128"] * 48 * 48)
    fer = pd.DataFrame(
        {
            "emotion": [0] * 4,
            "pixels": [pixels] * 4,
            "Usage": ["Training", "PublicTest", "PrivateTest", "Training"],
        }
    )
    votes = pd.DataFrame(
        [
            # neutral happiness surprise sadness anger disgust fear contempt unknown NF
            [0, 9, 1, 0, 0, 0, 0, 0, 0, 0],  # happiness -> happy
            [0, 0, 0, 7, 3, 0, 0, 0, 0, 0],  # sadness -> sad (index 2, file column 3)
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 10],  # NF majority -> dropped
            [0, 0, 0, 0, 0, 0, 2, 8, 0, 0],  # contempt
        ],
        columns=list(FERPLUS_COLUMNS),
    )
    votes.insert(0, "Image name", [f"{i}.png" for i in range(4)])
    votes.insert(0, "Usage", fer["Usage"])
    fer.to_csv(tmp_path / "fer2013.csv", index=False)
    votes.to_csv(tmp_path / "fer2013new.csv", index=False)
    m = pd.read_csv(
        prepare_ferplus(tmp_path / "fer2013.csv", tmp_path / "fer2013new.csv", tmp_path / "out")
    )
    assert len(m) == 3
    assert m["label"].tolist() == [
        EXPR_TO_IDX["happy"],
        EXPR_TO_IDX["sad"],
        EXPR_TO_IDX["contempt"],
    ]
    assert m["split"].tolist() == ["train", "val", "train"]
    soft = m[SOFT_COLS].to_numpy()
    np.testing.assert_allclose(soft.sum(1), 1.0, atol=1e-6)
    assert soft[1, EXPR_TO_IDX["anger"]] == pytest.approx(0.3)
    assert soft[2, EXPR_TO_IDX["fear"]] == pytest.approx(0.2)
    ds = ManifestDataset(tmp_path / "out" / "manifest.csv", "train")
    assert ds[0]["image"].shape == (3, 48, 48)


def test_prepare_rafdb_maps_native_ids(tmp_path):
    lines = [f"train_{i:05d}.jpg {lab}" for i, lab in enumerate([1, 2, 3, 4, 5, 6, 7] * 3)]
    lines += [f"test_{i:04d}.jpg {lab}" for i, lab in enumerate(range(1, 8))]
    (tmp_path / "EmoLabel").mkdir()
    (tmp_path / "EmoLabel" / "list_patition_label.txt").write_text("\n".join(lines) + "\n\n")
    m = pd.read_csv(prepare_rafdb(tmp_path, tmp_path / "out", val_fraction=1 / 3, seed=0))
    test = m[m.split == "test"]
    assert test["label"].tolist() == [EXPR_TO_IDX[RAFDB_TO_CANON[i]] for i in range(1, 8)]
    assert m["label"].max() <= 6
    # stratified: exactly one val row per class (3 per class * 1/3)
    assert m[m.split == "val"]["label"].value_counts().to_dict() == dict.fromkeys(range(7), 1)
    assert all(p.endswith("_aligned.jpg") for p in m["path"])


@pytest.mark.parametrize("num_classes", [7, 8])
def test_prepare_affectnet_filters_classes(tmp_path, num_classes):
    def rows(n):
        return pd.DataFrame(
            {
                "subDirectory_filePath": [f"1/{i}.jpg" for i in range(n)],
                "face_x": 0,
                "face_y": 0,
                "face_width": 10,
                "face_height": 10,
                "expression": [i % 11 for i in range(n)],  # includes 8 None, 9 Uncertain, 10 NoFace
                "valence": 0.1,
                "arousal": -2.0,
            }
        )

    rows(44).to_csv(tmp_path / "training.csv", index=False)
    rows(11).to_csv(tmp_path / "validation.csv", index=False)
    m = pd.read_csv(
        prepare_affectnet(tmp_path, tmp_path / "out", num_classes=num_classes, crop=False)
    )
    assert set(m["label"]) == set(range(num_classes))
    assert len(m[m.split == "test"]) == num_classes


def test_stratified_val_split_is_deterministic_and_leaves_test_alone():
    df = pd.DataFrame(
        {"split": ["train"] * 40 + ["test"] * 10, "label": list(range(4)) * 10 + [0] * 10}
    )
    a, b = stratified_val_split(df, 0.25, 3), stratified_val_split(df, 0.25, 3)
    pd.testing.assert_frame_equal(a, b)
    assert (a.split == "test").sum() == 10
    assert a[a.split == "val"]["label"].value_counts().to_dict() == dict.fromkeys(range(4), 2)
