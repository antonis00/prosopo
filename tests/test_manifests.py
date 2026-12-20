import cv2
import numpy as np
import pandas as pd

from prosopo.data.manifests import (
    prepare_affectnet,
    prepare_ferplus,
    prepare_rafdb,
    stratified_val_split,
)
from prosopo.labels import EXPR_TO_IDX, FERPLUS_COLUMNS


def test_stratified_val_split_is_stratified_and_deterministic():
    df = pd.DataFrame({"split": ["train"] * 100 + ["test"] * 10, "label": [0, 1] * 55})
    a = stratified_val_split(df, 0.2, seed=1)
    b = stratified_val_split(df, 0.2, seed=1)
    assert a.equals(b)
    val = a[a.split == "val"]
    assert len(val) == 20
    assert (val.label.value_counts() == 10).all()
    assert (a.split == "test").sum() == 10


def test_prepare_ferplus(tmp_path):
    pixels = " ".join(["128"] * 48 * 48)
    fer = pd.DataFrame(
        {
            "emotion": [0, 0, 0],
            "pixels": [pixels] * 3,
            "Usage": ["Training", "PublicTest", "PrivateTest"],
        }
    )
    votes = np.zeros((3, len(FERPLUS_COLUMNS)), dtype=int)
    votes[0, 1] = 8  # happiness
    votes[0, 0] = 2  # neutral
    votes[1, 8] = 10  # unknown -> dropped
    votes[2, 3] = 10  # sadness
    new = pd.DataFrame(votes, columns=FERPLUS_COLUMNS)
    new.insert(0, "Image name", ["a", "b", "c"])
    new.insert(0, "Usage", fer["Usage"])
    fer.to_csv(tmp_path / "fer2013.csv", index=False)
    new.to_csv(tmp_path / "fer2013new.csv", index=False)

    m = pd.read_csv(
        prepare_ferplus(tmp_path / "fer2013.csv", tmp_path / "fer2013new.csv", tmp_path / "out")
    )
    assert len(m) == 2
    assert list(m.split) == ["train", "test"]
    assert m.label.tolist() == [EXPR_TO_IDX["happy"], EXPR_TO_IDX["sad"]]
    assert np.isclose(m.loc[0, f"soft_{EXPR_TO_IDX['happy']}"], 0.8)
    assert (tmp_path / "out" / m.loc[0, "path"]).exists()


def test_prepare_rafdb(tmp_path):
    (tmp_path / "EmoLabel").mkdir()
    (tmp_path / "Image" / "aligned").mkdir(parents=True)
    lines = [f"train_{i:05d}.jpg {i % 7 + 1}" for i in range(1, 29)] + ["test_0001.jpg 4"]
    (tmp_path / "EmoLabel" / "list_patition_label.txt").write_text("\n".join(lines))
    m = pd.read_csv(prepare_rafdb(tmp_path, tmp_path / "out", val_fraction=0.25))
    assert (m.split == "test").sum() == 1
    assert m[m.split == "test"].label.item() == EXPR_TO_IDX["happy"]
    assert (m.split == "val").sum() == 7
    assert m.path.str.endswith("_aligned.jpg").all()


def test_prepare_affectnet_drops_non_emotions_and_crops(tmp_path):
    img_dir = tmp_path / "Manually_Annotated_Images" / "1"
    img_dir.mkdir(parents=True)
    cv2.imwrite(str(img_dir / "x.jpg"), np.full((100, 100, 3), 100, np.uint8))
    cols = dict(
        subDirectory_filePath="1/x.jpg",
        face_x=10,
        face_y=10,
        face_width=50,
        face_height=50,
        facial_landmarks="",
        valence=0.5,
        arousal=-0.2,
    )
    pd.DataFrame([{**cols, "expression": e} for e in (1, 7, 9)]).to_csv(
        tmp_path / "training.csv", index=False
    )
    pd.DataFrame([{**cols, "expression": 2}]).to_csv(tmp_path / "validation.csv", index=False)

    m8 = pd.read_csv(prepare_affectnet(tmp_path, tmp_path / "o8", 8, val_fraction=0.0))
    assert sorted(m8.label) == [1, 2, 7]
    m7 = pd.read_csv(prepare_affectnet(tmp_path, tmp_path / "o7", 7, val_fraction=0.0))
    assert 7 not in set(m7.label)
    img = cv2.imread(str(tmp_path / "o8" / m8.path[0]))
    assert img.shape == (256, 256, 3)


def test_ferplus_label_majority_protocol_matches_reference():
    from prosopo.data.manifests import ferplus_label

    def row(**kw):
        v = np.zeros(len(FERPLUS_COLUMNS))
        for k, n in kw.items():
            v[FERPLUS_COLUMNS.index(k)] = n
        return v

    hap = FERPLUS_COLUMNS.index("happiness")
    # Single votes are outliers: 6 happy vs 4 singles -> 6/6 after removal.
    assert ferplus_label(row(happiness=6, sadness=1, anger=1, fear=1, neutral=1)) == hap
    # 5 vs 5: no category has > 50% -> dropped under majority, first max under plurality.
    tie = row(happiness=5, sadness=5)
    assert ferplus_label(tie, "majority") is None
    assert ferplus_label(tie, "plurality") == hap
    # 4 / 3 / 3: plurality keeps happy, majority drops it (4/10 is not > 50%).
    split = row(happiness=4, sadness=3, anger=3)
    assert ferplus_label(split, "majority") is None
    assert ferplus_label(split, "plurality") == hap
    # unknown or not-a-face winning drops the image under both protocols.
    assert ferplus_label(row(unknown=6, happiness=4), "majority") is None
    assert ferplus_label(row(NF=4, happiness=3, sadness=3), "plurality") is None
    # nothing left after outlier removal
    assert ferplus_label(row(happiness=1, sadness=1)) is None


def test_prepare_ferplus_soft_labels_after_outlier_removal(tmp_path):
    pixels = " ".join(["128"] * 48 * 48)
    n = 3
    fer = pd.DataFrame({"emotion": [0] * n, "pixels": [pixels] * n, "Usage": ["Training"] * n})
    votes = pd.DataFrame(
        [
            # neutral happiness surprise sadness anger disgust fear contempt unknown NF
            [1, 7, 2, 0, 0, 0, 0, 0, 0, 0],  # neutral is a single vote -> removed
            [0, 4, 0, 3, 3, 0, 0, 0, 0, 0],  # no majority -> dropped (kept with plurality)
            [0, 2, 0, 0, 0, 0, 0, 0, 0, 8],  # NF -> dropped
        ],
        columns=list(FERPLUS_COLUMNS),
    )
    votes.insert(0, "Image name", [f"{i}.png" for i in range(n)])
    votes.insert(0, "Usage", fer["Usage"])
    fer.to_csv(tmp_path / "fer2013.csv", index=False)
    votes.to_csv(tmp_path / "fer2013new.csv", index=False)
    args = (tmp_path / "fer2013.csv", tmp_path / "fer2013new.csv")
    m = pd.read_csv(prepare_ferplus(*args, tmp_path / "maj"))
    assert len(m) == 1 and m.label[0] == EXPR_TO_IDX["happy"]
    assert m.loc[0, f"soft_{EXPR_TO_IDX['neutral']}"] == 0.0
    assert np.isclose(m.loc[0, f"soft_{EXPR_TO_IDX['happy']}"], 7 / 9)
    assert np.isclose(m.loc[0, f"soft_{EXPR_TO_IDX['surprise']}"], 2 / 9)
    p = pd.read_csv(prepare_ferplus(*args, tmp_path / "plu", protocol="plurality"))
    assert p.label.tolist() == [EXPR_TO_IDX["happy"], EXPR_TO_IDX["happy"]]
    assert np.isclose(p.loc[1, f"soft_{EXPR_TO_IDX['sad']}"], 0.3)


def _affectnet_release(root, train_rows, val_rows, val_header=True):
    img_dir = root / "Manually_Annotated_Images" / "1"
    img_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(img_dir / "x.jpg"), np.full((100, 100, 3), 100, np.uint8))
    base = dict(
        subDirectory_filePath="1/x.jpg",
        face_x=10,
        face_y=10,
        face_width=50,
        face_height=50,
        facial_landmarks="1;2",
        expression=1,
        valence=0.5,
        arousal=-0.2,
    )
    pd.DataFrame([{**base, **r} for r in train_rows]).to_csv(root / "training.csv", index=False)
    pd.DataFrame([{**base, **r} for r in val_rows]).to_csv(
        root / "validation.csv", index=False, header=val_header
    )


def test_prepare_affectnet_headerless_validation_csv(tmp_path):
    _affectnet_release(tmp_path, [{"expression": 1}], [{"expression": 3}] * 2, val_header=False)
    m = pd.read_csv(prepare_affectnet(tmp_path, tmp_path / "o", 8, val_fraction=0.0))
    test = m[m.split == "test"]
    assert len(test) == 2  # no row lost to being taken as a header
    assert test.label.tolist() == [3, 3]
    assert np.allclose(test.valence, 0.5)


def test_prepare_affectnet_skips_empty_and_out_of_bounds_boxes(tmp_path, caplog):
    train = [
        {"expression": 1},
        {"expression": 2, "subDirectory_filePath": "1/y.jpg", "face_width": 0},
        {"expression": 3, "subDirectory_filePath": "1/z.jpg", "face_x": 500},
        {"expression": 4, "subDirectory_filePath": "1/w.jpg", "face_x": -10, "face_y": -5},
    ]
    _affectnet_release(tmp_path, train, [{"expression": 0}])
    for name in ("y", "z", "w"):
        cv2.imwrite(
            str(tmp_path / "Manually_Annotated_Images" / "1" / f"{name}.jpg"),
            np.full((100, 100, 3), 100, np.uint8),
        )
    import logging

    with caplog.at_level(logging.INFO):
        m = pd.read_csv(prepare_affectnet(tmp_path, tmp_path / "o", 8, val_fraction=0.0))
    # zero-width and fully-outside boxes are skipped; a box partly outside is clipped and kept
    assert sorted(m.label) == [0, 1, 4]
    assert "bad_box" in caplog.text
    # per-split per-class count table with class names
    assert "happy" in caplog.text and "total" in caplog.text
    img = cv2.imread(str(tmp_path / "o" / m[m.label == 4].path.item()))
    assert img.shape == (256, 256, 3)


def test_class_count_table():
    from prosopo.data.manifests import class_count_table

    df = pd.DataFrame({"split": ["test", "train", "train", "val"], "label": [0, 0, 1, 1]})
    t = class_count_table(df)
    assert list(t.index) == ["train", "val", "test"]
    assert list(t.columns) == ["neutral", "happy", "total"]
    assert t.loc["train", "total"] == 2 and t.loc["test", "neutral"] == 1
