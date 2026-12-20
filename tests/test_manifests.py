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
