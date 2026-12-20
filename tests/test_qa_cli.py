"""QA: console entry points (prosopo-train / prosopo-eval / prosopo-predict).

The real console scripts are run as subprocesses. Each one pays ~5 s of torch/lightning import,
so all of them are launched concurrently once per module and the tests inspect the results.
Argument-parsing failures are checked in-process (``main()`` with a patched ``sys.argv``).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from prosopo import evaluate as evaluate_mod
from prosopo import predict as predict_mod
from prosopo.evaluate import evaluate_checkpoint

BIN = Path(sys.executable).parent
TIMEOUT = 180
N_FRAMES = 6


def _cli(name: str) -> str:
    exe = BIN / name
    assert exe.exists(), f"console script {name} not installed"
    return str(exe)


@pytest.fixture(scope="module")
def cli(trained, synthetic_manifest, tmp_path_factory):
    tmp = tmp_path_factory.mktemp("cli")
    # A corrupt cached YuNet model forces the offline Haar fallback (no network, deterministic).
    (tmp / "cache").mkdir()
    (tmp / "cache" / "face_detection_yunet_2023mar.onnx").write_bytes(b"not onnx")
    env = dict(
        os.environ,
        PROSOPO_CACHE=str(tmp / "cache"),
        CUDA_VISIBLE_DEVICES="",
        PYTHONWARNINGS="ignore",
    )
    ck = trained[0] / "checkpoints" / "best.ckpt"

    cv2.imwrite(str(tmp / "blank.png"), np.zeros((120, 160, 3), np.uint8))
    (tmp / "bad.png").write_bytes(b"not an image")
    w = cv2.VideoWriter(str(tmp / "clip.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10, (96, 64))
    rng = np.random.default_rng(0)
    for _ in range(N_FRAMES):
        w.write(rng.integers(0, 255, (64, 96, 3), dtype=np.uint8))
    w.release()

    commands = {
        "eval": [
            _cli("prosopo-eval"),
            "--ckpt",
            ck,
            "--manifest",
            synthetic_manifest,
            "--split",
            "val",
            "--out",
            tmp / "rep",
            "--num-workers",
            "0",
            "--device",
            "cpu",
            "--batch-size",
            "5",
        ],
        "eval_missing_ckpt": [
            sys.executable,
            "-m",
            "prosopo.evaluate",
            "--ckpt",
            tmp / "nope.ckpt",
            "--manifest",
            synthetic_manifest,
            "--num-workers",
            "0",
        ],
        "predict_image": [
            _cli("prosopo-predict"),
            "--ckpt",
            ck,
            "--image",
            tmp / "blank.png",
            "--out",
            tmp / "annotated.png",
            "--device",
            "cpu",
        ],
        "predict_video": [
            _cli("prosopo-predict"),
            "--ckpt",
            ck,
            "--video",
            tmp / "clip.mp4",
            "--out",
            tmp / "annotated.mp4",
            "--device",
            "cpu",
        ],
        "train": [
            _cli("prosopo-train"),
            "model=tiny",
            "trainer=smoke",
            "data.num_classes=7",
            f"data.manifest={synthetic_manifest}",
            "data.num_workers=0",
            "data.batch_size=8",
            "run_test=false",
            f"hydra.run.dir={tmp / 'hydra_run'}",
        ],
    }
    procs = {
        k: subprocess.Popen(
            [str(a) for a in v],
            env=env,
            cwd=tmp,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for k, v in commands.items()
    }
    results = {}
    for k, p in procs.items():
        out, err = p.communicate(timeout=TIMEOUT)
        results[k] = subprocess.CompletedProcess(p.args, p.returncode, out, err)
    return tmp, ck, results


# --- evaluate -----------------------------------------------------------------------------


def test_eval_cli_outputs_json_and_files(cli, synthetic_manifest):
    tmp, ck, res = cli
    p = res["eval"]
    assert p.returncode == 0, p.stderr
    printed = json.loads(p.stdout)
    assert set(printed) == {"n", "acc", "balanced_acc", "macro_f1", "ece", "sentiment_acc", "ci95"}
    assert printed["n"] == 16
    saved = json.loads((tmp / "rep" / "metrics.json").read_text())
    assert saved["split"] == "val" and saved["checkpoint"] == str(ck)
    assert (tmp / "rep" / "confusion_matrix.png").stat().st_size > 0
    ref = evaluate_checkpoint(ck, synthetic_manifest, "val", num_workers=0, device="cpu")
    for k in ("acc", "balanced_acc", "macro_f1", "ece"):
        assert printed[k] == pytest.approx(ref[k], abs=1e-6)


def test_eval_cli_missing_checkpoint_fails(cli):
    p = cli[2]["eval_missing_ckpt"]
    assert p.returncode != 0
    assert "nope.ckpt" in p.stderr


@pytest.mark.parametrize(
    "args",
    [
        [],  # missing required --ckpt/--manifest
        ["--ckpt", "x.ckpt"],
        ["--ckpt", "x.ckpt", "--manifest", "m.csv", "--split", "holdout"],
    ],
)
def test_eval_cli_bad_arguments_exit_2(monkeypatch, capsys, args):
    monkeypatch.setattr(sys, "argv", ["prosopo-eval", *args])
    with pytest.raises(SystemExit) as e:
        evaluate_mod.main()
    assert e.value.code == 2
    assert "usage" in capsys.readouterr().err.lower()


# --- predict ------------------------------------------------------------------------------


def test_predict_cli_image(cli):
    tmp, _, res = cli
    p = res["predict_image"]
    assert p.returncode == 0, p.stderr
    assert json.loads(p.stdout) == []
    written = cv2.imread(str(tmp / "annotated.png"))
    assert written is not None and written.shape == (120, 160, 3)


def test_predict_cli_unreadable_image(trained, tmp_path, monkeypatch):
    bad = tmp_path / "bad.png"
    bad.write_bytes(b"not an image")
    ck = trained[0] / "checkpoints" / "best.ckpt"
    monkeypatch.setattr(predict_mod, "Predictor", lambda *a, **k: None)  # skip model + detector
    monkeypatch.setattr(sys, "argv", ["prosopo-predict", "--ckpt", str(ck), "--image", str(bad)])
    with pytest.raises(SystemExit, match="Cannot read"):
        predict_mod.main()


def test_predict_cli_video_writes_annotated_output(cli):
    tmp, _, _ = cli
    cap = cv2.VideoCapture(str(tmp / "annotated.mp4"))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    ok, frame = cap.read()
    cap.release()
    assert ok and frame.shape == (64, 96, 3)
    assert n == N_FRAMES


@pytest.mark.xfail(
    reason=(
        "BUG: predict.py calls cv2.destroyAllWindows() unconditionally after video processing; "
        "the declared opencv-python-headless has no GUI backend, so --video always exits 1 "
        "with cv2.error even though the output was written"
    ),
    strict=True,
)
def test_predict_cli_video_exit_code(cli):
    p = cli[2]["predict_video"]
    assert p.returncode == 0, p.stderr[-2000:]


@pytest.mark.parametrize(
    "args",
    [
        ["--ckpt", "x.ckpt"],  # no source
        ["--ckpt", "x.ckpt", "--image", "a.png", "--video", "b.mp4"],  # mutually exclusive
        ["--image", "a.png"],  # no ckpt
        ["--ckpt", "x.ckpt", "--webcam", "zero"],  # non-integer camera index
    ],
)
def test_predict_cli_bad_arguments_exit_2(monkeypatch, args):
    monkeypatch.setattr(sys, "argv", ["prosopo-predict", *args])
    with pytest.raises(SystemExit) as e:
        predict_mod.main()
    assert e.value.code == 2


# --- train (Hydra entry point) ------------------------------------------------------------


def test_train_cli_hydra_entrypoint(cli):
    tmp, _, res = cli
    p = res["train"]
    assert p.returncode == 0, p.stderr[-3000:]
    run_dir = tmp / "hydra_run"
    result = json.loads((run_dir / "result.json").read_text())
    assert Path(result["best_checkpoint"]).exists()
    assert 0.0 <= result["best_val"] <= 1.0
    assert (run_dir / ".hydra" / "overrides.yaml").exists()
    assert "num_classes: 7" in (run_dir / "config.yaml").read_text()


def test_unknown_config_group_option_is_rejected():
    from hydra import compose, initialize_config_module
    from hydra.errors import ConfigCompositionException

    with (
        initialize_config_module("prosopo.configs", version_base="1.3"),
        pytest.raises(ConfigCompositionException, match="does_not_exist"),
    ):
        compose("config", overrides=["model=does_not_exist"])
