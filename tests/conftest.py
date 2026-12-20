from __future__ import annotations

import sys
from pathlib import Path

import pytest
from hydra import compose, initialize_config_module

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from make_synthetic_dataset import make  # noqa: E402


@pytest.fixture(scope="session")
def synthetic_manifest(tmp_path_factory) -> Path:
    return make(tmp_path_factory.mktemp("synthetic"))


def compose_cfg(manifest: Path, overrides: list[str] | None = None):
    with initialize_config_module("prosopo.configs", version_base="1.3"):
        return compose(
            "config",
            overrides=[
                "model=tiny",
                "trainer=smoke",
                f"data.manifest={manifest}",
                "data.num_workers=0",
                "data.batch_size=8",
                *(overrides or []),
            ],
        )


@pytest.fixture(scope="session")
def trained(synthetic_manifest, tmp_path_factory):
    from prosopo.train import run

    out = tmp_path_factory.mktemp("run")
    result = run(compose_cfg(synthetic_manifest), out)
    return out, result
