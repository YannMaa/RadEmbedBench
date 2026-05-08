"""Verify the Hydra config tree composes and instantiates the dummy stack."""

from __future__ import annotations

from pathlib import Path

import pytest

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


@pytest.mark.parametrize(
    "experiment,model,data",
    [
        ("smoke", "dummy", "dummy"),
    ],
)
def test_compose_smoke(experiment: str, model: str, data: str) -> None:
    from hydra import compose, initialize_config_dir
    from hydra.utils import instantiate

    with initialize_config_dir(version_base="1.3", config_dir=str(CONFIG_DIR)):
        cfg = compose(
            config_name="config",
            overrides=[f"+experiment={experiment}", f"model={model}", f"data={data}"],
        )

    ds = instantiate(cfg.data)
    embedder = instantiate(cfg.model)
    assert len(ds) > 0
    assert embedder.info.name == "dummy"
