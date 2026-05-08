"""Smoke tests that exercise the full Phase-0 plumbing without external services."""

from __future__ import annotations

import numpy as np


def test_package_imports() -> None:
    import radembedbench

    assert radembedbench.__version__


def test_subpackage_imports() -> None:
    from radembedbench import data, embeddings, evals, models, reporting, stats, utils

    assert all(m is not None for m in (data, embeddings, evals, models, reporting, stats, utils))


def test_seed_everything_is_deterministic() -> None:
    from radembedbench.utils import seed_everything

    seed_everything(123, deterministic=True)
    a = np.random.rand(4)
    seed_everything(123, deterministic=True)
    b = np.random.rand(4)
    np.testing.assert_array_equal(a, b)


def test_dummy_dataset_round_trip() -> None:
    from radembedbench.data import DummyImageDataset

    ds = DummyImageDataset(n_samples=8, image_size=16, n_classes=3, seed=7)
    assert len(ds) == 8
    assert len(list(ds)) == 8
    assert ds.label_names == ["class_0", "class_1", "class_2"]
    assert len(ds.manifest_hash()) == 16


def test_dummy_embedder_shapes_and_finiteness() -> None:
    from radembedbench.data import DummyImageDataset
    from radembedbench.models import DummyEmbedder

    ds = DummyImageDataset(n_samples=6, image_size=16, seed=0)
    embedder = DummyEmbedder(embedding_dim=32, seed=0)
    images = [s.extra["image"] for s in ds]
    emb = embedder.encode_images(images)
    assert emb.shape == (6, 32)
    assert np.isfinite(emb).all()


def test_hardware_capture_does_not_raise() -> None:
    from radembedbench.utils import capture_hardware

    hw = capture_hardware()
    assert hw.hostname
    assert hw.platform
    assert hw.python_version


def test_run_context_offline() -> None:
    """``init_run`` must not crash when W&B is disabled and codecarbon is off."""
    from pathlib import Path

    from radembedbench.utils import init_run

    ctx = init_run(
        name="unit-test",
        config={"foo": "bar"},
        output_dir=Path("results/runs/_pytest"),
        enable_wandb=False,
        enable_codecarbon=False,
    )
    ctx.log_metrics({"x": 1.0})
    ctx.log_summary({"done": True})
    ctx.finish()
    assert ctx.git_sha
    assert ctx.hardware.python_version


def test_artifact_save_round_trip(tmp_path) -> None:  # type: ignore[no-untyped-def]
    from radembedbench.embeddings import EmbeddingArtifact

    art = EmbeddingArtifact(
        embeddings=np.zeros((3, 4), dtype=np.float32),
        sample_ids=["a", "b", "c"],
        model_info={"name": "dummy"},
        dataset_name="dummy",
        split="train",
        pooling="flatten",
        l2_normalized=True,
    )
    out = tmp_path / "art.npz"
    art.save(out)
    assert out.exists() and out.stat().st_size > 0
    loaded = np.load(out, allow_pickle=False)
    assert loaded["embeddings"].shape == (3, 4)
    assert list(loaded["sample_ids"]) == ["a", "b", "c"]
