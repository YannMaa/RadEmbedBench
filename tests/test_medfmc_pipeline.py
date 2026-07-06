"""Integration test: synthetic embeddings -> run_medfmc_pipeline -> JSON-shaped dict.

Exercises the full path an HPC run takes after ``scripts/embed.py`` writes
train (support pool) and test (fixed query set) ``.npz`` artifacts:
``EmbeddingArtifact.save()`` -> ``np.load()`` ->
``radembedbench.benchmarks.medfmc.run.run_medfmc_pipeline``. No Hydra, no
real data, no model weights. Train and test embeddings are built from
independent patient pools to mirror the disjoint-split MedFMC protocol.
"""

from __future__ import annotations

import numpy as np

from radembedbench.benchmarks.medfmc.run import run_medfmc_pipeline
from radembedbench.embeddings import EmbeddingArtifact


def _make_patient_split(
    centres: np.ndarray, n_patients_per_class: int, images_per_patient: int, seed: int
):
    n_classes, dim = centres.shape
    rng = np.random.default_rng(seed)

    embeddings, labels, patient_ids = [], [], []
    patient_counter = 0
    for cls_id, centre in enumerate(centres):
        for _ in range(n_patients_per_class):
            pid = f"patient_{seed}_{patient_counter:04d}"
            patient_counter += 1
            for _ in range(images_per_patient):
                noise = rng.standard_normal(dim).astype(np.float32) * 0.15
                embeddings.append(centre + noise)
                row = np.zeros(n_classes, dtype=np.float32)
                row[cls_id] = 1.0
                labels.append(row)
                patient_ids.append(pid)

    return (
        np.vstack(embeddings).astype(np.float32),
        np.stack(labels).astype(np.float32),
        patient_ids,
    )


def test_medfmc_pipeline_end_to_end(tmp_path) -> None:  # type: ignore[no-untyped-def]
    n_classes, dim = 4, 16
    label_names = [f"class_{i}" for i in range(n_classes)]

    # Shared cluster centres so train (support) and test (query) classes
    # actually correspond, mirroring how real per-class embedding clusters
    # persist across a dataset's train/test splits.
    centre_rng = np.random.default_rng(123)
    centres = centre_rng.standard_normal((n_classes, dim)).astype(np.float32)
    centres /= np.linalg.norm(centres, axis=1, keepdims=True)
    centres *= 10.0

    train_emb, train_labels, train_patient_ids = _make_patient_split(
        centres, n_patients_per_class=8, images_per_patient=2, seed=0
    )
    test_emb, test_labels, _test_patient_ids = _make_patient_split(
        centres, n_patients_per_class=5, images_per_patient=1, seed=1
    )

    train_art = EmbeddingArtifact(
        embeddings=train_emb,
        sample_ids=[f"train-{i}" for i in range(len(train_emb))],
        model_info={"name": "dummy"},
        dataset_name="medfmc_chest",
        split="train",
        pooling="cls",
        l2_normalized=False,
        labels=train_labels,
        patient_ids=train_patient_ids,
        label_names=label_names,
    )
    test_art = EmbeddingArtifact(
        embeddings=test_emb,
        sample_ids=[f"test-{i}" for i in range(len(test_emb))],
        model_info={"name": "dummy"},
        dataset_name="medfmc_chest",
        split="test",
        pooling="cls",
        l2_normalized=False,
        labels=test_labels,
        label_names=label_names,
    )

    train_path = tmp_path / "embeddings_medfmc_chest_train.npz"
    test_path = tmp_path / "embeddings_medfmc_chest_test.npz"
    train_art.save(train_path)
    test_art.save(test_path)

    # Mirrors scripts/run_medfmc.py: load both .npz files -> pipeline.
    train_data = np.load(train_path, allow_pickle=True)
    test_data = np.load(test_path, allow_pickle=True)

    results = run_medfmc_pipeline(
        train_data["embeddings"],
        train_data["labels"],
        list(train_data["patient_ids"]),
        test_data["embeddings"],
        test_data["labels"],
        shot_counts=[1, 3],
        n_repeats=3,
        seed=0,
    )

    # --- Structural assertions (JSON-serialisable shape) ---
    assert results["n_train"] == len(train_emb)
    assert results["n_test"] == len(test_emb)
    assert results["n_classes"] == n_classes
    assert results["embedding_dim"] == dim

    assert set(results["shot_curve"].keys()) == {"1", "3"}
    for n_shot in [1, 3]:
        shot_result = results["shot_curve"][str(n_shot)]
        assert 0.0 <= shot_result["map_mean"] <= 1.0
        assert 0.0 <= shot_result["auc_mean"] <= 1.0
        assert shot_result["n_shot"] == n_shot
        assert shot_result["n_repeats"] > 0

    # Well-separated synthetic clusters -> mAP should clearly beat random.
    assert results["shot_curve"]["3"]["map_mean"] > 0.5
