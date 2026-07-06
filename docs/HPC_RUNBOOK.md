# HPC Runbook

This is the single source of truth for running the CBMIR / MedFMC
reproduction pipeline (and the optional embedding-representation-geometry
analysis) on a SLURM + Apptainer cluster, after the Phase A correctness
refactor. It complements the short summary in the [README](../README.md#hpc-quickstart-phase-2--slurm--apptainer).

Nothing here requires code changes to run on new hardware — only env vars,
data paths, and (once available) a real Apptainer image / GPU allocation.

## 0. What's actually runnable today

| Model | `model=` | Status |
| --- | --- | --- |
| BiomedCLIP | `biomedclip` | **Fully implemented.** Use this for the Phase 2 pilot run. |
| Dummy | `dummy` | Fully implemented, CPU-only, used by CI/smoke — not a real embedder. |
| RAD-DINO | `rad_dino` | Stub — `encode_images()` raises `NotImplementedError`. Config metadata is final but the HPC weight-loading path isn't implemented yet. |
| MedImageInsight | `medimageinsight` | Stub — same as above. |
| NV-Reason-CXR-3B | `nv_reason_cxr_3b` | Stub — not wired to a `_target_` class yet. |

Run every `sbatch` command below with `MODEL=biomedclip` (the default) until
the other model wrappers are finished — swapping models later needs zero
pipeline changes, only `--export=MODEL=<name>,ALL`.

## 1. One-time setup

```bash
git clone <your-fork-or-repo-url> radembedbench
cd radembedbench

# Build the Apptainer image on a build node / node with sudo or fakeroot.
apptainer build radembedbench.sif apptainer.def
```

Copy [`.env.example`](../.env.example) to `.env` and fill in the secrets
listed in section 2 (or export them directly in your SLURM login shell —
`sbatch --export=...,ALL` forwards your current shell env to the job).

## 2. Required environment variables

| Variable | Required for | Where it's consumed |
| --- | --- | --- |
| `CHEXPERT_ROOT` | CBMIR (`data=chexpert`) | [`configs/data/chexpert.yaml`](../configs/data/chexpert.yaml) → `CheXpertCBMIR(data_root=...)` |
| `CBMIR_CSV_DIR` | CBMIR | [`configs/data/chexpert.yaml`](../configs/data/chexpert.yaml) → `CheXpertCBMIR(csv_dir=...)` |
| `MEDFMC_ROOT` | MedFMC (`data=medfmc_chest`, `data=medfmc_chest_test`) | [`configs/data/medfmc_chest.yaml`](../configs/data/medfmc_chest.yaml), [`configs/data/medfmc_chest_test.yaml`](../configs/data/medfmc_chest_test.yaml) → `MedFMCChestDataset(data_root=...)` |
| `MEDFMC_SPLIT_TRAIN` | MedFMC | Path to `train_20.txt` (support pool) — `configs/data/medfmc_chest.yaml` |
| `MEDFMC_SPLIT_TEST` | MedFMC | Path to `test_WithLabel.txt` (fixed query set) — `configs/data/medfmc_chest_test.yaml` |
| `HF_TOKEN` | Gated HF models (RAD-DINO once implemented) | Passed through to the container; unused by BiomedCLIP (public repo) |
| `WANDB_API_KEY` | Experiment tracking (optional) | [`radembedbench/utils/tracking.py`](../radembedbench/utils/tracking.py); omit or set `WANDB_MODE=disabled` for offline runs |
| `WANDB_PROJECT` | Experiment tracking (optional) | Defaults to `radembedbench` in every `.sbatch` script |
| `PROJECT_ROOT` | All `.sbatch` scripts | Defaults to `$PWD`; set explicitly if submitting from outside the repo |
| `SIF_PATH` | All `.sbatch` scripts | Defaults to `$PROJECT_ROOT/radembedbench.sif` |
| `DATA_ROOT` | `embed.sbatch`, `cbmir_repro.sbatch`, `medfmc_repro.sbatch` | Bind-mounted into the container at `/workspace/data` (generic scratch mount, independent of the dataset-specific roots above) |
| `RESULTS_ROOT` | All `.sbatch` scripts | Defaults to `$PROJECT_ROOT/results`; bind-mounted at `/workspace/results` |

Data sources (download separately — never committed to the repo):

- **CheXpert images**: [Stanford AIMI](https://stanfordaimi.azurewebsites.net/datasets/chexpert) (data use agreement required).
- **CBMIR split CSVs**: [Zenodo record 11196400](https://doi.org/10.5281/zenodo.11196400) (`chexpert_train.csv`, `chexpert_val.csv`, `chexpert_test.csv`).
- **NIH ChestX-ray14 images**: [box.com mirror](https://nihcc.app.box.com/v/ChestXray-NIHCC) (used as the MedFMC ChestDR image source).
- **MedFMC split files**: [openmedlab/MedFMC](https://github.com/openmedlab/MedFMC/tree/main/data_backup/chest) (`train_20.txt`, `test_WithLabel.txt`).

Both `CheXpertCBMIR` and `MedFMCChestDataset` use a **lazy-loading guard**:
construction always succeeds (so Hydra configs and `--cfg job` dry-runs work
without the data present); only `__getitem__` raises a `FileNotFoundError`
with setup instructions if the data root doesn't exist. This still holds
after the `BaseDataset` wiring in Phase A — verified by
[`tests/unit/`](../tests/unit/) constructing both datasets with `data_root=None`.

## 3. Exact `sbatch` commands

Run these from the repo root on the login/submit node.

```bash
# --- Step 0: sanity check the image + GPU allocation on a new cluster ---
sbatch scripts/slurm/smoke.sbatch

# --- CBMIR reproduction (BiomedCLIP pilot) ---
# Embeds train (gallery) + test (query) splits, then runs retrieval/probe eval.
# Target: micro P@1 ≈ 0.594 (Denner et al. 2025, Table reference in docs/RESEARCH_BRIEF.md).
export CHEXPERT_ROOT=/path/to/CheXpert
export CBMIR_CSV_DIR=/path/to/cbmir_split_csvs
sbatch scripts/slurm/cbmir_repro.sbatch

# --- MedFMC reproduction (BiomedCLIP pilot) ---
# Embeds train (support pool) + test (fixed query set) separately, then runs
# the Meta-Baseline shot curve (support sampled from train only, every repeat
# evaluated against the same held-out test set).
export MEDFMC_ROOT=/path/to/ChestXray-NIHCC
export MEDFMC_SPLIT_TRAIN=/path/to/train_20.txt
export MEDFMC_SPLIT_TEST=/path/to/test_WithLabel.txt
sbatch scripts/slurm/medfmc_repro.sbatch

# --- Embedding Representation Geometry (optional, thesis-only) ---
# Runs on a pre-extracted .npz from any of the runs above.
sbatch --export=NPZ_PATH=results/runs/cbmir_biomedclip_train/embeddings_chexpert_train.npz,ALL \
    scripts/slurm/embedding_representation_geometry.sbatch

# --- Swap models later (no code changes) ---
sbatch --export=MODEL=rad_dino,ALL scripts/slurm/cbmir_repro.sbatch
sbatch --export=MODEL=medimageinsight,ALL scripts/slurm/medfmc_repro.sbatch
```

Each `*_repro.sbatch` script is self-contained: it runs `embed.py` for every
required split, then calls the corresponding `run_{cbmir,medfmc}.py` with the
resulting `.npz` paths. Outputs land under:

- `results/runs/<benchmark>_<model>_<split>/embeddings_*.npz` — raw embeddings + labels + patient IDs.
- `results/repro/cbmir/<model>/` — `precision_at_k.json`, `knn_probe.json`, `linear_probe.json`, `index_size_ablation.json`.
- `results/repro/medfmc/<model>/shot_curve.json` — mAP / per-class AUC across shot counts.
- `results/embedding_representation_geometry/<model>/metrics.json` — RankMe, IsoScore, hubness, etc. (optional track).

## 4. Verifying against published baselines

```bash
jupyter notebook notebooks/results_overview.ipynb
```

Loads every `results/repro/**/*.json` and `results/embedding_representation_geometry/**/*.json`,
and compares against the reference numbers cited in
[`docs/RESEARCH_BRIEF.md`](RESEARCH_BRIEF.md) (CBMIR micro P@1 ≈ 0.594 for
BiomedCLIP; MedFMC mAP trend across shot counts — compare curve shape, not
exact VPT numbers, since Meta-Baseline ≠ VPT fine-tuning).

## 5. Adding your own model or dataset later (Phase C)

No pipeline code changes needed:

1. New model: add `configs/model/<your_model>.yaml` + a `BaseEmbedder`
   subclass in `radembedbench/models/<your_model>.py`, then
   `model=<your_model>` on any `embed.py` / `run_cbmir.py` / `run_medfmc.py` call.
2. New dataset: implement `BaseDataset` in `radembedbench/data/<your_dataset>.py`
   (see `chexpert.py` / `medfmc_chest.py` for the `DatasetSample` contract),
   add `configs/data/<your_dataset>.yaml`, then `data=<your_dataset>`.
3. Both `run_cbmir.py` and `run_medfmc.py` accept any `.npz` produced by
   `embed.py` as long as it carries `embeddings`, `labels`, `label_names`,
   and (for MedFMC) `patient_ids` — the canonical schema written by
   `EmbeddingArtifact.save()`.
