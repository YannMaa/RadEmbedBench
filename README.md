# RadEmbedBench

**Representation-centric evaluation framework for radiology vision-language
foundation models.** Master's thesis: *Comparing Vision-Language Foundation
Models for Radiology — A Representation-Centric Evaluation of Embeddings for
Reporting and Detection Tasks*.

## Status

| Phase | Description | State |
|-------|-------------|-------|
| Phase 0 | Setup & Governance | Complete |
| Phase 1 | Literature review & benchmark selection | Complete |
| **Phase 2** | **Reproduction & Validation** | **In progress** |
| Phase 3 | Novel Contribution | Planned |

The implementation plan lives in [`PLAN.md`](PLAN.md). The full research
protocol and metric definitions are in [`docs/RESEARCH_BRIEF.md`](docs/RESEARCH_BRIEF.md).
A focused overview of selected benchmarks, models, and datasets is in
[`docs/README.md`](docs/README.md).

## Repo layout

```
radembedbench/           # installable package
  data/                  # dataset loaders (CheXpert, MedFMC ChestDR, MIMIC-CXR, ...)
  models/                # model wrappers (BiomedCLIP full; RAD-DINO, MedImageInsight stubs)
  benchmarks/            # CBMIR (FAISS index, P@k, kNN, linear probe) + MedFMC (few-shot)
  preprocessing/         # center, l2_normalize, ABTT, Pipeline enum
  evals/intrinsic/       # RankMe, IsoScore, isotropy_mu, hubness, linear_sep, class_sep
  embeddings/            # embedding extraction base classes
  utils/                 # tracking, seeds, hardware fingerprint
configs/                 # Hydra config groups (data/, model/, eval/, experiment/, ...)
scripts/                 # CLI entry points: embed, run_cbmir, run_medfmc, run_intrinsic
scripts/slurm/           # SLURM job templates (parameterised by MODEL=)
docs/                    # governance: RESEARCH_BRIEF, data/model cards, onboarding, backlog
notebooks/               # results_overview.ipynb — comparison vs published baselines
tests/                   # pytest: 68 unit tests + 9 integration tests
.github/workflows/       # CI (lint, test, smoke)
Dockerfile / apptainer.def  # CUDA 12.1 + Python 3.11 + uv (HPC image)
Makefile                 # make env | smoke | lint | test | test-unit | test-integration
pyproject.toml           # uv-managed deps + entry points
```

## Local quickstart (Mac, CPU/MPS)

```bash
make env                 # uv venv + dev/cpu/tracking extras
make precommit-install   # git hooks
make smoke               # end-to-end dummy run (~1 s), no W&B
make test                # unit tests then integration tests (sequential)
```

## HPC quickstart (Phase 2 — SLURM + Apptainer)

```bash
# Build Apptainer image once on the build node
make apptainer-build     # produces radembedbench.sif

# Set data paths
export CHEXPERT_ROOT=/path/to/CheXpert
export MEDFMC_ROOT=/path/to/MedFMC/chest

# Run BiomedCLIP pilot — CBMIR benchmark
sbatch scripts/slurm/cbmir_repro.sbatch       # MODEL=biomedclip (default)

# Run BiomedCLIP pilot — MedFMC few-shot benchmark
sbatch scripts/slurm/medfmc_repro.sbatch

# Run intrinsic geometry metrics (Stream 1)
sbatch scripts/slurm/intrinsic_stream1.sbatch

# Compare results against published baselines
jupyter notebook notebooks/results_overview.ipynb
```

Swap `MODEL=rad_dino` or `MODEL=medimageinsight` to run other models once
their wrappers are complete. See [`scripts/slurm/README.md`](scripts/slurm/README.md)
for partition / GPU / time tuning.

## Configuration

All runs are configured with [Hydra](https://hydra.cc). The default
composition is [`configs/config.yaml`](configs/config.yaml); each run writes
a resolved config to `results/runs/<name>/config.resolved.yaml` and binds
metrics to the current git SHA. See [`configs/README.md`](configs/README.md).

## Tracking

[Weights & Biases](https://wandb.ai) is the default tracker. Set
`WANDB_API_KEY` in `.env` (see [`.env.example`](.env.example)).
For CI / offline runs: `WANDB_MODE=disabled make smoke`.
Patient images and embeddings are **never** transmitted
(see [`docs/secrets.md`](docs/secrets.md)).

## How everything fits together

```
scripts/*.py  →  loads Hydra config  →  radembedbench/ logic
  ↓
results/runs/<name>/  (resolved config + embeddings .npz)
  ↓
scripts/run_{cbmir,medfmc,intrinsic}.py  →  results/repro/ + results/stream1/
  ↓
notebooks/results_overview.ipynb  →  comparison tables + plots
```

## License

Code is MIT (see [LICENSE](LICENSE)). Data and model checkpoints are governed
by their own licenses; see [`docs/licenses.md`](docs/licenses.md). This
software is **not** for clinical use; see
[`docs/non_clinical_use.md`](docs/non_clinical_use.md).

## Citing

See [`CITATION.cff`](CITATION.cff).
