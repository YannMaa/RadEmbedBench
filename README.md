# RadEmbedBench

**Representation-centric evaluation framework for radiology vision-language
foundation models.** Master's thesis project: *Comparing Vision-Language
Foundation Models for Radiology — A Representation-Centric Evaluation of
Embeddings for Reporting and Detection Tasks*.

This repo is the spine of the thesis. The Phase-0 scaffold (this commit)
establishes a reproducible mono-repo with `uv` + `Hydra` + `Weights & Biases`
+ `Apptainer` so subsequent phases (literature review, reproduction, novel
contribution) plug in modules without restructuring.

## Status

- **Phase 0** — Setup & Governance: complete (this commit).
- Phase 1 — Literature review and benchmark selection: pending.
- Phase 2 — Reproduction & Validation: pending.
- Phase 3 — Novel Contribution (Bayesian meta-regression OR
  framework-extension for medical reporting): pending.

The full plan lives in [PLAN.md](PLAN.md) and is reconciled against the
detailed checklist in
[`cursor_master_thesis_checklist_for_mach.md`](cursor_master_thesis_checklist_for_mach.md).

## Repo layout

```
radembedbench/         # installable package (data, models, embeddings, evals, ...)
configs/               # Hydra config groups (data/, model/, eval/, ...)
scripts/               # Hydra-aware CLI entry points: embed, probe, retrieve, report
scripts/slurm/         # SLURM job templates (Apptainer image)
docs/                  # governance: licenses, data access, model/data cards, ...
tests/                 # pytest skeleton with smoke + config-compose tests
.github/workflows/     # CI (lint, test, smoke)
Dockerfile             # CUDA 12.1 + Python 3.11 + uv (source of truth)
apptainer.def         # HPC image, bootstrapped from the Dockerfile
Makefile               # `make env | smoke | lint | test | embed | slurm-smoke | ...`
pyproject.toml         # uv-managed deps; lockfile at uv.lock
```

## Quickstart (local Mac, CPU/MPS)

```
make env                # uv venv + dev/cpu/tracking extras
make precommit-install  # git hooks
make smoke              # end-to-end dummy-model run, no W&B
make test               # pytest (CI-equivalent)
```

The smoke run completes in ~1 s, writes a resolved Hydra config + an
`embeddings_*.npz` artifact under `results/runs/`, and logs the git SHA,
hardware fingerprint, and seed.

## HPC quickstart (SLURM + Apptainer)

```
# On a build host (or a build node) where you can run apptainer build:
make apptainer-build           # produces radembedbench.sif

# Submit the 5-minute smoke job:
sbatch scripts/slurm/smoke.sbatch

# Single embedding-extraction run:
sbatch scripts/slurm/embed.sbatch model=rad_dino data=mimic_cxr seed=0

# Hydra-multirun array sweep (4 models × 3 seeds = 12 array tasks):
sbatch --array=0-11 scripts/slurm/sweep.sbatch \
    model=dummy,rad_dino,medimageinsight,biomedclip \
    seed=0,1,2 data=mimic_cxr
```

Tweak `--partition`, `--gres`, `--time`, and `DATA_ROOT` to match your
cluster's policy. See [`scripts/slurm/README.md`](scripts/slurm/README.md).

## Configuration

All runs are configured via [Hydra](https://hydra.cc). The default
composition is in [`configs/config.yaml`](configs/config.yaml); see
[`configs/README.md`](configs/README.md) for examples. Every run dumps its
resolved config to `results/runs/<name>/config.resolved.yaml` and binds the
metrics to the current git SHA.

## Tracking

[Weights & Biases](https://wandb.ai) is the default tracker. Set
`WANDB_API_KEY` in your local `.env` (see [`.env.example`](.env.example)).
For network-free / CI runs:

```
WANDB_MODE=disabled make smoke
```

The tracking wrapper logs **only** metrics, resolved configs, and hardware
fingerprints. Patient images, reports, and embeddings are **never**
transmitted (see [`docs/secrets.md`](docs/secrets.md)
and [`docs/non_clinical_use.md`](docs/non_clinical_use.md)).

## How Everything Fits Together

1. Start a run (`make smoke` now, real configs later).
2. `scripts/*.py` loads a Hydra config from [`configs/`](configs/).
3. [`radembedbench/`](radembedbench/) provides the data/model/embedding/eval
   logic that executes the run.
4. Outputs are written to [`results/`](results/).
5. Tests and lint checks validate quality locally and in GitHub CI.
6. [`docs/`](docs/) keeps governance and thesis operations in sync in parallel.

## What you must do by hand (Phase 0)

The full list is tracked in [`docs/onboarding.md`](docs/onboarding.md). The
critical-path items:

1. **PhysioNet credentialing** for MIMIC-CXR (CITI training + DUA, 2-4
   weeks). Same credentialing also unlocks VinDr-CXR.
2. **HuggingFace gated-model access** for RAD-DINO, BiomedCLIP,
   MedImageInsight; **NGC EULA** for NV-Reason-CXR-3B.
3. **Other dataset access**: CheXpert (Stanford AIMI), PadChest (BIMCV),
   NIH ChestX-ray14, OpenI, RSNA, SIIM-ACR.
4. **HPC compute access**: SLURM partition + GPU quota + Apptainer.
5. **W&B account** (free academic tier).
6. **Supervisor sync**: repo visibility, LaTeX template, Phase-3 decision-gate
   criteria, sign-off on
   [`docs/non_clinical_use.md`](docs/non_clinical_use.md).

## Acceptance criteria for Phase 0

- [x] `uv sync` succeeds on Mac (also works inside Apptainer).
- [x] `make lint` and `make test` pass.
- [x] `make smoke` runs the dummy pipeline end-to-end and writes a
      resolved config + embedding artifact.
- [ ] `apptainer build radembedbench.sif apptainer.def` (run on HPC build node).
- [ ] `sbatch scripts/slurm/smoke.sbatch` exits 0 with a clean `nvidia-smi` log.
- [x] All [`docs/`](docs/) governance trackers exist with prepopulated rows.
- [x] [`docs/onboarding.md`](docs/onboarding.md) mirrors the by-hand list.

## License

Code is MIT (see [LICENSE](LICENSE)). Data and model checkpoints are
governed by their own licenses; see [`docs/licenses.md`](docs/licenses.md).
This software is **not** for clinical use; see
[`docs/non_clinical_use.md`](docs/non_clinical_use.md).

## Citing

See [`CITATION.cff`](CITATION.cff). Both the software and the underlying
thesis should be cited.
