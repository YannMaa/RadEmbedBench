# PLAN.md — RadEmbedBench Master Thesis

This file is the canonical, in-repo plan. The detailed checklist that drives
it lives in
[`cursor_master_thesis_checklist_for_mach.md`](cursor_master_thesis_checklist_for_mach.md);
this PLAN.md tracks the *implementation* state phase by phase.

## Phases at a glance

```mermaid
flowchart LR
    p0[Phase 0: Setup and Governance] --> p1[Phase 1: Lit Review and Benchmark Selection]
    p1 --> p2[Phase 2: Reproduction and Validation]
    p2 --> gate{Phase 3 Decision Gate}
    gate -->|Option A| p3a[Phase 3A: Bayesian Meta-Regression]
    gate -->|Option B| p3b[Phase 3B: Medical Framework Extension]
    p3a --> sub[Submission]
    p3b --> sub
```

## Phase 0 — Setup & Governance (weeks 1-2) — DONE

Implemented in this commit. Covers checklist points 0.1 (Code Hygiene) and
0.2 (Ethics, Licensing, Governance).

### 0.1 Code & Reproducibility

- [x] Mono-repo skeleton: `radembedbench/{data,models,embeddings,evals,reporting,stats,utils}`.
- [x] Typed base interfaces (`BaseDataset`, `BaseEmbedder`, `EmbeddingExtractor`,
      `IntrinsicMetric`, `BaseProbe`, `BaseRetrievalEvaluator`, `BaseReportingProxy`).
- [x] Reproducibility: [pyproject.toml](pyproject.toml), `uv.lock`,
      [Dockerfile](Dockerfile), [apptainer.def](apptainer.def),
      [Makefile](Makefile) (`env / smoke / lint / test / embed / slurm-smoke / ...`).
- [x] Hydra config tree with `data/`, `model/`, `eval/`, `tracking/`, `paths/`,
      `experiment/` groups; smoke composition validated.
- [x] Experiment tracking: [`radembedbench/utils/tracking.py`](radembedbench/utils/tracking.py)
      logs git SHA, resolved config, hardware fingerprint, and codecarbon
      emissions. Embeddings + reports are NEVER transmitted.
- [x] Deterministic seeds in [`radembedbench/utils/seeds.py`](radembedbench/utils/seeds.py).
- [x] Pre-commit ([.pre-commit-config.yaml](.pre-commit-config.yaml)),
      CI ([.github/workflows/](.github/workflows/)),
      pytest ([tests/](tests/)) — all green locally.
- [x] DVC initialised with a local-remote stub
      ([.dvc/config](.dvc/config), [.dvcignore](.dvcignore)).
- [x] [.env.example](.env.example) + [docs/secrets.md](docs/secrets.md).

### 0.2 Ethics, Licensing, Governance

- [x] Onboarding checklist [`docs/onboarding.md`](docs/onboarding.md).
- [x] Dataset-access tracker [`docs/data_access.md`](docs/data_access.md).
- [x] License table [`docs/licenses.md`](docs/licenses.md).
- [x] Compute budget memo [`docs/compute_budget.md`](docs/compute_budget.md).
- [x] Non-clinical-use statement draft
      [`docs/non_clinical_use.md`](docs/non_clinical_use.md).
- [x] Model cards: MedImageInsight, RAD-DINO, BiomedCLIP, NV-Reason-CXR-3B.
- [x] Data cards: MIMIC-CXR-JPG, CheXpert, NIH ChestX-ray14, PadChest,
      VinDr-CXR, OpenI, RSNA Pneumonia, SIIM-ACR Pneumothorax.
- [x] Benchmark-selection memo template [`docs/benchmark_selection.md`](docs/benchmark_selection.md).

### Things only the human can do (tracked in [docs/onboarding.md](docs/onboarding.md))

- [ ] PhysioNet credentialing + CITI training (2-4 weeks).
- [ ] MIMIC-CXR-JPG + VinDr-CXR DUAs.
- [ ] HuggingFace gated-model access (RAD-DINO etc.).
- [ ] NGC EULA for NV-Reason-CXR-3B.
- [ ] CheXpert / PadChest / NIH / OpenI / RSNA / SIIM access.
- [ ] HPC compute account, SLURM quotas, Apptainer availability.
- [ ] W&B account + project; OSF account for pre-registration.
- [ ] Supervisor sync: repo visibility, LaTeX template, Phase-3 decision-gate criteria.

## Phase 1 — Literature Review & Benchmark Selection (Month 1-2, M1)

Will be implemented next. High-level deliverables:

- [ ] Systematic literature review (PRISMA-leichte) chapter draft.
- [ ] Concept matrix (Embedding-KPI × theory × code).
- [ ] Benchmark-selection memo finalised in
      [`docs/benchmark_selection.md`](docs/benchmark_selection.md) (≥ 1 reproduction candidate).
- [ ] LaTeX thesis template + BibTeX skeleton checked in under `thesis/`.

## Phase 2 — Reproduction & Validation (Month 2-4, M2)

- [ ] Concrete `BaseDataset` loaders for MIMIC-CXR, CheXpert, NIH ChestX-ray14,
      PadChest, VinDr-CXR, OpenI, RSNA, SIIM-ACR.
- [ ] Concrete `BaseEmbedder` wrappers for the four core models + general
      baselines (DINOv2, CLIP, OpenCLIP, ImageNet-ViT).
- [ ] Full intrinsic suite (linear-probe, kNN, silhouette, IsoScore, RankMe,
      effective rank, TwoNN, alignment/uniformity, hubness, IRS, Vendi).
- [ ] Extrinsic suite (linear / MLP / kNN / LoRA probes; shot curves with 5-10 seeds).
- [ ] Reproduction-vs-published table + Δ% with 95 % CIs.
- [ ] Pre-registration of Phase-3 hypotheses on OSF.

## Phase 3 — Novel Contribution (Month 4-6, M3)

Branch decision after the M2 gate. **Option A** (Bayesian meta-regression with
horseshoe priors) or **Option B** (medical framework extension with
anatomical-consistency, pathology-aware retrieval, RadGraph-F1).

## Querschnitts-Anforderungen (parallel to all phases)

- [ ] Bootstrap 95 % CIs, paired McNemar / Wilcoxon, Holm-Bonferroni.
- [ ] Effect sizes (Cohen's d, Cliff's δ).
- [ ] ≥ 3 seeds for every probe run.
- [ ] Public code release after submission (license-permitting).
- [ ] Compute / CO2 transparency table.

## Maintenance

When a phase is completed, mark its boxes here, link the corresponding
results section, and stamp the git SHA. The plan-of-record is this file;
the chat-style detailed checklist
([`cursor_master_thesis_checklist_for_mach.md`](cursor_master_thesis_checklist_for_mach.md))
is the source for ideas but not the source of truth for state.
