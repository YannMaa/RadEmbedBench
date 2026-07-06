# PLAN.md — RadEmbedBench Master Thesis

Canonical implementation tracker. The detailed research protocol lives in
[`docs/RESEARCH_BRIEF.md`](docs/RESEARCH_BRIEF.md); a quick project
overview (benchmarks, models, datasets) lives in [`docs/README.md`](docs/README.md).

## Phases at a glance

```mermaid
flowchart LR
    p0["Phase 0\nSetup & Governance ✅"] --> p1["Phase 1\nLit Review & Benchmark Selection ✅"]
    p1 --> p2["Phase 2\nReproduction & Validation 🔄"]
    p2 --> gate{"Phase 3\nDecision Gate"}
    gate -->|Option A| p3a["Phase 3A\nBayesian Meta-Regression"]
    gate -->|Option B| p3b["Phase 3B\nMedical Framework Extension"]
    p3a --> sub["Submission"]
    p3b --> sub
```

---

## Phase 0 — Setup & Governance — DONE ✅

### 0.1 Code & Reproducibility

- [x] Mono-repo skeleton: `radembedbench/{data,models,benchmarks,preprocessing,embeddings,evals,reporting,stats,utils}`
- [x] Typed base interfaces (`BaseDataset`, `BaseEmbedder`, `EmbeddingExtractor`, `IntrinsicMetric`, `BaseProbe`, `BaseRetrievalEvaluator`, `BaseReportingProxy`)
- [x] Reproducibility: [pyproject.toml](pyproject.toml), `uv.lock`, [Dockerfile](Dockerfile), [apptainer.def](apptainer.def), [Makefile](Makefile)
- [x] Hydra config tree with `data/`, `model/`, `eval/`, `tracking/`, `paths/`, `experiment/` groups; smoke composition validated
- [x] Experiment tracking: git SHA, resolved config, hardware fingerprint, codecarbon emissions
- [x] Deterministic seeds in [`radembedbench/utils/seeds.py`](radembedbench/utils/seeds.py)
- [x] Pre-commit, CI ([.github/workflows/](.github/workflows/)), pytest — all green locally
- [x] DVC initialised with local-remote stub
- [x] [.env.example](.env.example) + [docs/secrets.md](docs/secrets.md)

### 0.2 Ethics, Licensing, Governance

- [x] Onboarding checklist [`docs/onboarding.md`](docs/onboarding.md)
- [x] Dataset-access tracker [`docs/data_access.md`](docs/data_access.md)
- [x] License table [`docs/licenses.md`](docs/licenses.md)
- [x] Compute budget memo [`docs/compute_budget.md`](docs/compute_budget.md)
- [x] Non-clinical-use statement [`docs/non_clinical_use.md`](docs/non_clinical_use.md)
- [x] Model cards: MedImageInsight, RAD-DINO, BiomedCLIP, NV-Reason-CXR-3B
- [x] Data cards: MIMIC-CXR-JPG, CheXpert, NIH ChestX-ray14, PadChest, VinDr-CXR, OpenI, RSNA Pneumonia, SIIM-ACR Pneumothorax

### Human-only tasks (tracked in [docs/onboarding.md](docs/onboarding.md))

- [ ] PhysioNet credentialing + CITI training (2-4 weeks)
- [ ] MIMIC-CXR-JPG + VinDr-CXR DUAs
- [ ] HuggingFace gated-model access (RAD-DINO, MedImageInsight)
- [ ] CheXpert / NIH / OpenI / RSNA / SIIM access
- [ ] HPC compute account, SLURM quotas, Apptainer availability
- [ ] W&B account + project; OSF account for pre-registration
- [ ] Supervisor sync: repo visibility, LaTeX template, Phase-3 decision-gate criteria

---

## Phase 1 — Literature Review & Benchmark Selection — DONE ✅

*Completed. Output artifacts: [`docs/RESEARCH_BRIEF.md`](docs/RESEARCH_BRIEF.md), [`docs/README.md`](docs/README.md).*

- [x] Systematic literature review — key papers read, concept matrix drafted
- [x] Benchmark selection: **MedFMC** (Wang et al. 2023) + **CBMIR** (Denner et al. 2025) chosen; MIEB out of scope
- [x] Decision rationale documented in [`docs/RESEARCH_BRIEF.md`](docs/RESEARCH_BRIEF.md)
- [x] Model selection: BiomedCLIP (pilot), RAD-DINO, MedImageInsight, NV-Reason-CXR-3B (optional)
- [x] Dataset selection: CheXpert (CBMIR), ChestDR / NIH ChestX-ray14 (MedFMC); MIMIC-CXR / CheXpert Plus for Phase 3

---

## Phase 2 — Reproduction & Validation — IN PROGRESS 🔄

### Done — commit `669d678`, branch `dev_reproduction`

- [x] **Preprocessing module** (`radembedbench/preprocessing/transforms.py`): `center`, `l2_normalize`, ABTT, `Pipeline` enum (RETRIEVAL vs GEOMETRY)
- [x] **CBMIR benchmark** (`radembedbench/benchmarks/cbmir/`): FAISS cosine index, `precision_at_k` (micro + macro), `knn_classify`, `linear_probe_eval`, `index_size_ablation`
- [x] **MedFMC benchmark** (`radembedbench/benchmarks/medfmc/`): `sample_support_set` (patient-disjoint), `compute_class_centroids`, `cosine_predict`, `run_shot_curve` (1/5/10-shot × 10 repeats), `mean_average_precision`, `per_class_auc`
- [x] **Intrinsic geometry metrics** (`radembedbench/evals/intrinsic/metrics.py`): RankMe, IsoScore, isotropy_mu, hubness_stats, linear_separability, class_separation, healthy_path_separation
- [x] **Dataset loaders**: `CheXpertCBMIR` + `MedFMCChestDataset` with lazy-loading guards
- [x] **Model wrappers**: `BiomedCLIPEmbedder` (fully implemented); `RadDINOEmbedder` + `MedImageInsightEmbedder` (stubs for HPC)
- [x] **End-to-end scripts**: `scripts/run_cbmir.py`, `scripts/run_medfmc.py`, `scripts/run_intrinsic.py` (registered as `uv run` entry points)
- [x] **SLURM scripts** parameterised by `MODEL=`: `cbmir_repro.sbatch`, `medfmc_repro.sbatch`, `embedding_representation_geometry.sbatch`
- [x] **Hydra configs**: data/chexpert, data/medfmc_chest, data/medfmc_chest_test, eval/cbmir, eval/medfmc, eval/embedding_representation_geometry, experiment/cbmir_repro, experiment/medfmc_repro
- [x] **Tests**: 68 unit tests (TDD-first) + 9 integration tests — all passing; linter clean
- [x] `notebooks/results_overview.ipynb` — comparison notebook vs published baselines
- [x] `docs/RESEARCH_BRIEF.md` — canonical research protocol with GitHub refs and phase tracking

### Remaining — requires HPC + data access

- [ ] Obtain CheXpert CBMIR gallery/query split (Denner et al. 2025 Zenodo)
- [ ] Obtain MedFMC ChestDR `.txt` split files (Wang et al. 2023)
- [ ] Complete RAD-DINO wrapper (`radembedbench/models/rad_dino.py`) on HPC
- [ ] Complete MedImageInsight wrapper (`radembedbench/models/medimageinsight.py`) on HPC
- [ ] Run BiomedCLIP pilot — CBMIR: verify micro P@1 ≈ 0.594
- [ ] Run BiomedCLIP pilot — MedFMC: verify mAP (1/5/10-shot) ≈ 13.14 / 17.05 / 19.01 %
- [ ] Run BiomedCLIP pilot — Embedding Representation Geometry
- [ ] Run RAD-DINO + MedImageInsight — all three eval streams
- [ ] Compile reproduction-vs-published table (Δ%, 95 % CIs, discrepancy memo)
- [ ] Implement Stream 2 — data-free / synthetic inputs
- [ ] Implement Stream 3 — perturbation consistency
- [ ] Pre-registration of Phase-3 hypotheses on OSF (before M2 gate)

---

## Phase 3 — Novel Contribution — PLANNED

Branch decision after the M2 gate.

**Option A** (Bayesian meta-regression with horseshoe priors): build a
long-format meta-dataset (model × metric × task × downstream_score), fit a
hierarchical model in NumPyro/PyMC, and report posterior inclusion
probabilities per KPI as the answer to RQ1.

**Option B** (Medical framework extension): anatomical-consistency metric,
pathology-aware retrieval (nDCG with clinical relevance), retrieval-augmented
reporting proxy (RadGraph-F1, GREEN-Score), domain-specific MTEB-style
leaderboard skeleton.

---

## Cross-cutting requirements (all phases)

- [ ] Bootstrap 95 % CIs on every main metric (B ≥ 1000, paired when possible)
- [ ] Paired tests between models: McNemar (classification), Wilcoxon signed-rank (continuous)
- [ ] Multiple-testing correction: Holm-Bonferroni or Benjamini-Hochberg
- [ ] Effect sizes: Cohen's d, Cliff's δ
- [ ] ≥ 3 seeds for every probe run; mean ± std reported
- [ ] Public code release after submission (license-permitting)
- [ ] Compute / CO2 transparency table (codecarbon)

---

## Maintenance

When a phase is completed, check all its boxes, link the results artifact, and
stamp the git SHA. The backlog log in [`docs/backlog/`](docs/backlog/) records
per-push change history for thesis writing reference.
