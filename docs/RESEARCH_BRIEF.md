# RadEmbedBench — Research Brief

> **Canonical location:** `docs/RESEARCH_BRIEF.md` (do not edit the copy in `ideas/`).
> Last updated: 2026-06-30 | Phase: 2 — Reproduction & Embedding Geometry

---

## Purpose & Scope

This document is the single source of truth for the thesis implementation inside the
[RadEmbedBench](https://github.com/YannMaa/RadEmbedBench) repository.
It translates the research questions (RQ1–RQ5) and supervision-meeting decisions into
**concrete protocol specifications** that every script, config, and notebook in the repo
must follow.

**Thesis title:**
*Comparing Vision-Language Foundation Models for Radiology — A Representation-Centric
Evaluation of Embeddings for Reporting and Detection Tasks.*

**Core scientific question:**
Can the intrinsic geometry of a foundation model's embedding space (hubness, isotropy,
effective rank, linear separability) predict its downstream clinical performance — and
can this characterization be done without real patient data?

---

## Phase Status

| Phase | Description | Status |
|---|---|---|
| Phase 0 | Scaffold (Hydra, uv, CI, smoke tests) | **Complete** |
| Phase 1 | Literature review, benchmark selection, repo structure | **Complete** |
| **Phase 2** | **Reproduction (CBMIR + MedFMC) + Embedding Representation Geometry** | **In progress** |
| Phase 3 | Data-free characterization (Stream 2), perturbation stability (Stream 3) | Planned |

**Important separation (Issue A from plan):**
- *Phase 2 Reproduction* = CBMIR + MedFMC benchmarks → validation that the eval pipeline works.
- *Embedding Representation Geometry* (formerly "Stream 1") = intrinsic geometry metrics on real CXR embeddings → the novel contribution.
These are distinct code paths with different preprocessing. Do not conflate them.

---

## Models

| ID | Model | Type | Input px | Embedding source | HF access | Pre-training |
|---|---|---|---|---|---|---|
| `rad_dino` | RAD-DINO | ViT-L/14 (medical) | 518 | CLS token | Gated — request required | CheXpert v1.0, MIMIC subset, PadChest |
| `biomedclip` | BiomedCLIP | ViT-B/16 + text | 224 | Vision encoder output | Open | PMC-15M (NOT MIMIC) |
| `medimageinsight` | MedImageInsight | Vision encoder | 224 | Encoder output | Verify current access path | 1M+ radiology images, multi-modality |
| `nv_reason_cxr` | NV-Reason-CXR-3B | Generative VLM | model-specific | Vision encoder hidden state before LM head | NGC EULA | CXR-specialized |

Hydra model config keys: `model=rad_dino`, `model=biomedclip`, `model=medimageinsight`.

**Statistical power caveat (N=4 — pilot study framing):**
With four models, Spearman ρ requires |ρ| > 0.95 for p < 0.05 under exact permutation test.
This is acceptable for a **pilot study** whose goal is to characterize and compare these
four models *among themselves* — not to make generalizable population-level claims.
Report direction and magnitude of ρ with bootstrap CIs; frame p-values as exploratory.
The four models are deliberately chosen to span a range of training regimes (CLIP-supervised,
self-supervised, multi-modal) to make the comparison meaningful even at small N.

**NV-Reason-CXR-3B:** Bonus/optional model. Embedding extraction requires hooking into
the vision encoder before the language model head. If infeasible, exclude from primary analysis.

---

## Benchmark Reproduction Specifications

### Benchmark 1 — CBMIR (Denner et al. 2025)

**Official GitHub:** [`MIC-DKFZ/foundation-models-for-cbmir`](https://github.com/MIC-DKFZ/foundation-models-for-cbmir)

**Task:** Content-based image retrieval — zero-shot, frozen embeddings.

**Dataset:** CheXpert (Stanford AIMI) — specifically the CBMIR split from:
> Zenodo: https://doi.org/10.5281/zenodo.11196400
> Split CSVs: `chexpert_train.csv` (gallery), `chexpert_test.csv` (queries), `chexpert_val.csv` (k-selection)

This is NOT the full 224K CheXpert Plus dataset. Only the single-label subset used by Denner et al.
is reproduced here. Multi-label samples are filtered out to match their protocol.

| Parameter | Value |
|---|---|
| Split strategy | Patient-wise: train → gallery; test → queries; val → k-selection |
| Multi-label handling | **Exclude** multi-label samples (sum(labels) > 1); single-label only |
| Preprocessing | L2 normalize **only** — no centering (Denner et al. protocol) |
| Distance | Cosine similarity = dot product after L2 normalization |
| Index | FAISS `IndexFlatIP` (inner product on unit-norm vectors = cosine) |
| Primary metrics | Precision@1, @3, @5, @10 — micro (sample-wise) AND macro (class-wise) |
| Auxiliary metrics | kNN AURPC/F1 (k chosen on val split); linear probe AURPC/F1 |
| Ablation | Index-size study: vary samples/class 5–3000 |
| **Target result** | **BiomedCLIP micro P@1 = 0.594** |

> **Preprocessing note:** Denner et al. do NOT center before retrieval.
> The GEOMETRY pipeline (centering + ABTT) is used for Embedding Representation Geometry metrics — a separate code path.
> See `radembedbench.preprocessing.Pipeline.RETRIEVAL` vs. `Pipeline.GEOMETRY`.

Output: `results/repro/cbmir/{model_id}/pAtK.json`

---

### Benchmark 2 — MedFMC (Wang et al. 2023)

**Official GitHub:** [`openmedlab/MedFMC`](https://github.com/openmedlab/MedFMC)

**Task:** Few-shot classification with frozen backbone (Meta-Baseline = cosine centroids).

**Dataset:** MedFMC ChestDR — a patient-wise subset of NIH ChestX-ray14.
- Images: NIH ChestX-ray14 (https://nihcc.app.box.com/v/ChestXray-NIHCC)
- Split files: `openmedlab/MedFMC/data_backup/chest/` — `train_20.txt`, `test_WithLabel.txt`
- 19-class multi-label binary vectors (one row per image, space-separated)

**This is NOT CheXpert.** ChestDR uses NIH ChestX-ray14 images with MedFMC-specific patient splits.

| Parameter | Value |
|---|---|
| Input resolution | **384 × 384** — pad + rescale; ImageNet normalization |
| Shot counts | 1 / 5 / 10 patients per class |
| Repeats | **10 independent random support-set draws** per shot count; report mean ± STD |
| Classifier | **Meta-Baseline**: cosine similarity to L2-normalized class centroids |
| Metrics | mAP (mean Average Precision), AUC per class |
| **Target result** | VPT Swin-B 10-shot mAP ≈ 19.01% (published baseline — our Meta-Baseline will differ) |

Our Meta-Baseline numbers are the reproducible baseline for our 4 models.
Direct comparison to VPT (prompt tuning) is methodologically inappropriate — document explicitly.

Output: `results/repro/medfmc/{model_id}/shot_curve.json`

---

## Preprocessing Specification

> **This is the canonical preprocessing order. All scripts must follow it exactly.**
> Wrong order invalidates metric semantics. Enforced via `preprocessing.Pipeline` enum.

### Two distinct pipelines

```
RETRIEVAL PIPELINE   (for CBMIR P@k, kNN retrieval)
  z_raw → l2_normalize(z_raw) → z_ret ∈ S^{d-1}
  Module: radembedbench.preprocessing.Pipeline.RETRIEVAL

GEOMETRY PIPELINE    (for RankMe, IsoScore, isotropy_mu, hubness, linear probe)
  z_raw → center(Z)                           # removes ViT mean-vector cone effect
         → [optional: abtt(Z, D)]             # projects out top D PCs (ABTT ablation)
         → [for hubness/kNN: l2_normalize]    # ONLY after centering
  Module: radembedbench.preprocessing.Pipeline.GEOMETRY
```

### Per-metric requirements

| Metric | Function | Center? | L2 norm? | ABTT? | Min N | Notes |
|---|---|---|---|---|---|---|
| Effective rank | `rankme(Z)` | Yes | No | No | ≥ 25,600 | Warn if N < 25,600 |
| Isotropy (covariance) | `isoscore(Z)` | Yes | No | Optional | ≥ 500 | |
| Isotropy (directional) | `isotropy_mu(Z)` | Yes | **Yes** | Optional | ≥ 512 directions | Unit-norm input required |
| Hubness | `hubness_stats(Z, k=10)` | Yes | **Yes** | Optional | ≥ 1,000 | |
| Linear probe AUC | `linear_separability(Z, y)` | Yes | No | No | ≥ 200/class | 5-fold stratified |
| Class clustering | `class_separation(Z, y)` | Yes | No | No | ≥ 500 | DB + silhouette |
| Healthy/path sep. | `healthy_path_separation(Z, y_binary)` | Yes | Yes | No | ≥ 100/group | margin > 0.10 |

All metric implementations: `radembedbench/evals/intrinsic/metrics.py`

---

## Three-Stream Evaluation Pipeline

```
Phase 2 (Reproduction)              : CBMIR + MedFMC reproductions → validates the eval pipeline
Embedding Representation Geometry   : Geometry metrics on real CXR data → novel contribution (formerly "Stream 1")
Stream 2 (Extension A)              : Data-free characterization using synthetic inputs
Stream 3 (Extension B)              : Perturbation robustness — deprioritized
Correlation analysis                : Spearman ρ across all streams → the generalization metric
```

### Embedding Representation Geometry Protocol

(formerly "Stream 1")

```
Hydra entry: scripts/embed.py  model={id}  data={dataset}  split=train
Output:      results/runs/{name}/embeddings_train.npz
             results/embedding_representation_geometry/{model_id}/metrics.json

Steps per model:
  1. Extract embeddings on full training split (HPC only — data not available locally)
  2. center(Z, remove_top_pcs=0)         → Z_c
  3. compute all geometry metrics on Z_c  → results/embedding_representation_geometry/{id}/metrics_D0.json
  4. center(Z, remove_top_pcs=1)         → Z_abtt1 (ABTT ablation)
  5. isoscore + isotropy_mu on Z_abtt1   → metrics_D1.json
  6. Repeat with D=3                     → metrics_D3.json
```

Script: `scripts/run_intrinsic.py`

---

## Correlation Analysis Protocol

For each intrinsic metric m in {hubness_skewness, rankme, isoscore, isotropy_mu,
linear_probe_macro_auc, separation_margin, davies_bouldin}:

For each downstream target t in {medfmc_mAP_1shot, medfmc_mAP_5shot, medfmc_mAP_10shot,
cbmir_P@1_micro, cbmir_P@1_macro}:

Compute Spearman ρ(m, t) with exact permutation test (N=4 models).
Report bootstrap 95% CI (1000 resamples over model pairs).
Frame p-values as exploratory given small N.

---

## Bounds Framework

| Bound | Data | Output | Interpretation |
|---|---|---|---|
| **Upper bound** | MIMIC-CXR train split | `results/embedding_representation_geometry/{id}/metrics.json` | Best-case geometry; ceiling for generalization |
| **Domain-shift bound** | Internal CXR (unseen) | `results/ood/{id}/metrics.json` | Geometry preservation under covariate shift |
| **Data-free bound** | Synthetic Gaussian + PCA-noise | `results/stream2/{id}/metrics.json` | Practical floor without real patient data |

---

## Metric Registry

| Metric | Function | Paper | Good direction |
|---|---|---|---|
| Effective rank | `rankme(Z)` | Garrido et al. 2023 | Higher |
| Isotropy (covariance) | `isoscore(Z)` | Rudman et al. 2022 | Closer to 1.0 |
| Isotropy (directional) | `isotropy_mu(Z)` | Mu & Viswanath 2018 | Higher |
| Hubness | `hubness_stats(Z, k=10)` | Radovanović et al. 2010 | Skewness < 1.5 |
| Linear separability | `linear_separability(Z, y)` | Tian et al. 2020 | Macro AUC → 1.0 |
| Class clustering | `class_separation(Z, y)` | Standard | DB → 0; silhouette → 1 |
| Healthy/path separation | `healthy_path_separation(Z, y_binary)` | This thesis | margin > 0.10 |

---

## Key Reference Numbers to Match

| Benchmark | Model | Metric | Published Value |
|---|---|---|---|
| CBMIR (CheXpert) | BiomedCLIP | micro P@1 | **0.594** |
| CBMIR (CheXpert) | BiomedCLIP | anatomical P@1 | 0.812 |
| CBMIR (CheXpert) | BiomedCLIP | pathological P@1 | 0.451 |
| MedFMC ChestDR | VPT Swin-B | 1-shot mAP | 13.14% |
| MedFMC ChestDR | VPT Swin-B | 5-shot mAP | 17.05% |
| MedFMC ChestDR | VPT Swin-B | 10-shot mAP | 19.01% |

Our Meta-Baseline results will differ from VPT — this is expected and documented.

---

## HPC Deployment

```
# BiomedCLIP pilot — CBMIR
sbatch scripts/slurm/cbmir_repro.sbatch

# BiomedCLIP pilot — MedFMC
sbatch scripts/slurm/medfmc_repro.sbatch

# Switch to another model (no code changes required):
sbatch --export=MODEL=rad_dino,ALL scripts/slurm/cbmir_repro.sbatch

# Embedding Representation Geometry metrics (CPU job, after embedding extraction):
sbatch scripts/slurm/embedding_representation_geometry.sbatch
```

Required environment variables on HPC:
- `CHEXPERT_ROOT` — path to CheXpert image directory (Stanford AIMI)
- `CBMIR_CSV_DIR` — path to CBMIR split CSVs (zenodo.org/record/11196400)
- `MEDFMC_ROOT` — path to NIH ChestX-ray14 images
- `MEDFMC_SPLIT` — path to MedFMC split .txt file
- `HF_TOKEN` — required for gated models (RAD-DINO)

---

## Open Questions

1. **ABTT parameter D:** Which D (0, 1, 3) is optimal per model? Run ablation in Embedding Representation Geometry.
   The answer may differ between RAD-DINO (strong cone effect) and BiomedCLIP (CLIP-style).

2. **NV-Reason-CXR-3B embedding extraction:** Can a fixed-size vector be extracted from
   the public checkpoint? Downgrade to optional if the vision tower is not separately accessible.

3. **Data-free validity criterion:** Proposed gate: IsoScore ≥ 0.3 AND RankMe ≥ 50 before
   trusting Stream 2 metrics. Needs validation on pilot results.

4. **Similarity Field Theory paper:** Mentioned in supervision meeting as relevant for
   Stream 2 surrogate sampling. Locate on arXiv and assess tractability.

---

*This document supersedes any conflicting protocol decisions in earlier planning files.*
*Update whenever a protocol decision changes; version by date in the commit message.*
