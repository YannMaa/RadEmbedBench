# RadEmbedBench — Project Master Reference

> **Canonical location:** `docs/PROJECT_MASTER_REFERENCE.md`
> **Last updated:** 2026-07-07 | **Phase:** 2 — Reproduction & Embedding Representation Geometry
> **Status:** This document **supersedes** `docs/RESEARCH_BRIEF.md` and `PLAN.md` (both now redirect stubs).

---

## 1. Agent Directives

**Read this section first, every session, before touching code or writing thesis text.**

- **Precedence.** This file is the single source of truth for the thesis implementation. If any other document in this repository (README.md, docs/README.md, data cards, model cards, backlog entries, or your own memory of a prior conversation) conflicts with what is written here, **this file wins**. If you find a conflict, fix the other document — do not silently follow it.
- **Deprecated files.** `docs/RESEARCH_BRIEF.md` and `PLAN.md` have been reduced to short redirect notices. Do **not** add protocol content back into them. All protocol, status, and planning content lives here.
- **Before you implement anything:**
  - Check **Section 5 (Current Status Snapshot)** to see what is already done — do not re-implement or "fix" something that is already correct.
  - Check **Section 15 (Open Questions & Unverified Items)** — if your task touches one of these, resolve it explicitly rather than guessing.
- **When you resolve an open question or change a protocol decision:**
  - Update the canonical section directly (do not just append a note).
  - Add one line to **Section 16 (Document Provenance & Maintenance)** describing what changed and why, with the date and git SHA if available.
- **Status claims must be verified against code, not assumed from notes.** Meeting notes and early planning documents can go stale the moment code is written. When this document states an implementation status (e.g. "fully implemented" vs. "stub"), it was verified by reading the actual source file — if you change that file's status, update this document in the same commit.
- **Language.** Any code snippet, pseudocode, or configuration example included in this document — or anywhere in the codebase — must use **English-only** comments and docstrings. No exceptions.
- **Data handling (non-negotiable).**
  - **Never** commit, push, or transmit patient images, radiology reports, or embeddings derived from real patient data to any external service, including git remotes, Weights & Biases, or LLM APIs.
  - Weights & Biases logs **metrics, resolved configs, and hardware fingerprints only** — see `docs/secrets.md`.
  - Company-internal CXR data (used for the domain-shift bound, Section 10) is subject to additional restrictions — assume it may never leave the HPC environment where it is stored.
  - If you are an AI agent with internet or tool access, treat any directory under a dataset root (`CHEXPERT_ROOT`, `MEDFMC_ROOT`, etc.) as sensitive and never read file contents into a response that could be logged externally.
- **Statistical honesty.** With only 4 candidate models, this is explicitly a **pilot study**. Do not present point estimates or rankings without the caveats in Section 13. Do not silently drop the exploratory-p-value framing when writing thesis text.

---

## 2. Thesis Identity

- **Title:** *Comparing Vision-Language Foundation Models for Radiology — A Representation-Centric Evaluation of Embeddings for Reporting and Detection Tasks*
- **Core scientific question (as reframed by the supervisor meeting of 2026-06-29):**
  - Not just "how accurate is the model downstream" but: **can the intrinsic geometry of a frozen foundation model's embedding space — hubness, isotropy, effective rank, linear separability — predict its downstream clinical performance, and can this characterization be done without real patient data?**
  - This makes the embedding function \( f(x) \) itself, and the geometric structure it induces in latent space, the **primary object of analysis** — not merely a means to a downstream accuracy number.
- **Current phase:** Phase 2 (Reproduction of CBMIR + MedFMC, plus Embedding Representation Geometry on real CXR data).
- **Phase 3 working direction:** **Option B** (Framework Extension for Medical Imaging) — see Section 12.

---

## 3. Core Objectives & Research Questions

### 3.1 Primary objective

- Develop and validate a scientifically grounded evaluation framework to compare radiology foundation models using:
  - **Embedding-space KPIs** (intrinsic geometry),
  - **Downstream low-shot task KPIs** (adaptation efficiency),
  - **Reporting-relevant retrieval/evaluation KPIs**.

### 3.2 Secondary objectives

- Identify which latent-space properties best predict downstream performance and sample efficiency.
- Compare **2–4 foundation models** (preferably including Microsoft and NVIDIA models) on a common benchmark pipeline.
- Quantify adaptation effort (data, compute, complexity) needed to reach useful performance with lightweight adapters.
- Provide an actionable recommendation for model selection in future internal FM/VLM evaluation workflows.

### 3.3 Research Questions

- **RQ1:** Which embedding-space metrics (class separability, kNN quality, isotropy/effective rank, hubness) are most informative for radiology downstream tasks?
- **RQ2:** Do these latent-space KPIs correlate with sample efficiency and adapter performance in low-data settings?
- **RQ3:** How do broad-domain medical embedding models compare with CXR-specialized models for radiology reporting support and pathology classification?
- **RQ4:** Can retrieval-based reporting proxy tasks bridge latent-space analysis and automated radiology reporting quality?
- **RQ5:** Are existing general computer-vision embedding benchmarks sufficient for medical imaging evaluation, or do domain-specific extensions (anatomical consistency, pathology-aware retrieval, distributional diversity) yield materially different model rankings?

### 3.4 Initial Hypotheses

- **H1:** Medical-domain or radiology-specific encoders outperform general-purpose embeddings in low-shot radiology tasks.
- **H2:** Embedding separability and kNN performance correlate positively with linear-probe or adapter sample efficiency.
- **H3:** Retrieval quality predicts clinically oriented report metrics better than lexical overlap metrics alone.
- **H4:** Existing general-purpose embedding benchmarks underestimate or misrank foundation models when applied to medical imaging; domain-specific metrics (anatomical invariance, distributional diversity via IRS) provide complementary discriminative signal that changes model rankings.
- **H5:** Reproduction of published embedding benchmarks on a common CXR dataset will reveal reproducibility gaps and highlight evaluation dimensions not covered by current frameworks.

---

## 4. Scope & Delimitation

- **Core scope (must-have):**
  - **Chest X-ray (CXR) only**, using public datasets with image-report pairs and structured labels.
  - Rationale: most realistic modality for a 6-month thesis given mature public data, label conventions, and reporting metrics.
- **Optional extension (only if time permits):**
  - Add one additional modality (e.g. a CT retrieval subset) to test cross-modality generalization for a broader medical embedding model.
- **Explicitly out of scope:**
  - Clinical deployment or clinical validation.
  - Full end-to-end report generation training from scratch across modalities.
  - Large human reader studies beyond small expert sanity checks.
  - Regulatory or diagnostic performance claims.

---

## 5. Current Status Snapshot

> Verified directly against the live codebase on 2026-07-07 (not inferred from meeting notes — see Agent Directives, Section 1).

| Phase | Description | Status |
|---|---|---|
| Phase 0 | Setup & Governance (Hydra, uv, CI, smoke tests, model/data cards) | **Complete** |
| Phase 1 | Literature review, benchmark selection, repo structure | **Complete** |
| **Phase 2** | **Reproduction (CBMIR + MedFMC) + Embedding Representation Geometry** | **In progress** |
| Phase 3 | Novel contribution — Option B (working) / Option A (fallback) | Planned |

### 5.1 Code-verified implementation status

- **Preprocessing** (`radembedbench/preprocessing/transforms.py`): **Fully implemented.** `center()`, `l2_normalize()`, `_remove_top_pcs()` (ABTT), and the `Pipeline` enum (`GEOMETRY` vs. `RETRIEVAL`) all exist with docstrings referencing the correct papers.
- **Official MedFMC intrinsic metric** (`radembedbench/evals/intrinsic/`): **Implemented.** `linear_separability_wang.py` — frozen backbone + linear FC probe (Wang et al. 2023 Transfer Learning Baseline, Table 4): `run_linear_probe_shot_curve()` (1/5/10-shot × repeats) and `run_linear_probe_full_pool()` (full 20% few-shot pool). Multilabel: mAP + AUC; multiclass: Accuracy + AUC.
- **Exploratory geometry diagnostics** (`radembedbench/evals/add_metrics/`): **Fully implemented** — `rankme_garrido.py`, `isoscore_rudman.py`, `isotropy_mu_viswanath.py`, `hubness_radovanovic.py`, `linear_separability_tian.py`, `class_separation_davies_silhouette.py`, `healthy_path_separation_thesis.py`, plus shared `base.py`. These are **not** official MedFMC/CBMIR benchmark formulas; they support the optional Embedding Representation Geometry track.
- **CBMIR benchmark** (`radembedbench/benchmarks/cbmir/run.py`): **Fully implemented.** Thin orchestrator calling `faiss_cosine_index.py`, `precision_at_k_denner.py`, `knn_probe_denner.py`, `linear_probe_denner.py`, `index_size_ablation_denner.py`.
- **MedFMC benchmark** (`radembedbench/benchmarks/medfmc/run.py`): **Fully implemented.** Thin orchestrator calling `meta_baseline_wang.py` (shot sampling, centroids, prediction; now also reports `n_support_images_mean` and `compute_seconds_mean`/`_std` per shot count), `mean_average_precision_wang.py`, `per_class_auc_wang.py`.
- **Model wrappers** (`radembedbench/models/`):
  - `biomedclip.py` — **Fully implemented and HPC-ready.** Loads via `open_clip`, supports image and text encoding, device auto-resolution (CUDA → MPS → CPU).
  - `rad_dino.py` — **Stub.** `EmbedderInfo` metadata is complete and correct (ViT-L/14, 518×518, CLS token, 768-dim); `encode_images()` raises `NotImplementedError` pending HF gated access + HPC.
  - `medimageinsight.py` — **Stub.** Metadata complete (512-dim, 224×224); `encode_images()` raises `NotImplementedError` pending distribution-channel confirmation.
  - `nv_reason_cxr.py` — **Does not exist yet.** No wrapper file has been started. Treat as fully unimplemented, optional/bonus (see Section 6).
- **Dataset loaders** (`radembedbench/data/`): `chexpert.py` and `medfmc_chest.py` implemented with lazy-loading guards; `base.py` defines the `BaseDataset` interface.
- **Tests:** 30 test files under `tests/` (unit tests per metric/benchmark component + integration smoke tests). Treat `make test` as the authoritative check of "is this actually working," not this document.
- **Human-only / access items** (tracked live in `docs/onboarding.md` and `docs/data_access.md`): as of this writing, all dataset and gated-model access items in `docs/data_access.md` are still marked `not_started`. This is a **critical-path blocker** for Phase 2 completion — see Section 7.

---

## 6. Candidate Models

A final set of **2–4 models** is used to keep the comparison deep rather than broad.

| ID | Model | Type | Input px | Embedding source | HF Access | Pre-training | Implementation status |
|---|---|---|---|---|---|---|---|
| `biomedclip` | BiomedCLIP | Vision–Language (ViT-B/16 + PubMedBERT) | 224 | Vision encoder output | Open | PMC-15M (**not** MIMIC — clean OOD test) | **Fully implemented** (pilot model) |
| `rad_dino` | RAD-DINO | Vision (ViT-L/14, DINO self-supervised) | 518 | CLS token | Gated — request required | 838K radiology images, 7 modalities (incl. CheXpert v1.0, NIH ChestX-ray14) | Stub — metadata complete, HPC required |
| `medimageinsight` | MedImageInsight | Vision (broad medical) | 224 | Encoder output | Verify current channel (HF or Azure ML) | 1M+ radiology images, multi-modality, paired reports | Stub — metadata complete, HPC required |
| `nv_reason_cxr` | NV-Reason-CXR-3B | Generative VLM | model-specific | Vision encoder hidden state **before** LM head | NGC EULA | CXR-specialized | **Not started** — bonus/optional |

**Model selection criteria:** availability/license for academic research; reproducibility and checkpoint/documentation quality; feasible compute footprint for a 6-month student project; ability to extract image (and/or image-text) embeddings; radiology/CXR relevance.

**FM pre-training exposure (contamination risk):**

- **BiomedCLIP:** PMC-15M only — no MIMIC, no CheXpert. Low contamination risk.
- **RAD-DINO:** CheXpert v1.0 + NIH ChestX-ray14 (112K) in pre-training. **High risk** for both CBMIR (CheXpert) and MedFMC (NIH) reproductions — results may be optimistic. Document this explicitly wherever RAD-DINO results are reported.
- **MedImageInsight:** exact CXR pre-training split undisclosed — risk unknown, verify before reporting.
- **NV-Reason-CXR-3B:** training data not fully public — risk unknown.

**NV-Reason-CXR-3B specifics:**

- Embedding extraction is **non-trivial** for a generative VLM: it requires hooking into the vision encoder's hidden state *before* the language model head.
- If this is not feasible with the public checkpoint, **downgrade to optional/bonus and exclude from the primary N=4 correlation analysis** — the original outline explicitly permits this.
- Compute budget rule (`docs/compute_budget.md`): if a 1,000-image pilot exceeds 5 GPU-hours, drop NV-Reason-CXR-3B and document the exclusion in the thesis.

---

## 7. Datasets & Access Status

| Dataset | Access status | # Images | Role in thesis | Blocker? |
|---|---|---|---|---|
| **CheXpert Plus** | Available | 223,462 | Primary early runs; MedFMC ChestDR analog; image-report pairs for VLM work | No |
| **CheXpert v1.0** (distinct from Plus) | `not_started` (Stanford AIMI form) | 224,316 | CBMIR gallery/query split (Denner et al. 2025 Zenodo release) | Access form pending |
| **ReXGradient-160K** | Available | 273,004 | Additional OOD validation; diverse institutions | No |
| **MIMIC-CXR v2.0** | `not_started` — PhysioNet credentialing + CITI + DUA (2–4 week lead time) | 377,110 | Main database; RAD-DINO pre-training data → **upper bound** (Section 10) | **YES — critical path** |
| **NIH ChestX-ray14** | `not_started` (open download) | 112,120 | MedFMC ChestDR analog images; domain-shift comparison | No (but not yet downloaded) |
| **PadChest** | `not_started` (BIMCV registration) | ~160,000 | OOD / distributional diversity | No (registration pending) |
| **VinDr-CXR** | `not_started` (covered by MIMIC credentialing) | — | Localization probes via bounding boxes | Tied to MIMIC blocker |
| **OpenI / Indiana CXR** | `not_started` (open via NLM) | ~7,470 | Fast-iteration sanity benchmark | No |
| **Internal / Company CXR** | Pending approval, TBD image count | TBD | **Domain-shift bound** — never seen by any model during pre-training | **YES — access required, no fallback (Section 10)** |

**Important distinction:** CheXpert v1.0 (non-Plus, ~224K images) is **not** the same asset as CheXpert Plus above — it is specifically the Denner et al. 2025 CBMIR split (gallery/query/val CSVs from Zenodo). Do not conflate the two when writing the Methods chapter.

**Operational tracker:** all access requests, applied/approved dates, and license notes are tracked live in `docs/data_access.md` — update that file, not this one, as access events happen. This section only summarizes current blockers.

---

## 8. Benchmark Reproduction Specifications

Two external benchmarks are reproduced. **MIEB (Xiao et al. 2025) is explicitly out of scope.**

### 8.1 CBMIR — Denner et al. (2025)

- **Official GitHub:** [`MIC-DKFZ/foundation-models-for-cbmir`](https://github.com/MIC-DKFZ/foundation-models-for-cbmir)
- **Task:** Content-based image retrieval — zero-shot, frozen embeddings, no fine-tuning.
- **Dataset:** CheXpert v1.0 CBMIR split — `chexpert_train.csv` (gallery), `chexpert_test.csv` (queries), `chexpert_val.csv` (k-selection). **Not** the full 223K CheXpert Plus dataset.
- **Protocol:**
  - **Split strategy:** patient-wise — train → gallery; test → queries; val → k-selection only.
  - **Multi-label handling:** multi-label samples **excluded**; single-label only; pathology labels harmonized across datasets.
  - **Preprocessing:** L2 normalize **only** — no centering (this is the `RETRIEVAL` pipeline; do not apply the `GEOMETRY` pipeline here).
  - **Distance:** cosine similarity = dot product after L2 normalization.
  - **Index:** FAISS `IndexFlatIP` on unit-norm vectors.
  - **Primary metrics:** Precision@1 / @3 / @5 / @10 — micro (sample-wise) **and** macro (class-wise).
  - **Auxiliary metrics:** kNN classification AURPC/F1 (k chosen on val split); linear probe AURPC/F1.
  - **Ablation:** index-size study, gallery size 5–3,000 samples/class.
- **Target result to reproduce:** BiomedCLIP micro P@1 = **0.594**; anatomical P@1 = 0.812; pathological P@1 = 0.451 (anatomical retrieval substantially outperforms pathological — expect this gap to reproduce).
- **Output:** `results/repro/cbmir/{model_id}/pAtK.json`

### 8.2 MedFMC — Wang et al. (2023)

- **Official GitHub:** [`openmedlab/MedFMC`](https://github.com/openmedlab/MedFMC)
- **Task:** Few-shot image classification, frozen backbone + lightweight head.
- **Dataset:** MedFMC ChestDR — a patient-wise subset of **NIH ChestX-ray14** (not CheXpert). 19-class multi-label CXR pathology classification. Split files from `openmedlab/MedFMC/data_backup/chest/` (`train_20.txt`, `test_WithLabel.txt`).
- **Protocol:**
  - **Input resolution:** 384×384 (pad + rescale, ImageNet normalization).
  - **Shot counts:** 1 / 5 / 10 patients per class.
  - **Repeats:** **10 independent random support-set draws** per shot count; report mean ± std.
  - **Classifier (few-shot):** Meta-Baseline — cosine similarity to L2-normalized class centroids. VPT (Visual Prompt Tuning) is the published strong baseline for comparison, **not** something we reproduce directly (requires gradient-based training through the backbone — architecture-incompatible with frozen embedding extraction).
  - **Classifier (linear separability / Transfer Learning Baseline):** Frozen backbone + linear FC only (`radembedbench/evals/intrinsic/linear_separability_wang.py`). Shot-curve (1/5/10-shot) and full-pool (20% few-shot pool) variants. Multilabel (ChestDR): mAP + AUC; multiclass: Accuracy + AUC. Implemented via sklearn logistic regression on cached embeddings (approximation of paper's SGD/AdamW FC training).
  - **Metrics:** mAP (mean Average Precision), per-class AUC; head vs. tail class breakdown. Meta-Baseline shot curve also reports data/compute effort (`n_support_images_mean`, `compute_seconds_mean`).
  - **Split:** ~20% of patients → few-shot pool; remainder → fixed test set.
- **Target result to reproduce:** VPT Swin-B published mAP — 1-shot 13.14%, 5-shot 17.05%, 10-shot 19.01%. Our Meta-Baseline and linear-probe numbers will differ from VPT — this is expected and must be documented, not treated as an error.
- **Output:** `results/repro/medfmc/{model_id}/shot_curve.json`
- **Smoke test:** `scripts/test_medfmc_metrics_pipeline.py` (mock tensors, no Hydra).

---

## 9. Preprocessing Protocol

> **This is the canonical preprocessing order. Every script, notebook, and config must follow it exactly — wrong order invalidates metric semantics.**

### 9.1 Two distinct pipelines

Implemented in `radembedbench/preprocessing/transforms.py` as the `Pipeline` enum:

```python
# RETRIEVAL pipeline — for CBMIR P@k, kNN retrieval (Denner et al. protocol)
# z_raw -> l2_normalize(z_raw) -> z_ret on the unit hypersphere
# Do NOT center before this pipeline; Denner et al. intentionally skip centering.

# GEOMETRY pipeline — for RankMe, IsoScore, isotropy_mu, hubness, linear probe
# z_raw -> center(Z)                       # removes the ViT mean-vector "cone effect"
#        -> [optional: remove_top_pcs(Z, D)]  # ABTT ablation, D in {0, 1, 3}
#        -> [only for hubness/kNN: l2_normalize]  # ONLY after centering
```

### 9.2 Canonical step-by-step order

1. **Resize image** — model-specific: 224px (BiomedCLIP, MedImageInsight), 384px (MedFMC), 518px (RAD-DINO). Bicubic interpolation, model's own normalization (mean/std).
2. **Backbone forward pass** — extract raw embedding \( z \in \mathbb{R}^d \). ViT models: CLS token. CLIP-family: vision encoder output. SAM/MedSAM (if ever added): mean patch tokens.
3. **Center** `[MANDATORY for GEOMETRY pipeline]` — \( z \leftarrow z - \text{mean}(Z) \) over the batch/dataset. Required before any geometric metric. **Rationale:** ViT self-attention produces a dominant mean vector (the "cone effect") that biases hubness, IsoScore, and nearest-neighbor distances if not removed (Rudman et al. 2022 show non-centered data causes isotropy measures to report spuriously high isotropy).
4. **(Optional) ABTT** — All-But-The-Top (Mu & Viswanath, 2018): after centering, project out the top D principal components. Standard fix for ViT anisotropy. Run as ablation: D=0 (no ABTT), D=1, D=3. **Do not apply ABTT before computing RankMe** — it changes the SVD spectrum.
5. **L2 normalize** `[for retrieval, and for directional metrics, only]` — \( z \leftarrow z / \lVert z \rVert_2 \). Apply **after** centering and **after** computing RankMe/IsoScore/hubness variance-based structure. This is what Denner et al. use for FAISS retrieval (cosine = dot product after L2 norm). **Do not apply before variance-based metrics.**

### 9.3 Per-metric preprocessing requirements

| Metric | Function | Center? | L2 norm? | ABTT before? | Min. samples |
|---|---|---|---|---|---|
| Effective rank (RankMe) | `rankme(Z)` | Yes | No | **No** — would alter spectrum | ≥ 25,600 (Garrido et al.) |
| IsoScore | `isoscore(Z)` | Yes (mean-agnostic by definition, but mean removal avoids ViT cone bias) | No | Optional ablation | ≥ 500 |
| Isotropy (directional, `isotropy_mu`) | `isotropy_mu(Z)` | Yes + L2 norm | Yes | Optional | ≥ 512 random directions |
| Hubness (\(N_k\) skewness) | `hubness_stats(Z, k=10)` | Yes | Yes (cosine kNN) | Optional | ≥ 1,000; skewness meaningful only at scale |
| Linear separability (probe AUC, exploratory) | `linear_separability(Z, y)` | Yes | No | No | ≥ 200 per class |
| MedFMC linear probe (official) | `run_linear_probe_shot_curve()` / `run_linear_probe_full_pool()` | No | No | No | Few-shot pool + fixed test |
| kNN Precision@k (retrieval) | `precision_at_k` | **No** (RETRIEVAL pipeline) | Yes (cosine) | No | Full index |
| Healthy/pathological separation margin | `healthy_path_separation(Z, y_binary)` | Yes | Yes | No | ≥ 100 per group |

Official MedFMC intrinsic metrics: `radembedbench/evals/intrinsic/`. Exploratory geometry diagnostics: `radembedbench/evals/add_metrics/` (see Section 5.1).

---

## 10. Evaluation Pipeline & Bounds Framework

### 10.1 Three complementary streams

- **Stream 1 — Data-driven characterization (with real data).** The reference stream. Establishes what a well-characterized embedding space looks like for each model on in-distribution data.
  - Input: MIMIC-CXR training split (use **CheXpert Plus** while MIMIC access is pending).
  - Preprocessing: center → (ABTT ablation) → L2 norm.
  - Compute intrinsic metrics (hubness skewness, RankMe, IsoScore, isotropy_mu, Davies–Bouldin, silhouette, healthy/path separation) **and** downstream metrics (MedFMC shot curve, CBMIR P@k).
  - Output: metric profile per model — this is the **upper bound**.
  - Code name in this repo: **"Embedding Representation Geometry"** (do not conflate with the CBMIR/MedFMC reproduction runs — different preprocessing, different code path).

- **Stream 2 — Data-free characterization (without real data).** Tests whether the embedding space can be characterized without access to real clinical images.
  - Input A: Gaussian \(N(0, I)\) images at model input size — no structure assumed.
  - Input B: PCA-projected noise using PC directions from Stream 1 embeddings — structured surrogate.
  - Preprocessing: center → L2 norm (**no ABTT** — no real data available to estimate PCs from in this stream).
  - Compare: how close are Stream 2 metric values to Stream 1? Quantify the "data-free gap."
  - **Assumption required:** the embedding space is approximately continuous and homogeneous; if violated, data-free probing breaks down (see Section 10.3).

- **Stream 3 — Metric consistency under perturbation (deprioritized).**
  - Perturbations: rotation (0/90/180/270°), horizontal flip, intensity shift ±20%, random crop (90% area), Gaussian noise (σ=0.05).
  - For each perturbation: recompute all Stream 1 metrics; compute delta vs. unperturbed.
  - Key questions: is hubness skewness stable? Does isotropy change? Does the separation margin hold?
  - Models with stable metric profiles under clinically-irrelevant perturbations are more suitable for clinical deployment (equivariance argument).

### 10.2 Bounds Framework

| Bound | Data used | What it measures | Status |
|---|---|---|---|
| **Upper bound** | Training-distribution data (MIMIC-CXR / CheXpert Plus) | Best-case intrinsic geometry — models at their strongest | Stream 1 output |
| **Domain-shift bound** | OOD / company-internal data (never seen by any model) | Geometry preservation under covariate shift; proxy for clinical deployment gap | **At-risk / stretch bound — access pending, no fallback dataset planned. If access is never granted, this bound is dropped from primary thesis claims and reported as an explicit limitation, not silently omitted.** |
| **Data-free bound** | Synthetic Gaussian + PCA-noise | How well surrogates approximate real-data geometry; practical floor of the approach | Stream 2 output |

**Core thesis question on bounds:** do models that rank well on the upper bound also preserve their ranking on the domain-shift bound? If yes, the intrinsic metrics are generalizable descriptors of model quality. If not, which metric diverges most under shift? — *This question can only be answered if the domain-shift bound is obtained; if it is not, reframe the corresponding thesis claim as future work.*

### 10.3 Data-free probing — required assumptions

For Stream 2 results to be interpretable:

- **Continuity:** the embedding function is (approximately) Lipschitz-continuous — small input changes produce small embedding changes.
- **Homogeneity:** the latent space is approximately uniform in density — no extreme empty regions or density spikes not captured by synthetic sampling.
- **Approximate isotropy:** the embedding space is not so anisotropic that Gaussian inputs systematically miss important directions.

If the space is well-structured (high RankMe, high IsoScore), synthetic probing is more meaningful. If the space is collapsed (low RankMe, strong hubness), synthetic inputs may all project into the same dominant direction and data-free estimates become unreliable. Report this as an explicit validity check, comparing Stream 2 metric values against Stream 1.

### 10.4 Correlation Analysis Protocol

- For each intrinsic metric \(m \in \{\text{hubness\_skewness}, \text{rankme}, \text{isoscore}, \text{isotropy\_mu}, \text{linear\_probe\_macro\_auc}, \text{separation\_margin}, \text{davies\_bouldin}\}\):
- For each downstream target \(t \in \{\text{medfmc\_mAP\_1shot}, \text{medfmc\_mAP\_5shot}, \text{medfmc\_mAP\_10shot}, \text{cbmir\_P@1\_micro}, \text{cbmir\_P@1\_macro}\}\):
  - Compute **Spearman ρ(m, t)** with an **exact permutation test** (N=4 models — asymptotic p-values are invalid at this sample size).
  - Report **bootstrap 95% CI** (1,000 resamples over model pairs).
  - Frame p-values as **exploratory** given small N; this is a pilot study, not a population-level claim (see Section 13).

**Expected directions** (from the meeting notes, to be tested, not assumed):

| Metric (predictor) | Downstream target | Expected direction |
|---|---|---|
| Hubness skewness \(S_{N_k}\) | MedFMC mAP, CBMIR P@1 | Higher skewness → lower downstream performance (negative ρ) |
| RankMe (effective rank) | Linear probe AUC, mAP | Higher RankMe → higher performance (positive ρ) |
| IsoScore | Linear probe AUC | Higher isotropy → higher performance (positive ρ) |
| isotropy_mu | CBMIR P@k | Higher → better retrieval (positive ρ) |
| separation_margin | MedFMC mAP (pathology classes) | Higher → better classification (positive ρ) |

**Statistical power caveat (N=4 — pilot study framing):** with four models, Spearman ρ requires \(|\rho| > 0.95\) for p < 0.05 under an exact permutation test. This is acceptable for a pilot study whose goal is to characterize and compare these four models *among themselves*, not to make generalizable population-level claims. A strong correlation (ρ > 0.8) is the gate to proceed to Stream 2 and 3 as primary analyses.

---

## 11. Metric Registry

| Metric | Function | Source paper | Good direction |
|---|---|---|---|
| MedFMC linear separability (official) | `run_linear_probe_shot_curve()` / `run_linear_probe_full_pool()` | Wang et al. 2023 (Table 4) | Higher Acc/mAP/AUC |
| Effective rank | `rankme(Z)` | Garrido et al. 2023 | Higher |
| Isotropy (covariance) | `isoscore(Z)` | Rudman et al. 2022 | Closer to 1.0 |
| Isotropy (directional) | `isotropy_mu(Z)` | Mu & Viswanath 2018 | Higher |
| Hubness | `hubness_stats(Z, k=10)` | Radovanović et al. 2010 | Skewness < 1.5 |
| Linear separability (exploratory) | `linear_separability(Z, y)` | Tian et al. 2020 | Macro AUC → 1.0 |
| Class clustering | `class_separation(Z, y)` | Standard (Davies–Bouldin, silhouette) | DB → 0; silhouette → 1 |
| Healthy/pathological separation | `healthy_path_separation(Z, y_binary)` | This thesis | margin > 0.10 |

Exploratory metrics (rows below MedFMC official) live in `radembedbench/evals/add_metrics/`.

### 11.1 Healthy vs. pathological separation — implementation detail

`healthy_path_separation()` (in `radembedbench/evals/add_metrics/healthy_path_separation_thesis.py`) returns:

- **`inter_centroid_cosine`** — cosine distance between the mean healthy and mean pathological embedding; higher = more separated.
- **`intra_healthy_cosine`** — average pairwise cosine similarity within the healthy cluster; lower = more compact.
- **`intra_pathological_cosine`** — average pairwise cosine similarity within the pathological cluster.
- **`separation_margin`** — \(\text{inter\_centroid\_cosine} - \max(\text{intra\_healthy}, \text{intra\_pathological})\); target: **> 0.10**.

**Binary label convention (verify before running):** for CheXpert-family datasets, any of the 14 pathology labels present → pathological; no labels or "No Finding" → healthy.

### 11.2 Key reference numbers to match

| Benchmark | Model | Metric | Published Value |
|---|---|---|---|
| CBMIR (CheXpert) | BiomedCLIP | micro P@1 | **0.594** |
| CBMIR (CheXpert) | BiomedCLIP | anatomical P@1 | 0.812 |
| CBMIR (CheXpert) | BiomedCLIP | pathological P@1 | 0.451 |
| MedFMC ChestDR | VPT Swin-B | 1-shot mAP | 13.14% |
| MedFMC ChestDR | VPT Swin-B | 5-shot mAP | 17.05% |
| MedFMC ChestDR | VPT Swin-B | 10-shot mAP | 19.01% |

---

## 12. Phase 3 Decision

The outline defines a formal decision gate at the end of Phase 2 (M2) between two branches. Per the 2026-07-07 executive decision:

- **Working direction now: Option B — Framework Extension for Medical Imaging and Auto-Reporting.**
  - Extends the reproduced general computer-vision benchmark framework specifically for medical imaging and automated radiology reporting.
  - Concrete components: anatomical-consistency metrics, pathology-aware retrieval evaluation (nDCG with clinical relevance), distributional diversity assessment (building on the Image Retrieval Score / IRS from Dombrowski et al. 2025), retrieval-augmented report quality proxies (clinical entity overlap, RadGraph-F1, GREEN-Score).
  - This matches the depth of the meeting notes' three-stream pipeline and bounds framework (Section 10) — that content **is** the Option B build-out, already substantially specified.
  - Milestone M3 (end of thesis timeline): completed thesis draft including all experimental results, analysis, and contribution chapter; final model comparison and actionable recommendations.

- **Documented fallback: Option A — Theory Development (Bayesian meta-regression).**
  - Not abandoned — retained as a fallback if Option B's empirical results are too weak (e.g. correlation analysis in Section 10.4 fails the ρ > 0.8 gate) or if supervisor input redirects the thesis.
  - Core idea: a Bayesian hierarchical meta-regression treating each observed (foundation model, embedding metric, downstream task) triple as a data point, inferring a posterior distribution over the predictive weight of each intrinsic embedding property.
  - Concrete contributions if pursued: (i) uncertainty-aware ranking of foundation models via posterior model probabilities rather than point-estimate league tables; (ii) a shrinkage prior (horseshoe or spike-and-slab) over candidate embedding KPIs to identify redundant vs. predictive metrics; (iii) posterior predictive distributions over expected downstream accuracy for a new, unseen foundation model, given only its embedding metrics.
  - Optional theoretical extension: connections to PAC-Bayesian generalization bounds relating representation geometry (effective dimensionality, margin distributions) to formal upper bounds on the downstream generalization gap.
  - Compute profile: mostly CPU; ~5 GPU-h optional for NUTS/MCMC warmup on GPU (see `docs/compute_budget.md`).

- **Re-evaluation trigger:** if, after Stream 1 is complete, the correlation analysis (Section 10.4) does **not** clear the ρ > 0.8 gate on at least one metric, escalate to the supervisor and consider switching the working direction to Option A before investing further engineering time in Option B's medical-specific metrics.

---

## 13. Cross-Cutting Statistical Requirements (all phases)

- **Bootstrap 95% CIs** on every main metric (B ≥ 1,000, paired when possible).
- **Paired tests** between models: McNemar (classification), Wilcoxon signed-rank (continuous).
- **Multiple-testing correction:** Holm–Bonferroni or Benjamini–Hochberg.
- **Effect sizes:** Cohen's d, Cliff's δ.
- **≥ 3 seeds** for every probe run; report mean ± std.
- **Pilot-study framing:** always report direction and magnitude of ρ with bootstrap CIs; treat p-values as exploratory given N=4 (Section 10.4). Never present a single point-estimate ranking without this caveat in thesis text.
- **Compute / CO₂ transparency:** codecarbon logging on every run; aggregate before final submission.

---

## 14. Governance Quick-Links

- **Licenses:** `docs/licenses.md` — verify every model/dataset row before any external distribution or publication figure.
- **Non-clinical use statement:** `docs/non_clinical_use.md` — this software is **not** for clinical use; requires supervisor sign-off.
- **Secrets / data flow:** `docs/secrets.md` — what must never be committed or transmitted (see also Section 1).
- **Compute budget:** `docs/compute_budget.md` — current estimate **~160 GPU-h total** (up to ~360 GPU-h if NV-Reason-CXR-3B proceeds beyond the pilot).
- **Onboarding (human-only tasks):** `docs/onboarding.md` — PhysioNet credentialing, HF gated-model requests, HPC account setup. **All items currently `not_started`** as of Section 5/7 — this is the actual critical path for the thesis, not code.
- **Data access tracker:** `docs/data_access.md` — live operational dashboard; update there, not here, when access events occur.
- **Model cards / data cards:** `docs/model_cards/`, `docs/data_cards/` — one file per model/dataset with provenance and known issues.
- **Backlog:** `docs/backlog/` — compressed, thesis-oriented change log auto-generated per push; primary source for writing the Methods/Implementation/Discussion chapters.

---

## 15. Open Questions & Unverified Items

1. **ABTT parameter D:** which D (0, 1, 3) is optimal per model? Run the ablation in the Embedding Representation Geometry stream. The answer may differ between RAD-DINO (strong cone effect expected) and BiomedCLIP (CLIP-style).
2. **NV-Reason-CXR-3B embedding extraction:** no wrapper exists yet (Section 5.1, Section 6). Confirm a fixed-size vector can be extracted from the vision encoder hidden state before the LM head. If infeasible, formally exclude from the primary N=4 correlation analysis and document why.
3. **Data-free validity criterion:** proposed gate is IsoScore ≥ 0.3 AND RankMe ≥ 50 before trusting Stream 2 metrics (Section 10.3). Needs validation on pilot results — not yet confirmed empirically.
4. **"Similarity Field Theory" reference — relevance unverified.** A real paper with this title exists: **Ng, "Similarity Field Theory: A Mathematical Framework for Intelligence," arXiv:2509.18218 (2025)**. It formalizes similarity as a directed field over entities and defines "concept fibers" for reasoning about generative intelligence in **large language models**. It is **not confirmed** to address synthetic/data-free probing of frozen **vision encoders**, which is the actual Stream 2 use case in this thesis. **Do not cite or build Stream 2's sampling strategy on this paper without first reading it in full and confirming its applicability.** Treat it as a candidate lead only.
5. **MedImageInsight distribution channel:** confirm current access path (HF vs. Azure ML) and exact embedding-extraction API before writing the HPC implementation — the notes flag this as unverified and it has not changed as of this writing.
6. **Domain-shift bound fallback:** per the 2026-07-07 executive decision (Section 10.2), there is deliberately **no fallback dataset**. If Company CXR access is not granted before the writing phase begins, the domain-shift bound must be reported as a limitation, not quietly dropped from the narrative. Revisit this decision if the access blocker persists past the Phase 2 → Phase 3 gate.
7. **Phase 3 re-evaluation trigger:** see Section 12 — if the correlation analysis fails the ρ > 0.8 gate, Option A becomes the recommended direction. This is not yet triggered because Stream 1 has not been run on real data.

---

## 16. Document Provenance & Maintenance

### 16.1 Source documents

- `Master_Thesis_Outline_260312.pdf` — original supervisor-approved proposal (motivation, RQ1–RQ5, H1–H5, scope, candidate models, phased plan with the Option A/B decision gate).
- `docs/Meeting_Notes_ResearchBrief_290626.docx` — supervision-meeting notes (2026-06-29), reconstructed from partial/fragmented notes per its own disclaimer. Reframed the thesis around characterizing \(f(x)\) directly; introduced the three-stream pipeline, bounds framework, and strict preprocessing order.
- `docs/RESEARCH_BRIEF.md` (superseded, now a redirect) — first synthesis of the two documents above, produced 2026-06-30.
- `PLAN.md` (superseded, now a redirect) — implementation tracker that was cross-checked against live code to verify Section 5 of this document.
- Live codebase (`radembedbench/`, `tests/`, `docs/data_access.md`, `docs/compute_budget.md`, etc.) — used as ground truth for all "current status" claims, per the 2026-07-07 executive decision that code overrides meeting-note status claims wherever they conflict.

### 16.2 Conflict-resolution log

- **2026-07-07 — Status ground truth:** meeting notes described `metrics.py` as recoverable only from compiled `.pyc` bytecode, and RAD-DINO/MedImageInsight wrappers as fully unverified. Live code showed all intrinsic metrics already exist as clean, tested source files, and BiomedCLIP is fully implemented. **Resolution:** live codebase is authoritative for status (Section 5); meeting notes are used only for protocol/methodology content going forward.
- **2026-07-07 — Phase 3 direction:** outline leaves Option A vs. Option B open at the M2 gate; meeting notes never explicitly declare a choice but elaborate almost exclusively Option-B-style content. **Resolution:** Option B is now the de facto working direction; Option A remains fully documented as a fallback with an explicit re-evaluation trigger (Section 12).
- **2026-07-07 — Domain-shift bound fallback:** meeting notes flag Company CXR access as a blocker with no stated fallback. **Resolution:** keep it as an at-risk/stretch bound with no automatic public-dataset substitution; if access never arrives, report as a limitation (Section 10.2, Open Question 6).
- **2026-07-07 — Similarity Field Theory:** meeting notes flag this paper as unlocated/unverified. **Resolution:** confirmed the paper exists (arXiv:2509.18218) but its relevance to Stream 2's vision-encoder use case is unconfirmed; included as a flagged candidate reference only (Open Question 4).
- **2026-07-07 — Consolidation:** this document replaces `docs/RESEARCH_BRIEF.md` and `PLAN.md` as the single canonical reference, per executive decision to avoid three parallel, drifting sources of truth.
- **2026-07-07 — Metrics package isolation:** non-official geometry diagnostics (RankMe, IsoScore, isotropy_mu, hubness, Tian linear separability, class separation, healthy/path separation) moved from `radembedbench/evals/intrinsic/` to `radembedbench/evals/add_metrics/`. `intrinsic/` now holds only the official MedFMC Transfer-Learning linear-probe metric (`linear_separability_wang.py`). Meta-Baseline `run_shot_curve()` extended with data/compute-effort fields. VPT/full fine-tune remain deferred (frozen-embedding architecture).

### 16.3 Update rule

- When a protocol decision changes, edit the relevant canonical section of **this file directly** — do not create a new document.
- Add one line to Section 16.2 with the date, what changed, and why.
- Reference the git commit SHA in the corresponding `docs/backlog/` entry (auto-generated on push) so the thesis Methods chapter can cite the exact change.
- This document supersedes any conflicting protocol decision in any other file in this repository.

---

*This document supersedes `docs/RESEARCH_BRIEF.md` and `PLAN.md` in their entirety. Update whenever a protocol decision changes; version by date in the commit message.*
