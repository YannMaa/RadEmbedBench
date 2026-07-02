# 2026-07-02 — Phase 2 full implementation: CBMIR, MedFMC, intrinsic metrics, BiomedCLIP pilot

**Branch:** `dev_reproduction`  
**Commit(s):** `669d678`  
**Author:** Yannis Maag

---

## Added

### Preprocessing
- `radembedbench/preprocessing/transforms.py` — `Pipeline` enum (`RETRIEVAL`, `GEOMETRY`), `center`, `l2_normalize`, ABTT (anisotropy-reducing transform), and `preprocess` orchestrator
- `radembedbench/preprocessing/__init__.py` — public API re-exports

### CBMIR benchmark (`radembedbench/benchmarks/cbmir/`)
- `index.py` — `CosineIndex` wrapper around FAISS `IndexFlatIP` (L2-normalized inner product = cosine similarity)
- `evaluate.py` — `precision_at_k` (micro + macro), `knn_classify` (kNN AUPRC/F1), `linear_probe_eval` (logistic regression AUPRC/F1), `index_size_ablation`

### MedFMC benchmark (`radembedbench/benchmarks/medfmc/`)
- `few_shot.py` — `sample_support_set` (patient-disjoint), `compute_class_centroids`, `cosine_predict`, `run_shot_curve` (1/5/10-shot × 10 repeats)
- `evaluate.py` — `mean_average_precision`, `per_class_auc`

### Intrinsic geometry metrics (`radembedbench/evals/intrinsic/metrics.py`)
- `rankme` — effective rank (Garrido et al. 2023, label-free)
- `isoscore` — IsoScore (Rudman et al. 2022)
- `isotropy_mu` — partition-function isotropy (Ethayarajh 2019)
- `hubness_stats` — k-occurrence skewness (Radovanovic et al. 2010)
- `linear_separability` — cross-validated logistic regression accuracy
- `class_separation` — Davies-Bouldin index + silhouette cosine per class
- `healthy_path_separation` — inter-cluster margin between healthy and pathological embeddings

### Dataset loaders
- `radembedbench/data/chexpert.py` — `CheXpertCBMIR` with CBMIR Zenodo splits; lazy-loading guard (raises `RuntimeError` if `CHEXPERT_ROOT` not set)
- `radembedbench/data/medfmc_chest.py` — `MedFMCChestDataset` parsing `.txt` split files; lazy-loading guard

### Model wrappers
- `radembedbench/models/biomedclip.py` — fully implemented `BiomedCLIPEmbedder` using `open_clip`; batch processing; device-auto-detection
- `radembedbench/models/rad_dino.py` — `RadDINOEmbedder` stub with `EmbedderInfo`; raises `NotImplementedError` (HPC only)
- `radembedbench/models/medimageinsight.py` — `MedImageInsightEmbedder` stub; same pattern

### End-to-end scripts
- `scripts/run_cbmir.py` — load embeddings → RETRIEVAL preprocessing → FAISS index → P@k + kNN + linear probe + ablation → save JSON
- `scripts/run_medfmc.py` — load embeddings → shot curve → mAP + AUC → save JSON
- `scripts/run_intrinsic.py` — load embeddings → GEOMETRY preprocessing → all intrinsic metrics → save JSON

### SLURM scripts (`scripts/slurm/`)
- `cbmir_repro.sbatch` — parameterised by `MODEL=`; runs embed + run_cbmir
- `medfmc_repro.sbatch` — parameterised by `MODEL=`; runs embed + run_medfmc
- `intrinsic_stream1.sbatch` — parameterised by `MODEL=`; runs embed + run_intrinsic

### Hydra configs
- `configs/data/chexpert.yaml`, `configs/data/medfmc_chest.yaml`
- `configs/eval/cbmir.yaml`, `configs/eval/medfmc.yaml`, `configs/eval/intrinsic_full.yaml`
- `configs/experiment/cbmir_repro.yaml`, `configs/experiment/medfmc_repro.yaml`
- Updated `configs/model/biomedclip.yaml`, `rad_dino.yaml`, `medimageinsight.yaml`

### Tests (TDD-first — written before implementation)
- `tests/unit/test_preprocessing.py` — 10 tests covering center, l2_normalize, Pipeline ordering
- `tests/unit/test_cbmir_eval.py` — 18 tests covering precision_at_k, knn_classify, linear_probe_eval, ablation
- `tests/unit/test_medfmc_eval.py` — 15 tests covering sample_support_set, centroids, mAP, AUC
- `tests/unit/test_intrinsic_metrics.py` — 25 tests covering all 7 metric functions with known-property synthetic matrices

**Total: 68 unit tests + 9 integration tests — all passing.**

### Other
- `notebooks/results_overview.ipynb` — loads CBMIR / MedFMC / Stream 1 results, compares to published baselines, generates tables and shot-curve plots
- `docs/RESEARCH_BRIEF.md` — fully rewritten research protocol; moved from `ideas/`; GitHub refs, phase tracking, preprocessing split rationale, metric registry

---

## Changed

- `pyproject.toml` — added `retrieval = ["faiss-cpu>=1.8"]` optional dep group; new entry points `run_cbmir`, `run_medfmc`, `run_intrinsic`; `testpaths = ["tests/unit"]` default
- `Makefile` — added `test-unit`, `test-integration` targets to work around FAISS + PyTorch segfault on macOS Apple Silicon (known incompatibility when both loaded in same process); `test` target runs both suites sequentially
- `ruff` config — added `RUF001/002/003` to ignore list (math symbols × and − in docstrings / comments are intentional scientific notation)

---

## Removed / Rejected

- **`multi_class="ovr"` in `LogisticRegression`** — removed because the parameter was dropped in scikit-learn ≥ 1.5; solver infers multi-class strategy automatically
- **`isotropy_mu` using raw partition functions** — initial implementation computed log(min/max) directly; corrected to `exp(min_lp - max_lp)` which correctly reflects the ratio of partition functions in linear space, producing values in (0, 1] where 1 = isotropic
- **Running full test suite in a single pytest process on macOS ARM64** — triggers a segmentation fault from FAISS when PyTorch is also loaded; resolved by splitting into sequential suites rather than using `--ignore` flags

---

## Thesis notes

- **Ch. 3 — Methods / Benchmark Framework**: CBMIR and MedFMC protocol implementations map directly here; preprocessing pipelines (RETRIEVAL vs GEOMETRY split) are a key methodological decision to justify
- **Ch. 3 — Intrinsic Geometry Metrics**: all 7 metrics in `metrics.py` correspond to Table X in the concept matrix (RankMe, IsoScore, isotropy_mu, hubness, linear_sep, class_sep, healthy_path_sep)
- **Ch. 4 — Reproduction Experiments**: `run_cbmir.py` + `run_medfmc.py` output the comparison table (published vs ours, Δ%)
- **Ch. 4 — BiomedCLIP pilot**: first model fully implemented; all others are parameterisable stubs — this justifies the "single-model pilot then scale" framing
- **Appendix / Reproducibility**: SLURM scripts, Hydra configs, and the 77-test suite document the reproducibility infrastructure
