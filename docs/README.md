# docs/ — Project Reference

This folder contains the governance documents, research protocol, data/model
cards, and the change backlog for the thesis project. The canonical research
protocol is [`PROJECT_MASTER_REFERENCE.md`](PROJECT_MASTER_REFERENCE.md).

---

## Selected Benchmarks

Two external benchmarks are reproduced in Phase 2. MIEB (Xiao et al. 2025)
is explicitly **out of scope**.

| Benchmark | Year | Domain | Type | Code | Thesis role |
|-----------|------|--------|------|------|-------------|
| MedFMC (Wang et al.) | 2023 | Medical multi-modality (CXR: ChestDR) | Benchmark + dataset | [GitHub](https://github.com/openmedlab/MedFM) | Downstream adaptation — few-shot |
| CBMIR (Denner et al.) | 2025 | Radiology (XR/MR/US/CT; ~1.6 M images) | Benchmark (public splits) | [GitHub](https://github.com/MIC-DKFZ/foundation-models-for-cbmir) | Retrieval + intrinsic geometry |

### Metric coverage per benchmark

| Metric dimension | MedFMC | CBMIR |
|-----------------|--------|-------|
| Linear separability | Yes — frozen backbone + linear FC; Acc/AUC/mAP (`intrinsic/linear_separability_wang.py`) | Yes — linear probe AURPC / F1 |
| Clustering quality | No | Yes — kNN classifier AUPRC / F1; t-SNE |
| Isotropy / effective rank | No | No |
| Hubness | No | No |
| Image–text retrieval | No | No (image–image CBIR only; no text query) |
| Pathology-aware retrieval | No | Yes — P@k on 161 pathology classes |
| Low-shot linear probing | Yes — 1 / 5 / 10-shot × 10 repeats (Meta-Baseline); VPT deferred | No (full val-split only) |
| Adapter fine-tuning curves | VPT + full fine-tune deferred (architecture) | No |
| Data / compute effort | Yes — mAP vs shot count + `n_support_images` / wall-clock time | Yes — index-size vs P@k ablation |

### Reproduction targets

| Benchmark | Model | Metric | Published value |
|-----------|-------|--------|----------------|
| CBMIR | BiomedCLIP | Micro P@1 | 0.594 |
| MedFMC | VPT Swin-B | mAP (1 / 5 / 10-shot) | 13.14 / 17.05 / 19.01 % |

---

## Models

Four models; two vision-only, two vision–language.

|  | Vision-only (embeddings) | Vision–Language |
|--|--------------------------|-----------------|
| **Broad-domain** | MedImageInsight | BiomedCLIP |
| **CXR-focused** | RAD-DINO | NV-Reason-CXR-3B |

### Full model table

| Model | Type | Domain / Specialisation | HF / Access | Implementation | Notes |
|-------|------|-------------------------|-------------|----------------|-------|
| BiomedCLIP | Vision–Language | Broad-domain biomedical (PMC-15M) | [`microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224`](https://huggingface.co/microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224) — free | **Fully implemented** (pilot) | — |
| RAD-DINO | Vision | Medical, strongly CXR-focused | [`microsoft/rad-dino`](https://huggingface.co/microsoft/rad-dino) — free | Stub — HPC required | ViT-L/14 at 518×518 |
| MedImageInsight | Vision | Broad-domain medical (14 imaging domains) | [`microsoft/MedImageInsight`](https://huggingface.co/microsoft/MedImageInsight) — free HF | Stub — HPC required | Azure access optional |
| NV-Reason-CXR-3B | Vision–Language | CXR-specialised, reporting / reasoning | [`nvidia/NV-Reason-CXR-3B`](https://huggingface.co/nvidia/NV-Reason-CXR-3B) — free HF | **Optional / out of scope** | Generative VLM; embedding extraction non-trivial; comparability with other FMs unclear |

### FM pre-training exposure (contamination risk)

| Model | Known CXR pre-training data | Risk for our eval sets |
|-------|-----------------------------|------------------------|
| BiomedCLIP | PMC-15M only (no MIMIC, no CheXpert) | Low |
| RAD-DINO | CheXpert v1.0 + NIH ChestX-ray14 (112 K) | **High** for MedFMC (NIH) + CBMIR (CheXpert) — results may be optimistic |
| MedImageInsight | Broad multi-domain medical; exact CXR split undisclosed | Unknown — verify before reporting |
| NV-Reason-CXR-3B | CXR-specialised; training data not fully public | Unknown |

---

## Datasets

Six datasets are tracked. Two are actively used in Phase 2 (highlighted).

| Dataset | Access status | # Images | # Patients | Reports | Structured labels | Label source | Phase 2 use |
|---------|--------------|----------|------------|---------|------------------|-------------|-------------|
| MIMIC-CXR v2 (JPG) | DUA approved; PhysioNet credential pending | 377,110 | 65,379 | 227,835 studies | 14 CheXpert-style | CheXpert labeller | Main database (Phase 3+) |
| CheXpert Plus | Available | 223,462 | 64,725 | 187,711 studies | 14 pathologies + RadGraph + demographics | CheXpert labeller + RadGraph | Main database (Phase 3+) |
| ReXGradient-160K | Available | 273,004 | 109,487 | 160,000 studies | None natively (free-text) | Free-text reports | Additional (Phase 3+) |
| IU X-Ray | Available | 7,470 | 3,955 | 3,955 reports | 189 MeSH/RadLex tags | Manual physician annotation | Additional |
| **ChestDR (MedFMC)** | **Available** | **4,848** | **4,848** | **None** | **19 thoracic disease classes (multi-label)** | Manual annotation + radiologist verification | **MedFMC reproduction** |
| **NIH Chest-Xray14** | **Available** | **112,120** | **30,805** | **None** | **14 pathology labels + "No Finding"** | NegBio NLP text-mining | **MedFMC baseline / domain shift** |

**Note:** CheXpert v1.0 (non-Plus, 224 K images) is used as the CBMIR
gallery / query split (Denner et al. 2025 Zenodo release). It is distinct
from CheXpert Plus above.

### Dataset suitability matrix

| Dataset | Frozen embedding eval | Low-shot probing | Image–text retrieval | FM exposure risk |
|---------|----------------------|-----------------|----------------------|-----------------|
| MIMIC-CXR | Yes | Yes | Yes | RAD-DINO (partial) |
| CheXpert Plus | Yes | Yes | Yes | RAD-DINO (CheXpert v1.0) |
| ReXGradient-160K | Yes | Yes | Yes | None known |
| IU X-Ray | Yes | No | Yes | RAD-DINO (eval benchmark) |
| ChestDR | Yes | Yes | No | None known |
| NIH Chest-Xray14 | Yes | Yes | No | RAD-DINO pre-training |

---

## Preprocessing Pipelines

Two pipelines are implemented in [`radembedbench/preprocessing/transforms.py`](../radembedbench/preprocessing/transforms.py):

| Pipeline | Steps | Used for |
|----------|-------|----------|
| `RETRIEVAL` | L2-normalize only | CBMIR P@k, kNN classifier |
| `GEOMETRY` | Center → optional ABTT → L2-normalize | Exploratory metrics in `add_metrics/` (RankMe, IsoScore, isotropy_mu, hubness, class_sep, …) |

Full protocol: [`PROJECT_MASTER_REFERENCE.md`](PROJECT_MASTER_REFERENCE.md)

---

## Folder contents

| File / folder | Description |
|---------------|-------------|
| `PROJECT_MASTER_REFERENCE.md` | Canonical research protocol — metric definitions, preprocessing, phase status |
| `RESEARCH_BRIEF.md` | Deprecated — redirects to `PROJECT_MASTER_REFERENCE.md` |
| `README.md` | This file — benchmarks, models, datasets at a glance |
| `backlog/` | Compressed change log — one entry per push, auto-generated by Cursor Automation |
| `onboarding.md` | Phase 0 human-only tasks (HPC access, PhysioNet, HF gated models) |
| `data_access.md` | Dataset access tracker with DUA / credential status |
| `licenses.md` | License table for all models and datasets |
| `compute_budget.md` | GPU-hour budget estimate per model / phase |
| `secrets.md` | What must never be committed or transmitted |
| `non_clinical_use.md` | Non-clinical-use statement (thesis governance) |
| `data_cards/` | One card per dataset — provenance, splits, known issues |
| `model_cards/` | One card per model — architecture, access, known limitations |
| `Meeting_Notes_ResearchBrief_290626.docx` | Research brief meeting notes (2026-06-29) |
