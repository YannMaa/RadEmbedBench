# Model Card — MedImageInsight

## Identity

- Name: MedImageInsight
- Version / checkpoint: TBD (verify before Phase 2)
- Source URL: TBD (HF or Azure ML)
- License: TBD
- Retrieved on: <YYYY-MM-DD>

## Intended use

- Intended: cross-domain medical-imaging embedding model.
- Out of scope: clinical use; verify license-specific restrictions.

## Training data

- Pretraining corpus: multi-domain medical imaging (per Codella et al. 2024).
- Known overlap with our eval datasets: TBD — check overlap with MIMIC-CXR / CheXpert.

## Architecture & embedding

- Backbone: see paper.
- Parameter count: TBD
- Image input size: 224 (verify)
- Embedding dim: 1024 (verify)
- Pooling strategy used here: mean (default).

## Reproducibility

- Inference deps: transformers / huggingface_hub
- Recommended deterministic mode: yes
- Mixed precision: fp16 on inference (verify numerical stability)

## Known issues / quirks

- License terms may differ between distribution channels (HF vs Azure ML); verify.

## Citations

- Codella, N. C. et al. *MedImageInsight: An Open-Source Embedding Model for General Domain Medical Imaging.* arXiv:2410.06542 (2024).
