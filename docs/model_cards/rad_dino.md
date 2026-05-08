# Model Card — RAD-DINO

## Identity

- Name: RAD-DINO
- Version / checkpoint: `microsoft/rad-dino` revision TBD
- Source URL: <https://huggingface.co/microsoft/rad-dino>
- License: MSR-LA (research only) — verify on HF model card
- Retrieved on: <YYYY-MM-DD>

## Intended use

- Intended: CXR-specific visual encoder for representation learning.
- Out of scope: clinical deployment, commercial use.

## Training data

- Pretraining corpus: large-scale CXR collection (per Pérez-García et al. 2025).
- Known overlap with our eval datasets: very likely — must be discussed in Phase 2.

## Architecture & embedding

- Backbone: ViT-B/14 (verify)
- Parameter count: ~86 M (verify)
- Image input size: 518 (verify)
- Embedding dim: 768 (verify)
- Pooling strategy used here: CLS token.

## Reproducibility

- Inference deps: transformers
- Recommended deterministic mode: yes
- Mixed precision: bf16 if available, else fp32

## Known issues / quirks

- HF gated repo — requires access token.
- Image size 518 is unusual; ensure aspect-ratio handling matches paper.

## Citations

- Pérez-García, F. et al. *Exploring scalable medical image encoders beyond text supervision.* Nature Machine Intelligence, 7(1):119-130, 2025.
