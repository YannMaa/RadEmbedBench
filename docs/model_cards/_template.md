# Model Card — <NAME>

## Identity

- Name: <NAME>
- Version / checkpoint: <SHA or tag>
- Source URL: <URL>
- License: <SPDX or vendor-specific>
- Retrieved on: <YYYY-MM-DD>

## Intended use

- Intended: research benchmarking of frozen embeddings.
- Out of scope: clinical decision-making, diagnostic deployment, anything
  not covered by the license.

## Training data

- Pretraining corpus: <description>
- Known overlap with our eval datasets: <yes/no/possible>
- Documented evaluation datasets in the original paper: <list>

## Architecture & embedding

- Backbone: <ViT-L/14, ResNet-50, ...>
- Parameter count: <N>
- Image input size: <H×W>
- Embedding dim: <D>
- Pooling strategy used here: <CLS / mean / attention>

## Reproducibility

- Inference deps: <torch / transformers / open_clip versions>
- Recommended `torch.use_deterministic_algorithms`: <true/false>
- Mixed precision: <fp32/fp16/bf16>

## Known issues / quirks

- ...

## Citations

- ...
