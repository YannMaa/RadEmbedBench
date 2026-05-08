# Model Card — NV-Reason-CXR-3B

## Identity

- Name: NV-Reason-CXR-3B
- Version / checkpoint: TBD (NGC URI)
- Source URL: <https://catalog.ngc.nvidia.com/> (verify)
- License: NVIDIA AI Enterprise EULA (verify)
- Retrieved on: <YYYY-MM-DD>

## Intended use

- Intended: reporting-oriented CXR VLM.
- Out of scope: clinical deployment, commercial use without a separate license.

## Training data

- Pretraining corpus: TBD (NVIDIA-curated CXR + reports).
- Known overlap with our eval datasets: possible — discuss in Phase 2.

## Architecture & embedding

- 3B parameters (per name); architecture details TBD.
- Image input size: TBD (likely 384).
- Embedding dim: TBD.
- Pooling strategy used here: TBD.

## Reproducibility

- Inference deps: TBD (likely TensorRT-LLM / triton).
- Recommended deterministic mode: TBD.
- **Runtime feasibility uncertain**: pilot on 1k images first; if >5 GPU-h, drop.

## Known issues / quirks

- 3B param model on a single A100 is borderline; consider sharding or
  CPU-offload of activations.

## Citations

- NVIDIA NV-Reason-CXR-3B model card (NGC catalog).
