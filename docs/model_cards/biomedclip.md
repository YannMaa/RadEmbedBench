# Model Card — BiomedCLIP

## Identity

- Name: BiomedCLIP-PubMedBERT_256-vit_base_patch16_224
- Version / checkpoint: TBD (HF revision)
- Source URL: <https://huggingface.co/microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224>
- License: MIT (verify)
- Retrieved on: <YYYY-MM-DD>

## Intended use

- Intended: image-text biomedical CLIP.
- Out of scope: clinical use.

## Training data

- Pretraining corpus: 15M biomedical image-text pairs (PubMed).
- Known overlap with our eval datasets: low for CXR, but possible (literature figures).

## Architecture & embedding

- Image: ViT-B/16, 224 input, 512-d embedding (verify).
- Text: PubMedBERT, 256 tokens.
- Pooling strategy used here: CLS.

## Reproducibility

- Inference deps: open_clip + transformers
- Recommended deterministic mode: yes
- Mixed precision: fp16 OK

## Known issues / quirks

- Tokenizer is PubMedBERT, not CLIP BPE — common pitfall when reusing CLIP code.

## Citations

- Zhang, S. et al. *A multimodal biomedical foundation model trained from fifteen million image-text pairs.* NEJM AI, 2(1), 2025.
