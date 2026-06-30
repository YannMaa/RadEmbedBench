"""MedFMC benchmark — Wang et al. 2023.

Reproduces the few-shot classification evaluation from:
    Wang et al., "A Real-world Dataset and Benchmark for Foundation Model
    Adaptation in Medical Image Classification", Scientific Data, 2023.
    GitHub: https://github.com/openmedlab/MedFMC

Target dataset: ChestDR (19-class multi-label chest X-ray subset).
Target result:  VPT Swin-B 10-shot mAP ≈ 0.190 (published baseline).

This implementation uses Meta-Baseline (cosine centroids) instead of VPT,
which is simpler, model-agnostic, and does not require MMClassification.
Our Meta-Baseline numbers will differ from the VPT baseline — documented.

Preprocessing used in this benchmark:
    Resize to 384×384 (MedFMC protocol), model-specific normalization.
    No global centering for few-shot classification — only local support-set
    centroids are computed (applying global centering changes centroid geometry).
"""
