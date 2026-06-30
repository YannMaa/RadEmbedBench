"""CBMIR benchmark — Denner et al. 2025.

Reproduces the content-based image retrieval evaluation pipeline from:
    Denner et al., "Leveraging Foundation Models for Content-Based Medical Image
    Retrieval in Radiology", Computers in Biology and Medicine, 2025.
    GitHub: https://github.com/MIC-DKFZ/foundation-models-for-cbmir

Target dataset: CheXpert (subset of the full 1.6M multi-modality dataset).
Target result:  BiomedCLIP micro P@1 = 0.594 on CheXpert test split.

Preprocessing used in this benchmark:
    L2 normalize only (no centering) — following the Denner et al. protocol.
    See radembedbench.preprocessing.Pipeline.RETRIEVAL.
"""
