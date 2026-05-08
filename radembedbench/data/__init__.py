"""Dataset registry, patient-level splits, manifest builders.

Phase 0 contains only the abstract interface and an in-memory ``DummyImageDataset``
for smoke-testing the pipeline. Concrete loaders (MIMIC-CXR, CheXpert,
NIH ChestX-ray14, PadChest, VinDr-CXR, OpenI, RSNA, SIIM-ACR) are added in
Phase 2 once the corresponding DUAs are signed.
"""

from radembedbench.data.base import BaseDataset, DatasetSample
from radembedbench.data.dummy import DummyImageDataset

__all__ = ["BaseDataset", "DatasetSample", "DummyImageDataset"]
