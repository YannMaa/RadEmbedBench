"""CheXpert dataset class for the CBMIR benchmark.

Parses the CBMIR split CSVs (from zenodo.org/record/11196400) and provides
single-label image samples compatible with the Denner et al. 2025 pipeline.

Lazy-loading guard: the data root is NOT required at construction time —
only at iteration time. This allows Hydra configs and SLURM scripts to be
validated on the local machine without the data being present.

Implements ``radembedbench.data.base.BaseDataset`` so it can be consumed by
``scripts/embed.py`` through the exact same code path as every other
dataset (including ``DummyImageDataset``) — no dataset-specific branching.

Data sources:
    Images: CheXpert dataset (Stanford AIMI — requires data use agreement).
    Split CSVs: https://doi.org/10.5281/zenodo.11196400
        - chexpert_train.csv  → gallery
        - chexpert_test.csv   → queries
        - chexpert_val.csv    → k-selection for kNN

Label columns (14 pathologies from CBMIR split):
    Atelectasis, Cardiomegaly, Consolidation, Edema,
    Enlarged Cardiomediastinum, Fracture, Lung Lesion,
    Lung Opacity, No Finding, Pleural Effusion, Pleural Other,
    Pneumonia, Pneumothorax, Support Devices
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from radembedbench.data.base import BaseDataset, DatasetSample

if TYPE_CHECKING:
    pass

# Column names as used in Denner et al. CBMIR split CSVs.
_LABEL_COLUMNS = [
    "Atelectasis",
    "Cardiomegaly",
    "Consolidation",
    "Edema",
    "Enlarged Cardiomediastinum",
    "Fracture",
    "Lung Lesion",
    "Lung Opacity",
    "No Finding",
    "Pleural Effusion",
    "Pleural Other",
    "Pneumonia",
    "Pneumothorax",
    "Support Devices",
]


class CheXpertSplit(Enum):
    TRAIN = "train"    # gallery in CBMIR protocol
    VAL = "val"        # k-selection for kNN
    TEST = "test"      # queries in CBMIR protocol


class CheXpertCBMIR(BaseDataset):
    """CheXpert dataset for CBMIR retrieval benchmark.

    Filters to single-label samples (as in Denner et al. 2025) so each
    image has exactly one positive pathology label. Multi-label samples are
    excluded because retrieval precision metrics assume single-label queries.

    Args:
        data_root: Directory containing CheXpert DICOM/JPEG images.
            On HPC: set to the path where CheXpert is mounted.
            Locally: leave None — construction succeeds but iteration raises.
        csv_dir: Directory containing the CBMIR split CSVs from Zenodo.
        split: Which data split to use (TRAIN, VAL, or TEST).
        image_size: Target size (square) for image loading.
        transform: Optional callable applied to each PIL image after loading.
    """

    name = "chexpert"

    def __init__(
        self,
        data_root: str | Path | None = None,
        csv_dir: str | Path | None = None,
        split: CheXpertSplit | str = CheXpertSplit.TRAIN,
        image_size: int = 224,
        transform=None,
    ) -> None:
        self._data_root = Path(data_root) if data_root else None
        self._csv_dir = Path(csv_dir) if csv_dir else None
        # Hydra configs pass split as a plain string (e.g. "train"); accept both.
        self._split_enum = CheXpertSplit(split) if isinstance(split, str) else split
        self.split = self._split_enum.value  # BaseDataset contract: plain string attribute.
        self._image_size = image_size
        self._transform = transform

        # Load the CSV at construction time (CSV is small; only images are large).
        self._df = None
        if self._csv_dir is not None:
            self._df = self._load_csv()

    def _load_csv(self):
        """Parse the CBMIR split CSV and apply single-label filter."""
        import pandas as pd

        csv_name = f"chexpert_{self._split_enum.value}.csv"
        csv_path = self._csv_dir / csv_name
        if not csv_path.exists():
            raise FileNotFoundError(
                f"CBMIR split CSV not found: {csv_path}. "
                "Download from https://doi.org/10.5281/zenodo.11196400 "
                "and set csv_dir= accordingly."
            )
        df = pd.read_csv(csv_path)

        # Filter to single-label samples: keep rows where exactly one label column = 1.
        available_labels = [c for c in _LABEL_COLUMNS if c in df.columns]
        label_sums = df[available_labels].fillna(0).clip(0, 1).sum(axis=1)
        df = df[label_sums == 1].reset_index(drop=True)

        return df

    def __len__(self) -> int:
        if self._df is None:
            return 0
        return len(self._df)

    def __getitem__(self, index: int) -> DatasetSample:
        """Return a ``DatasetSample`` with the loaded image in ``extra['image']``.

        Raises FileNotFoundError at access time (not construction) if the
        data root is missing — this is the lazy-loading guard.
        """
        self._check_data_root()
        from PIL import Image as PILImage

        if self._df is None:
            self._df = self._load_csv()

        row = self._df.iloc[index]
        img_path = self._data_root / row["Path"]
        if not img_path.exists():
            raise FileNotFoundError(
                f"Image not found: {img_path}. "
                f"Set data_root= to the directory where CheXpert images are stored."
            )

        image = PILImage.open(img_path).convert("RGB")
        image = image.resize((self._image_size, self._image_size))

        if self._transform is not None:
            image = self._transform(image)

        available_labels = [c for c in _LABEL_COLUMNS if c in self._df.columns]
        label_vec = row[available_labels].fillna(0).clip(0, 1).values.astype(np.float32)

        patient_id = str(row.get("patient_id", row.get("Path", str(index)).split("/")[0]))
        sample_id = f"chexpert-{self.split}-{index:06d}"

        return DatasetSample(
            sample_id=sample_id,
            image_path=img_path,
            labels=dict(
                zip(available_labels, (float(v) for v in label_vec), strict=True)
            ),
            subgroup={"patient_id": patient_id},
            extra={"image": np.asarray(image)},
        )

    @property
    def label_names(self) -> Sequence[str]:
        """Return the list of label column names used in this dataset."""
        if self._df is None:
            return list(_LABEL_COLUMNS)
        return [c for c in _LABEL_COLUMNS if c in self._df.columns]

    def get_label_names(self) -> list[str]:
        """Deprecated alias for :attr:`label_names` — kept for backward compatibility."""
        return list(self.label_names)

    def manifest_hash(self) -> str:
        """Stable hash of (name, split, csv row count, label columns) for DVC tracking."""
        h = hashlib.sha256()
        h.update(self.name.encode())
        h.update(self.split.encode())
        h.update(str(len(self)).encode())
        h.update(",".join(self.label_names).encode())
        return h.hexdigest()[:16]

    def _check_data_root(self) -> None:
        """Raise a clear error if the data root does not exist at iteration time.

        Failing here (not at __init__) allows configs and SLURM scripts to be
        validated on the local machine without the large image dataset present.
        """
        if self._data_root is None or not self._data_root.exists():
            raise FileNotFoundError(
                f"CheXpert data root not found: {self._data_root!r}. "
                "This dataset is only available on HPC. "
                "Set data.root= in the Hydra config or DATA_ROOT in your environment. "
                "Images: Stanford AIMI (https://stanfordaimi.azurewebsites.net/datasets/chexpert). "
                "Split CSVs: https://doi.org/10.5281/zenodo.11196400"
            )
