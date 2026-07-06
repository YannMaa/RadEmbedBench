"""MedFMC ChestDR dataset class.

Parses the official split .txt files from the openmedlab/MedFMC repository
and provides multi-label image samples for the few-shot classification task.

Lazy-loading guard: the data root is NOT required at construction time —
only at iteration time. This allows Hydra configs and SLURM scripts to be
validated on the local machine without the data being present.

Implements ``radembedbench.data.base.BaseDataset`` so it can be consumed by
``scripts/embed.py`` through the exact same code path as every other
dataset. The MedFMC protocol requires two *disjoint* splits — a train/support
pool (``train_20.txt``) and the official test/query set (``test_WithLabel.txt``)
— extracted as two separate embedding runs (``split="train"`` /
``split="test"``); see ``configs/data/medfmc_chest.yaml`` and
``configs/data/medfmc_chest_test.yaml``.

Data sources:
    Images: NIH ChestX-ray14 (https://nihcc.app.box.com/v/ChestXray-NIHCC).
        The ChestDR split of MedFMC is a patient-wise subset.
    Split files: openmedlab/MedFMC/data_backup/chest/
        - train_20.txt    — full 20-patient-per-class training split (support pool)
        - test_WithLabel.txt — labelled test set (fixed query set)
        - {N}-shot_train_exp{K}.txt — pre-generated few-shot splits

Label columns (19 classes, same as ChestX-ray14):
    Atelectasis, Cardiomegaly, Effusion, Infiltration, Mass, Nodule,
    Pneumonia, Pneumothorax, Consolidation, Edema, Emphysema,
    Fibrosis, Pleural_Thickening, Hernia, No Finding (15 original) +
    4 additional fine-grained labels in ChestDR subset.
    Exact columns are read from the split file header.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from radembedbench.data.base import BaseDataset, DatasetSample

if TYPE_CHECKING:
    pass

# Number of classes in MedFMC ChestDR.
N_CLASSES = 19


class MedFMCChestDataset(BaseDataset):
    """MedFMC ChestDR multi-label dataset.

    Args:
        data_root: Directory containing ChestX-ray14 DICOM/JPEG images.
            On HPC: typically /path/to/images/ containing 112,120 PNG files.
            Locally: leave None — construction succeeds but iteration raises.
        split_file: Path to the .txt split file from openmedlab/MedFMC.
            Format: one line per sample — "<filename> <label1> <label2> ...".
        split: Logical split name — ``"train"`` for the support pool
            (``train_20.txt``) or ``"test"`` for the official held-out query
            set (``test_WithLabel.txt``). Purely a label used for output
            naming and ``.npz`` bookkeeping; the actual file selection is
            controlled by ``split_file``.
        image_size: Target size (square) for image loading (MedFMC uses 384).
        transform: Optional callable applied to each PIL image after loading.
    """

    name = "medfmc_chest"

    def __init__(
        self,
        data_root: str | Path | None = None,
        split_file: str | Path | None = None,
        split: str = "train",
        image_size: int = 384,
        transform=None,
    ) -> None:
        self._data_root = Path(data_root) if data_root else None
        self._split_file = Path(split_file) if split_file else None
        self.split = split
        self._image_size = image_size
        self._transform = transform

        # Parse the split file at construction time (lightweight; no images loaded).
        self._samples: list[tuple[str, np.ndarray, str]] = []  # (filename, label_vec, patient_id)
        self._label_names: list[str] = []
        if self._split_file is not None and self._split_file.exists():
            self._parse_split_file()

    def _parse_split_file(self) -> None:
        """Parse the MedFMC .txt split file format.

        Expected format (no header; columns determined by position):
            <filename.png> <label_1> <label_2> ... <label_19>
        Patient ID is derived from the filename (e.g. "00000001_001.png" → "00000001").
        """
        samples: list[tuple[str, np.ndarray, str]] = []
        with open(self._split_file) as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split()
                if len(parts) < 2:
                    continue
                filename = parts[0]
                # Labels are 0/1 integers; MedFMC uses 19 columns.
                label_vec = np.array(parts[1:], dtype=np.float32)
                if len(label_vec) != N_CLASSES:
                    # Skip malformed lines rather than crashing.
                    continue
                # Patient ID is the numeric prefix before the underscore.
                patient_id = filename.split("_")[0]
                samples.append((filename, label_vec, patient_id))

        self._samples = samples

        # Default label names (can be overridden by subclasses or metadata files).
        if not self._label_names:
            self._label_names = [f"class_{i}" for i in range(N_CLASSES)]

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, index: int) -> DatasetSample:
        """Return a ``DatasetSample`` with the loaded image in ``extra['image']``.

        Raises FileNotFoundError at access time (not construction) if the
        data root is missing — this is the lazy-loading guard.
        """
        self._check_data_root()
        from PIL import Image as PILImage

        filename, label_vec, patient_id = self._samples[index]
        img_path = self._data_root / filename
        if not img_path.exists():
            raise FileNotFoundError(
                f"Image not found: {img_path}. "
                f"Set data_root= to the directory containing ChestX-ray14 images."
            )

        image = PILImage.open(img_path).convert("RGB")
        image = image.resize((self._image_size, self._image_size))

        if self._transform is not None:
            image = self._transform(image)

        return DatasetSample(
            sample_id=filename,
            image_path=img_path,
            labels=dict(
                zip(self._label_names, (float(v) for v in label_vec), strict=True)
            ),
            subgroup={"patient_id": patient_id},
            extra={"image": np.asarray(image)},
        )

    def get_patient_id(self, index: int) -> str:
        """Return patient ID string for the sample at index (no I/O required)."""
        _, _, patient_id = self._samples[index]
        return patient_id

    def get_label(self, index: int) -> np.ndarray:
        """Return multi-label binary vector for the sample at index (no I/O required)."""
        _, label_vec, _ = self._samples[index]
        return label_vec

    def get_embedding(self, index: int) -> np.ndarray:
        """Placeholder — embeddings are pre-extracted and stored in .npz files.

        Present only for backward compatibility with the ``FewShotDataset``
        protocol used by earlier revisions of
        ``radembedbench.evals.extrinsic.meta_baseline_wang``. The primary
        pipeline (``run_shot_curve``) now operates directly on pre-extracted
        train/test embedding arrays and does not call this method.
        """
        raise NotImplementedError(
            "get_embedding() is not available on MedFMCChestDataset. "
            "Pre-extract embeddings using scripts/embed.py and load with numpy.load()."
        )

    @property
    def label_names(self) -> list[str]:
        """Return the 19 ChestDR label names."""
        return self._label_names

    def manifest_hash(self) -> str:
        """Stable hash of (name, split, sample count, label names) for DVC tracking."""
        h = hashlib.sha256()
        h.update(self.name.encode())
        h.update(self.split.encode())
        h.update(str(len(self)).encode())
        h.update(",".join(self._label_names).encode())
        return h.hexdigest()[:16]

    def _check_data_root(self) -> None:
        """Raise a clear error if the data root does not exist at iteration time.

        Failing here (not at __init__) allows configs and SLURM scripts to be
        validated on the local machine without the large image dataset present.
        """
        if self._data_root is None or not self._data_root.exists():
            raise FileNotFoundError(
                f"MedFMC ChestDR data root not found: {self._data_root!r}. "
                "This dataset is only available on HPC. "
                "Set data.root= in the Hydra config or DATA_ROOT in your environment. "
                "Images: NIH ChestX-ray14 (https://nihcc.app.box.com/v/ChestXray-NIHCC). "
                "Splits: https://github.com/openmedlab/MedFMC/tree/main/data_backup/chest"
            )
