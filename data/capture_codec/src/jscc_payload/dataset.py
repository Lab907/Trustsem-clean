from __future__ import annotations

import csv
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import List

import numpy as np

from .preprocess import rgb_u8_to_chw_u8


@dataclass(frozen=True)
class ImageRecord:
    bank_index: int
    image_uid: str
    source_index: int
    experiment_split: str
    fine_label: int
    coarse_label: int
    rgb_sha256: str


class FixedCIFAR1200:
    def __init__(self, data_dir: Path):
        self.data_dir = Path(data_dir)
        self.rgb = np.load(self.data_dir / "selected_rgb_uint8.npy", mmap_mode="r")
        if self.rgb.shape != (1200, 32, 32, 3) or self.rgb.dtype != np.uint8:
            raise ValueError(f"invalid RGB bank: {self.rgb.shape} {self.rgb.dtype}")
        with (self.data_dir / "images_manifest.csv").open(
            "r", encoding="utf-8", newline=""
        ) as stream:
            rows = list(csv.DictReader(stream))
        if len(rows) != 1200:
            raise ValueError(f"expected 1200 manifest rows, got {len(rows)}")
        self.records = [
            ImageRecord(
                bank_index=int(row["bank_index"]),
                image_uid=row["image_uid"],
                source_index=int(row["source_index"]),
                experiment_split=row["experiment_split"],
                fine_label=int(row["fine_label"]),
                coarse_label=int(row["coarse_label"]),
                rgb_sha256=row["rgb_sha256"],
            )
            for row in rows
        ]

    def select(self, split: str, limit: int | None = None) -> List[ImageRecord]:
        valid = {
            "all",
            "source-train",
            "source-validation",
            "target-analysis",
            "sealed-offline-test",
        }
        if split not in valid:
            raise ValueError(f"unknown split {split!r}")
        records = [
            row for row in self.records
            if split == "all" or row.experiment_split == split
        ]
        return records if limit is None else records[:limit]

    def rgb_image(self, record: ImageRecord) -> np.ndarray:
        """Return and verify the fixed original RGB source image."""
        image = np.asarray(self.rgb[record.bank_index])
        actual = hashlib.sha256(image.tobytes()).hexdigest()
        if actual != record.rgb_sha256:
            raise ValueError(f"RGB image hash mismatch for {record.image_uid}")
        return image.copy()

    def preprocessed_rgb(self, record: ImageRecord) -> np.ndarray:
        """Verify original RGB bytes and reorder losslessly to [3,32,32]."""
        return rgb_u8_to_chw_u8(self.rgb_image(record))
