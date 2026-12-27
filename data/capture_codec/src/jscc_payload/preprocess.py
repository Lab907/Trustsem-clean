from __future__ import annotations

from pathlib import Path
from typing import Union

import numpy as np
from PIL import Image


def rgb_u8_to_chw_u8(rgb: np.ndarray) -> np.ndarray:
    """Keep all RGB values; reorder HWC to CHW without color conversion."""
    value = np.asarray(rgb)
    if value.shape != (32, 32, 3) or value.dtype != np.uint8:
        raise ValueError(f"expected uint8 [32,32,3], got {value.dtype} {value.shape}")
    return np.ascontiguousarray(value.transpose(2, 0, 1))


def load_image_file(path: Union[str, Path]) -> np.ndarray:
    """Load an external image and deterministically produce uint8 [3,32,32]."""
    image = Image.open(path).convert("RGB")
    if image.size != (32, 32):
        image = image.resize((32, 32), Image.Resampling.BILINEAR)
    return rgb_u8_to_chw_u8(np.asarray(image, dtype=np.uint8))
