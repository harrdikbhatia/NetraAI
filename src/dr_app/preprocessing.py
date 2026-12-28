"""Shared fundus-image decoding, resizing, and pixel scaling."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

DEFAULT_IMAGE_SIZE = (224, 224)


def preprocess_image(
    image_path: str | Path,
    image_size: tuple[int, int] = DEFAULT_IMAGE_SIZE,
) -> np.ndarray:
    """Return a padded RGB image as float32 values in the [0, 1] range.

    Padding preserves the fundus image's aspect ratio instead of stretching it.
    The returned array has shape (height, width, 3).
    """
    width, height = image_size
    if width <= 0 or height <= 0:
        raise ValueError("image_size dimensions must be positive")

    with Image.open(image_path) as source:
        rgb_image = source.convert("RGB")
        resized_image = ImageOps.pad(
            rgb_image,
            (width, height),
            method=Image.Resampling.LANCZOS,
            color=(0, 0, 0),
            centering=(0.5, 0.5),
        )

    return np.asarray(resized_image, dtype=np.float32) / 255.0
